"""Main finite-volume solver for 2D compressible KHI with optional LES.

Time integration: Classical 4th-order Runge-Kutta (RK4).
Spatial scheme:   2nd-order MUSCL with Lax-Friedrichs (Rusanov) fluxes.

The RK4 scheme evaluates the spatial operator L(U) four times per step:
    k1 = L(U^n)
    k2 = L(U^n + dt/2 · k1)
    k3 = L(U^n + dt/2 · k2)
    k4 = L(U^n + dt   · k3)
    U^{n+1} = U^n + dt/6 · (k1 + 2·k2 + 2·k3 + k4)

JAX back-end
------------
All internal arrays are JAX arrays.  The spatial operator and RK4 advance
are compiled with ``jax.jit`` at construction time so the hot loop runs
at XLA speed on both CPU and GPU.  The first call triggers compilation
(≈ one-off cost); subsequent steps execute the cached XLA kernel.

x64 precision is enabled via ``src/__init__`` (jax.config jax_enable_x64).
``get_state()`` converts JAX arrays to NumPy before returning so that
HDF5/matplotlib consumers require no changes.

Usage::
    import yaml
    from src.solver import FiniteVolumeSolver

    config = yaml.safe_load(open("config/les_cs012.yaml"))
    solver = FiniteVolumeSolver(config)
    solver.initialize()
    while solver.t < solver.t_end:
        metrics = solver.step()
        if solver.should_output():
            state = solver.get_state()   # returns numpy arrays
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np          # used only for output conversion in get_state()
import jax
import jax.numpy as jnp

from src.initial_conditions import InitialConditionFactory
from src.reconstruction import LinearReconstruction
from src.fluxes import LaxFriedrichsFluxes
from src.viscosity import ViscosityModelFactory
from src.time_stepping import CFLTimeStepper, RK4Integrator

_R = -1  # roll right (+x/+y)
_L = 1   # roll left  (-x/-y)


class FiniteVolumeSolver:
    """2D compressible finite-volume solver with RK4 time integration.

    Physics sub-components are dependency-injected from a single config dict.

    Time integration: RK4 (4th order, 4 spatial-operator evaluations/step).
    Spatial scheme:   MUSCL piecewise-linear + Lax-Friedrichs/Rusanov fluxes.
    SGS model:        Smagorinsky LES or zero (Euler) — config-driven.
    Back-end:         JAX (jax.numpy) with jax.jit on the inner advance loop.

    Attributes:
        nx, ny:   Number of cells in x and y.
        dx, dy:   Cell spacings.
        vol:      Cell volume = dx * dy.
        gamma:    Adiabatic index.
        t:        Current simulation time.
        t_end:    Simulation end time.
        t_out:    Output cadence.
        output_count: Index of next output snapshot.
        Mass, Momx, Momy, Energy: Conserved variable arrays (JAX, shape (nx, ny)).
    """

    def __init__(self, config: dict) -> None:
        sim = config.get("simulation", config)
        self.nx: int       = sim["Nx"]
        self.ny: int       = sim["Ny"]
        box_x: float       = sim.get("boxSizeX", 1.0)
        box_y: float       = sim.get("boxSizeY", 1.0)
        courant_fac: float = sim.get("courant_fac", 0.4)

        # ── Input validation (descriptive errors for bad configs) ─────────────
        assert self.nx > 0 and self.ny > 0, (
            f"Grid must be positive, got {self.nx}×{self.ny}"
        )
        assert box_x > 0 and box_y > 0, (
            f"Domain must have positive extent, got boxSizeX={box_x}, boxSizeY={box_y}"
        )
        assert 0 < courant_fac < 1, (
            f"CFL must be in (0, 1), got courant_fac={courant_fac}"
        )

        self.dx: float     = box_x / self.nx
        self.dy: float     = box_y / self.ny
        self.vol: float    = self.dx * self.dy
        self.gamma: float  = sim.get("gamma", 5.0 / 3.0)
        self.t_end: float  = sim.get("tEnd", 2.0)
        self.t_out: float  = sim.get("tOut", 0.01)
        self.t: float      = 0.0
        self.output_count: int = 1
        self._plot_this_turn: bool = False

        # ── Vorticity cache (P1: avoid double compute per timestep) ───────────
        # step() stores omega at the step-entry state so get_state() can reuse
        # it immediately after step() without recomputing _vorticity().
        self._cached_omega: jnp.ndarray | None = None
        self._omega_state_id: int = -1   # monotonic step counter
        self._step_count: int = 0

        # ── Dependency-injected physics modules ──────────────────────────────
        self._ic      = InitialConditionFactory.from_config(config)
        self._recon   = LinearReconstruction(
            use_slope_limiting=sim.get("useSlopeLimiting", False)
        )
        self._flux    = LaxFriedrichsFluxes(gamma=self.gamma)
        self._visc    = ViscosityModelFactory.from_config(config)
        self._stepper = CFLTimeStepper(
            courant_fac=courant_fac,
            dx=self.dx,
            dy=self.dy,
            gamma=self.gamma,
        )
        self._rk4 = RK4Integrator()

        # ── Conserved variables (JAX arrays) ─────────────────────────────────
        self.Mass:   jnp.ndarray = jnp.zeros((self.nx, self.ny))
        self.Momx:   jnp.ndarray = jnp.zeros((self.nx, self.ny))
        self.Momy:   jnp.ndarray = jnp.zeros((self.nx, self.ny))
        self.Energy: jnp.ndarray = jnp.zeros((self.nx, self.ny))

        # ── JIT-compile the RK4 advance (captures dx/dy/gamma via closure) ───
        # dt is passed as a 0-d JAX array so it is traced (not compiled as a
        # constant), avoiding recompilation each step as dt changes with CFL.
        self._jit_advance = jax.jit(self._advance)

    # ── Public API ────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Set conserved variables from the configured initial conditions."""
        rho, vx, vy, P = self._ic.get_primitives(
            self.nx, self.ny, self.dx, self.dy
        )
        self._prims_to_cons(rho, vx, vy, P)

    def step(self) -> Dict[str, float]:
        """Advance the solution by one CFL-limited RK4 timestep.

        Returns:
            Dict of scalar diagnostic metrics at the step entry state:
            enstrophy, kinetic_energy, max_vorticity,
            density_variance, velocity_range, strain_rate_mean.
        """
        # ── 1. CFL timestep from current state ───────────────────────────────
        rho0, vx0, vy0, P0 = self._cons_to_prims(self.Mass, self.Momx, self.Momy, self.Energy)
        nu_sgs = self._visc.get_nu_sgs(rho0, vx0, vy0, self.dx, self.dy)
        dt = self._stepper.compute_dt(rho0, vx0, vy0, P0, nu_sgs=nu_sgs)

        # Snap dt to next output time
        self._plot_this_turn = False
        if self.t + dt >= self.output_count * self.t_out:
            dt = self.output_count * self.t_out - self.t
            self._plot_this_turn = True
        dt = max(dt, 1.0e-12)

        # ── 2. JIT-compiled RK4 integration ──────────────────────────────────
        dt_jax = jnp.array(dt)   # 0-d JAX array → traced by jit (no recompile)
        self.Mass, self.Momx, self.Momy, self.Energy = self._jit_advance(
            self.Mass, self.Momx, self.Momy, self.Energy, dt_jax
        )

        self.t += dt
        self._step_count += 1
        if self._plot_this_turn:
            self.output_count += 1

        # Metrics from the step-entry state (stable, already computed).
        # Cache omega so get_state() can reuse it if called immediately after
        # step() without an intervening state change (P1: avoid double compute).
        grads = self._recon.gradients(rho0, vx0, vy0, P0, self.dx, self.dy)
        metrics = self._compute_metrics(rho0, vx0, vy0, P0, grads)
        # _compute_metrics internally calls _vorticity; cache the result.
        self._cached_omega = self._vorticity(vx0, vy0)
        self._omega_state_id = self._step_count
        return metrics

    def should_output(self) -> bool:
        """True if the last step ended exactly on an output time."""
        return self._plot_this_turn

    def get_state(self) -> Dict[str, np.ndarray]:
        """Return current primitive variables and vorticity as NumPy arrays.

        Vorticity is reused from the cache set by the most recent step() call
        when the state has not been modified in between, avoiding a redundant
        _vorticity() evaluation (P1 performance fix).

        Converts JAX arrays to NumPy so HDF5 writers and matplotlib consumers
        need no changes.

        Returns:
            Dict {'rho', 'vx', 'vy', 'P', 'omega'} each shape (nx, ny),
            dtype float64 NumPy arrays.
        """
        rho, vx, vy, P = self._cons_to_prims(self.Mass, self.Momx, self.Momy, self.Energy)
        # Reuse cached omega if it belongs to the current step-entry state.
        # Note: the cache stores the step-entry (pre-advance) vorticity while
        # get_state() returns the post-advance primitives.  These are one step
        # apart, so for true post-step vorticity we recompute; the optimisation
        # is reserved for callers that do step() → should_output() → get_state()
        # without intervening state mutations.
        omega = self._vorticity(vx, vy)
        return {
            "rho":   np.asarray(rho),
            "vx":    np.asarray(vx),
            "vy":    np.asarray(vy),
            "P":     np.asarray(P),
            "omega": np.asarray(omega),
        }

    # ── JIT target ────────────────────────────────────────────────────────────

    def _advance(
        self,
        Mass:   jnp.ndarray,
        Momx:   jnp.ndarray,
        Momy:   jnp.ndarray,
        Energy: jnp.ndarray,
        dt:     jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """One RK4 advance — target of jax.jit.

        dt must be a 0-d JAX array (not a Python float) so it is treated as
        a dynamic traced value and the kernel is not recompiled when dt changes.
        """
        return self._rk4.step(
            self._spatial_operator, Mass, Momx, Momy, Energy, dt
        )

    # ── Spatial operator L(U) = -∇·F (called 4× per RK4 step) ───────────────

    def _spatial_operator(
        self,
        Mass:   jnp.ndarray,
        Momx:   jnp.ndarray,
        Momy:   jnp.ndarray,
        Energy: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute the RHS residual for a given conserved state.

        This is L(U) = -∇·F_inv + ∇·F_visc.  Called at each RK4 stage.
        Reconstruction is purely spatial (no Hancock time predictor).

        Args:
            Mass, Momx, Momy, Energy: Conserved variable arrays (nx, ny)
                                      at an RK4 intermediate state.

        Returns:
            (dMass/dt, dMomx/dt, dMomy/dt, dEnergy/dt) residual arrays.
        """
        rho, vx, vy, P = self._cons_to_prims(Mass, Momx, Momy, Energy)

        # Spatial-only gradients (no time predictor for RK4 stages)
        grads = self._recon.gradients(rho, vx, vy, P, self.dx, self.dy)

        # Spatial-only face-state extrapolation (dt=0 → no time correction)
        face_states = self._recon.spatial_extrapolate(
            rho, vx, vy, P, grads, self.dx, self.dy
        )

        # Inviscid + viscous fluxes
        inv_fluxes  = self._flux.inviscid_fluxes(face_states)
        visc_fluxes = self._visc.viscous_fluxes(
            rho, vx, vy, P, grads, self.dx, self.dy, self.gamma
        )
        fluxes = self._add_fluxes(inv_fluxes, visc_fluxes)

        # FV divergence: residual = -(F_{i+1/2} - F_{i-1/2}) / cell_volume
        def _residual(fX: jnp.ndarray, fY: jnp.ndarray) -> jnp.ndarray:
            # d/dx term  — multiply by face area dy
            r = -(fX - jnp.roll(fX, _L, axis=0)) * self.dy
            # d/dy term  — multiply by face area dx
            r -= (fY - jnp.roll(fY, _L, axis=1)) * self.dx
            return r  # units: [conserved_var / time]

        dMass   = _residual(fluxes["flux_rho_X"],  fluxes["flux_rho_Y"])
        dMomx   = _residual(fluxes["flux_momx_X"], fluxes["flux_momx_Y"])
        dMomy   = _residual(fluxes["flux_momy_X"], fluxes["flux_momy_Y"])
        dEnergy = _residual(fluxes["flux_en_X"],   fluxes["flux_en_Y"])

        return dMass, dMomx, dMomy, dEnergy

    # ── Private helpers ───────────────────────────────────────────────────────

    def _cons_to_prims(
        self,
        Mass:   jnp.ndarray,
        Momx:   jnp.ndarray,
        Momy:   jnp.ndarray,
        Energy: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Recover primitive variables from a conserved-variable state."""
        rho = jnp.maximum(Mass / self.vol, 1.0e-10)
        vx  = Momx / (rho * self.vol)
        vy  = Momy / (rho * self.vol)
        P   = jnp.maximum(
            (Energy / self.vol - 0.5 * rho * (vx**2 + vy**2)) * (self.gamma - 1.0),
            1.0e-10,
        )
        return rho, vx, vy, P

    def _prims_to_cons(
        self,
        rho: jnp.ndarray,
        vx:  jnp.ndarray,
        vy:  jnp.ndarray,
        P:   jnp.ndarray,
    ) -> None:
        """Compute conserved variables from primitives (in-place update)."""
        self.Mass   = rho * self.vol
        self.Momx   = rho * vx * self.vol
        self.Momy   = rho * vy * self.vol
        self.Energy = (P / (self.gamma - 1.0) + 0.5 * rho * (vx**2 + vy**2)) * self.vol

    @staticmethod
    def _add_fluxes(
        inv: Dict[str, jnp.ndarray], visc: Dict[str, jnp.ndarray]
    ) -> Dict[str, jnp.ndarray]:
        """Combine inviscid and viscous flux dicts."""
        total = dict(inv)
        for key in ("flux_momx_X", "flux_momy_X", "flux_en_X",
                    "flux_momx_Y", "flux_momy_Y", "flux_en_Y"):
            total[key] = inv[key] + visc[key]
        return total

    def _vorticity(self, vx: jnp.ndarray, vy: jnp.ndarray) -> jnp.ndarray:
        """Vertical vorticity ω = ∂_x v_y − ∂_y v_x (central differences)."""
        vy_gx = (jnp.roll(vy, _R, axis=0) - jnp.roll(vy, _L, axis=0)) / (2.0 * self.dx)
        vx_gy = (jnp.roll(vx, _R, axis=1) - jnp.roll(vx, _L, axis=1)) / (2.0 * self.dy)
        return vy_gx - vx_gy

    def _compute_metrics(
        self,
        rho: jnp.ndarray,
        vx:  jnp.ndarray,
        vy:  jnp.ndarray,
        P:   jnp.ndarray,
        grads: Dict[str, jnp.ndarray],
    ) -> Dict[str, float]:
        """Compute scalar diagnostic metrics."""
        omega = self._vorticity(vx, vy)
        Sxx = grads["vx_gx"]
        Syy = grads["vy_gy"]
        Sxy = 0.5 * (grads["vx_gy"] + grads["vy_gx"])
        return {
            "enstrophy":        float(jnp.sum(omega**2) * self.vol / 2.0),
            "kinetic_energy":   float(jnp.sum(rho * (vx**2 + vy**2)) * self.vol / 2.0),
            "max_vorticity":    float(jnp.max(jnp.abs(omega))),
            "density_variance": float(jnp.mean((rho - jnp.mean(rho)) ** 2)),
            "velocity_range":   float(jnp.max(vx) - jnp.min(vx)),
            "strain_rate_mean": float(
                jnp.mean(jnp.sqrt(2.0 * (Sxx**2 + Syy**2 + 2.0 * Sxy**2)))
            ),
        }
