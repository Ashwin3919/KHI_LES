"""Main finite-volume solver for 2D compressible KHI with optional LES.

FiniteVolumeSolver orchestrates:
  - Grid construction
  - Initial conditions (dependency-injected from config)
  - Linear MUSCL reconstruction
  - Lax-Friedrichs inviscid fluxes
  - Smagorinsky or zero viscous fluxes
  - Conservative variable updates via FV divergence theorem
  - CFL timestep control
  - Per-step metrics extraction

Usage:
    import yaml
    from src.solver import FiniteVolumeSolver

    config = yaml.safe_load(open("config/euler_base.yaml"))
    solver = FiniteVolumeSolver(config)
    solver.initialize()
    while solver.t < solver.t_end:
        metrics = solver.step()
        if solver.should_output():
            state = solver.get_state()
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from src.initial_conditions import InitialConditionFactory
from src.reconstruction import LinearReconstruction
from src.fluxes import LaxFriedrichsFluxes
from src.viscosity import ViscosityModelFactory
from src.time_stepping import CFLTimeStepper

_R = -1  # roll right (+x/+y)
_L = 1   # roll left  (-x/-y)


class FiniteVolumeSolver:
    """2D compressible finite-volume solver with modular physics components.

    All physics sub-components are dependency-injected from a single config
    dict, keeping this class thin and the physics logic in focused modules.

    Attributes:
        nx, ny:   Number of cells in x and y.
        dx, dy:   Cell spacings.
        vol:      Cell volume = dx * dy.
        gamma:    Adiabatic index.
        t:        Current simulation time.
        t_end:    Simulation end time.
        t_out:    Output cadence.
        output_count: Index of next output snapshot.

        Mass, Momx, Momy, Energy: Conserved variable arrays (nx, ny).
    """

    def __init__(self, config: dict) -> None:
        sim = config.get("simulation", config)  # support flat or nested configs
        self.nx: int          = sim["Nx"]
        self.ny: int          = sim["Ny"]
        box_x: float          = sim.get("boxSizeX", 1.0)
        box_y: float          = sim.get("boxSizeY", 1.0)
        self.dx: float        = box_x / self.nx
        self.dy: float        = box_y / self.ny
        self.vol: float       = self.dx * self.dy
        self.gamma: float     = sim.get("gamma", 5.0 / 3.0)
        self.t_end: float     = sim.get("tEnd", 2.0)
        self.t_out: float     = sim.get("tOut", 0.01)
        self.t: float         = 0.0
        self.output_count: int = 1
        self._plot_this_turn: bool = False

        # ---- Dependency injection of physics modules ----
        self._ic      = InitialConditionFactory.from_config(config)
        self._recon   = LinearReconstruction(
            use_slope_limiting=sim.get("useSlopeLimiting", False)
        )
        self._flux    = LaxFriedrichsFluxes(gamma=self.gamma)
        self._visc    = ViscosityModelFactory.from_config(config)
        self._stepper = CFLTimeStepper(
            courant_fac=sim.get("courant_fac", 0.4),
            dx=self.dx,
            dy=self.dy,
            gamma=self.gamma,
        )

        # ---- Conserved variables (initialised in initialize()) ----
        self.Mass:   np.ndarray = np.zeros((self.nx, self.ny))
        self.Momx:   np.ndarray = np.zeros((self.nx, self.ny))
        self.Momy:   np.ndarray = np.zeros((self.nx, self.ny))
        self.Energy: np.ndarray = np.zeros((self.nx, self.ny))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Set conserved variables from initial conditions."""
        rho, vx, vy, P = self._ic.get_primitives(
            self.nx, self.ny, self.dx, self.dy
        )
        self._prims_to_cons(rho, vx, vy, P)

    def step(self) -> Dict[str, float]:
        """Advance the solution by one CFL-limited timestep.

        Returns:
            Dict with scalar diagnostic metrics for this step:
            enstrophy, kinetic_energy, max_vorticity,
            density_variance, velocity_range.
        """
        rho, vx, vy, P = self._cons_to_prims()

        # ---- Timestep ----
        nu_sgs = self._visc.get_nu_sgs(rho, vx, vy, self.dx, self.dy)
        dt = self._stepper.compute_dt(rho, vx, vy, P, nu_sgs=nu_sgs)

        # Snap dt to next output time if needed
        self._plot_this_turn = False
        if self.t + dt >= self.output_count * self.t_out:
            dt = self.output_count * self.t_out - self.t
            self._plot_this_turn = True

        dt = max(dt, 1.0e-12)  # safety floor

        # ---- Gradients + reconstruction ----
        grads = self._recon.gradients(rho, vx, vy, P, self.dx, self.dy)
        face_states = self._recon.extrapolate(
            rho, vx, vy, P, grads, dt, self.dx, self.dy, self.gamma
        )

        # ---- Inviscid fluxes ----
        inv_fluxes = self._flux.inviscid_fluxes(face_states)

        # ---- Viscous fluxes ----
        visc_fluxes = self._visc.viscous_fluxes(
            rho, vx, vy, P, grads, self.dx, self.dy, self.gamma
        )

        # ---- Combine and update ----
        total_fluxes = self._add_fluxes(inv_fluxes, visc_fluxes)
        self._update_cons(total_fluxes, dt)

        self.t += dt
        if self._plot_this_turn:
            self.output_count += 1

        return self._compute_metrics(rho, vx, vy, P, grads)

    def should_output(self) -> bool:
        """True if the last step ended exactly on an output time."""
        return self._plot_this_turn

    def get_state(self) -> Dict[str, np.ndarray]:
        """Return current primitive variables and vorticity.

        Returns:
            Dict: {'rho', 'vx', 'vy', 'P', 'omega'} each shape (nx, ny).
        """
        rho, vx, vy, P = self._cons_to_prims()
        omega = self._vorticity(vx, vy)
        return {"rho": rho, "vx": vx, "vy": vy, "P": P, "omega": omega}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _cons_to_prims(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Recover primitive variables from conserved variables."""
        rho = self.Mass / self.vol
        rho = np.maximum(rho, 1.0e-10)
        vx  = self.Momx / (rho * self.vol)
        vy  = self.Momy / (rho * self.vol)
        P   = (self.Energy / self.vol - 0.5 * rho * (vx**2 + vy**2)) * (self.gamma - 1.0)
        P   = np.maximum(P, 1.0e-10)
        return rho, vx, vy, P

    def _prims_to_cons(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,
    ) -> None:
        """Compute conserved variables from primitive fields (in-place update)."""
        self.Mass   = rho * self.vol
        self.Momx   = rho * vx * self.vol
        self.Momy   = rho * vy * self.vol
        self.Energy = (P / (self.gamma - 1.0) + 0.5 * rho * (vx**2 + vy**2)) * self.vol

    @staticmethod
    def _add_fluxes(
        inv: Dict[str, np.ndarray], visc: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Combine inviscid and viscous flux dicts, returning total fluxes."""
        total: Dict[str, np.ndarray] = dict(inv)  # copy
        for key in ("flux_momx_X", "flux_momy_X", "flux_en_X",
                    "flux_momx_Y", "flux_momy_Y", "flux_en_Y"):
            total[key] = inv[key] + visc[key]
        return total

    def _update_cons(self, fluxes: Dict[str, np.ndarray], dt: float) -> None:
        """Apply FV update:  U^{n+1} = U^n - dt*(F_{i+1/2} - F_{i-1/2}).

        Uses np.roll so F_{i-1/2} = np.roll(F_{i+1/2}, L, axis).
        """
        dx, dy = self.dx, self.dy

        def _apply(U, fX, fY):
            # X-faces
            U = U - dt * dy * fX
            U = U + dt * dy * np.roll(fX, _L, axis=0)
            # Y-faces
            U = U - dt * dx * fY
            U = U + dt * dx * np.roll(fY, _L, axis=1)
            return U

        self.Mass   = _apply(self.Mass,   fluxes["flux_rho_X"],  fluxes["flux_rho_Y"])
        self.Momx   = _apply(self.Momx,   fluxes["flux_momx_X"], fluxes["flux_momx_Y"])
        self.Momy   = _apply(self.Momy,   fluxes["flux_momy_X"], fluxes["flux_momy_Y"])
        self.Energy = _apply(self.Energy, fluxes["flux_en_X"],   fluxes["flux_en_Y"])

    def _vorticity(self, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
        """Compute vertical vorticity ω = ∂_x v_y − ∂_y v_x."""
        vy_gx = (np.roll(vy, _R, axis=0) - np.roll(vy, _L, axis=0)) / (2.0 * self.dx)
        vx_gy = (np.roll(vx, _R, axis=1) - np.roll(vx, _L, axis=1)) / (2.0 * self.dy)
        return vy_gx - vx_gy

    def _compute_metrics(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,
        grads: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        """Compute scalar diagnostic metrics from current primitive fields."""
        omega = self._vorticity(vx, vy)
        enstrophy      = float(np.sum(omega**2) * self.vol / 2.0)
        kinetic_energy = float(np.sum(rho * (vx**2 + vy**2)) * self.vol / 2.0)
        max_vorticity  = float(np.max(np.abs(omega)))
        rho_bar        = float(np.mean(rho))
        density_var    = float(np.mean((rho - rho_bar) ** 2))
        velocity_range = float(np.max(vx) - np.min(vx))
        Sxx = grads["vx_gx"]
        Syy = grads["vy_gy"]
        Sxy = 0.5 * (grads["vx_gy"] + grads["vy_gx"])
        strain_mag_mean = float(
            np.mean(np.sqrt(2.0 * (Sxx**2 + Syy**2 + 2.0 * Sxy**2)))
        )
        return {
            "enstrophy":       enstrophy,
            "kinetic_energy":  kinetic_energy,
            "max_vorticity":   max_vorticity,
            "density_variance": density_var,
            "velocity_range":  velocity_range,
            "strain_rate_mean": strain_mag_mean,
        }
