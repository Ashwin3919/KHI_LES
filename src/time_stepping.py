"""CFL-based adaptive timestep calculator and Runge-Kutta 4 integrator.

Runge-Kutta 4 (classical, 4-stage):
    k1 = L(U^n)
    k2 = L(U^n + dt/2 · k1)
    k3 = L(U^n + dt/2 · k2)
    k4 = L(U^n +  dt  · k3)
    U^{n+1} = U^n + dt/6 · (k1 + 2·k2 + 2·k3 + k4)

This is 4th-order accurate in time (vs the Hancock predictor which is 2nd
order).  Each stage computes spatial fluxes from intermediate conserved
variables, so the spatial scheme order (2nd-order FV) sets the overall order.

All array operations use JAX (jax.numpy).  The RK4 step function is a
static method suitable for use as an inner target of jax.jit.

References:
    Gottlieb & Shu (1998) — TVD Runge-Kutta for conservation laws.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import jax.numpy as jnp


@dataclass
class CFLTimeStepper:
    """Compute the maximum admissible timestep based on the CFL condition.

    For the inviscid Euler equations the CFL wave-speed is |u| + c_s, where
    c_s = sqrt(gamma * P / rho) is the local sound speed.

    For LES modes an additional viscous stability constraint is imposed:
        dt_visc = 0.5 * Δ² / nu_sgs_max
    The minimum of dt_inv and dt_visc is returned.

    Attributes:
        courant_fac: CFL number (≤ 0.5 for explicit 2nd-order schemes).
        dx: Grid spacing in x.
        dy: Grid spacing in y.
        gamma: Adiabatic index.
    """

    courant_fac: float
    dx: float
    dy: float
    gamma: float

    def __post_init__(self) -> None:
        assert self.dx > 0 and self.dy > 0, (
            f"Grid spacings must be positive, got dx={self.dx}, dy={self.dy}"
        )
        assert 0 < self.courant_fac < 1, (
            f"CFL must be in (0, 1), got courant_fac={self.courant_fac}"
        )
        assert self.gamma > 1.0, (
            f"Adiabatic index must be > 1, got gamma={self.gamma}"
        )

    def compute_dt(
        self,
        rho: jnp.ndarray,
        vx: jnp.ndarray,
        vy: jnp.ndarray,
        P: jnp.ndarray,
        nu_sgs: jnp.ndarray | None = None,
    ) -> float:
        """Compute the CFL-limited timestep.

        Args:
            rho: Density, shape (nx, ny).
            vx, vy: Velocity components.
            P: Pressure.
            nu_sgs: Optional SGS viscosity field.  If given, the viscous
                    stability constraint is also applied.

        Returns:
            Scalar timestep dt > 0.
        """
        c_s = jnp.sqrt(self.gamma * jnp.maximum(P, 1.0e-10) / jnp.maximum(rho, 1.0e-10))
        wave_speed = c_s + jnp.sqrt(vx ** 2 + vy ** 2)

        h_min = min(self.dx, self.dy)
        dt_inv = float(self.courant_fac * h_min / jnp.max(wave_speed))

        # bool() is required: jnp.any() returns a JAX scalar, not a Python bool.
        if nu_sgs is not None and bool(jnp.any(nu_sgs > 0.0)):
            nu_max = float(jnp.max(nu_sgs))
            h2 = min(self.dx, self.dy) ** 2
            dt_visc = 0.5 * h2 / (nu_max + 1.0e-30)
            return float(min(dt_inv, dt_visc))

        return float(dt_inv)


# Type alias for the spatial operator L(U) → residual dict.
# Signature:  L(Mass, Momx, Momy, Energy) → (dMass, dMomx, dMomy, dEnergy)
SpatialOperator = Callable[
    [jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
]


class RK4Integrator:
    """Classical 4th-order Runge-Kutta time integrator for conservation laws.

    The scheme treats the conserved-variable update as::

        dU/dt = L(U)

    where L is the spatial operator (flux divergence + viscous terms).
    Four evaluations of L are made per timestep.

    The integrator is stateless — it holds no arrays; all state lives in
    the caller (FiniteVolumeSolver).

    Usage::

        integrator = RK4Integrator()
        U_new = integrator.step(L_operator, U_curr, dt)
    """

    @staticmethod
    def step(
        L: SpatialOperator,
        Mass:   jnp.ndarray,
        Momx:   jnp.ndarray,
        Momy:   jnp.ndarray,
        Energy: jnp.ndarray,
        dt: float,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Advance conserved variables by one RK4 step.

        Args:
            L:      Spatial operator callable.  Signature:
                    ``(Mass, Momx, Momy, Energy) → (dM, dMx, dMy, dE)``
            Mass, Momx, Momy, Energy: Current conserved vars (nx, ny).
            dt: Timestep.

        Returns:
            Updated (Mass, Momx, Momy, Energy) arrays.
        """
        # Stage 1 — evaluate at t^n
        k1_m, k1_mx, k1_my, k1_e = L(Mass, Momx, Momy, Energy)

        # Stage 2 — evaluate at t^n + dt/2  (midpoint)
        k2_m, k2_mx, k2_my, k2_e = L(
            Mass   + 0.5 * dt * k1_m,
            Momx   + 0.5 * dt * k1_mx,
            Momy   + 0.5 * dt * k1_my,
            Energy + 0.5 * dt * k1_e,
        )

        # Stage 3 — evaluate at t^n + dt/2  (refined midpoint)
        k3_m, k3_mx, k3_my, k3_e = L(
            Mass   + 0.5 * dt * k2_m,
            Momx   + 0.5 * dt * k2_mx,
            Momy   + 0.5 * dt * k2_my,
            Energy + 0.5 * dt * k2_e,
        )

        # Stage 4 — evaluate at t^n + dt  (end-point)
        k4_m, k4_mx, k4_my, k4_e = L(
            Mass   + dt * k3_m,
            Momx   + dt * k3_mx,
            Momy   + dt * k3_my,
            Energy + dt * k3_e,
        )

        dt6 = dt / 6.0
        return (
            Mass   + dt6 * (k1_m  + 2.0 * k2_m  + 2.0 * k3_m  + k4_m),
            Momx   + dt6 * (k1_mx + 2.0 * k2_mx + 2.0 * k3_mx + k4_mx),
            Momy   + dt6 * (k1_my + 2.0 * k2_my + 2.0 * k3_my + k4_my),
            Energy + dt6 * (k1_e  + 2.0 * k2_e  + 2.0 * k3_e  + k4_e),
        )
