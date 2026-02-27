"""CFL-based adaptive timestep calculator.

Supports both pure inviscid (Euler) and LES modes. When LES viscosity is
present, the viscous stability constraint ν/Δ² is included.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CFLTimeStepper:
    """Compute the maximum admissible timestep based on the CFL condition.

    For the inviscid Euler equations the CFL wave-speed is |u| + c_s, where
    c_s = sqrt(gamma * P / rho) is the local sound speed.

    For LES modes an additional viscous stability constraint is imposed:
        dt_visc = courant_fac * Δ² / (2 * nu_sgs_max)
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

    def compute_dt(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,
        nu_sgs: np.ndarray | None = None,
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
        c_s = np.sqrt(self.gamma * np.maximum(P, 1.0e-10) / np.maximum(rho, 1.0e-10))
        wave_speed = c_s + np.sqrt(vx ** 2 + vy ** 2)

        h_min = min(self.dx, self.dy)
        dt_inv = self.courant_fac * h_min / np.max(wave_speed)

        if nu_sgs is not None and np.any(nu_sgs > 0.0):
            nu_max = np.max(nu_sgs)
            h2 = min(self.dx, self.dy) ** 2
            dt_visc = 0.5 * h2 / (nu_max + 1.0e-30)
            return float(min(dt_inv, dt_visc))

        return float(dt_inv)
