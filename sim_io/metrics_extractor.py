"""MetricsExtractor — stateless computation of physical diagnostics.

All methods are static so this class requires no state; it acts purely
as a namespace for diagnostic functions.

Metrics:
    enstrophy:        E(t) = ½ ∫|ω|² dV       (resolved vortical activity)
    kinetic_energy:   KE(t) = ½ ∫ρ|v|² dV      (total resolved KE)
    max_vorticity:    max |ω|                    (peak vortex strength)
    density_variance: ⟨(ρ − ρ̄)²⟩               (mixing intensity)
    velocity_range:   max(vx) − min(vx)          (shear indicator)
    strain_rate_mean: ⟨|S|⟩                     (mean strain)
    spectral_peak_k:  argmax_{k} Ê(k)           (dominant wavenumber in ρ)

Mathematical note
-----------------
For 2D compressible (non-viscous) Euler the theoretical enstrophy budget
includes a baroclinic production term:
    dE/dt = ∫ω · (∇ρ × ∇P)/ρ² dV − 2ν∫|∇ω|² dV
If ν = 0 (Euler), enstrophy is NOT conserved due to baroclinicity;
sustained enstrophy over time is evidence of resolved small scales.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

_R = -1
_L = 1


class MetricsExtractor:
    """Compute physical diagnostics from primitive field arrays."""

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    @staticmethod
    def vorticity(vx: np.ndarray, vy: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """Vertical vorticity ω = ∂_x v_y − ∂_y v_x (central differences)."""
        vy_gx = (np.roll(vy, _R, axis=0) - np.roll(vy, _L, axis=0)) / (2.0 * dx)
        vx_gy = (np.roll(vx, _R, axis=1) - np.roll(vx, _L, axis=1)) / (2.0 * dy)
        return vy_gx - vx_gy

    # ------------------------------------------------------------------
    # Scalar diagnostics
    # ------------------------------------------------------------------

    @staticmethod
    def enstrophy(omega: np.ndarray, vol: float) -> float:
        """E(t) = ½ ∫|ω|² dV  (discrete sum)."""
        return float(np.sum(omega ** 2) * vol / 2.0)

    @staticmethod
    def kinetic_energy(
        rho: np.ndarray, vx: np.ndarray, vy: np.ndarray, vol: float
    ) -> float:
        """KE(t) = ½ ∫ρ(vx²+vy²) dV."""
        return float(np.sum(rho * (vx ** 2 + vy ** 2)) * vol / 2.0)

    @staticmethod
    def max_vorticity(omega: np.ndarray) -> float:
        """Peak absolute vorticity."""
        return float(np.max(np.abs(omega)))

    @staticmethod
    def density_variance(rho: np.ndarray) -> float:
        """⟨(ρ − ρ̄)²⟩."""
        return float(np.mean((rho - np.mean(rho)) ** 2))

    @staticmethod
    def velocity_range(vx: np.ndarray) -> float:
        """max(vx) − min(vx): measure of shear layer broadening."""
        return float(np.max(vx) - np.min(vx))

    @staticmethod
    def strain_rate_mean(
        vx: np.ndarray, vy: np.ndarray, dx: float, dy: float
    ) -> float:
        """Domain-averaged strain-rate magnitude ⟨|S|⟩."""
        vx_gx = (np.roll(vx, _R, 0) - np.roll(vx, _L, 0)) / (2.0 * dx)
        vx_gy = (np.roll(vx, _R, 1) - np.roll(vx, _L, 1)) / (2.0 * dy)
        vy_gx = (np.roll(vy, _R, 0) - np.roll(vy, _L, 0)) / (2.0 * dx)
        vy_gy = (np.roll(vy, _R, 1) - np.roll(vy, _L, 1)) / (2.0 * dy)
        Sxx = vx_gx - (vx_gx + vy_gy) / 3.0
        Syy = vy_gy - (vx_gx + vy_gy) / 3.0
        Sxy = 0.5 * (vx_gy + vy_gx)
        S_mag = np.sqrt(2.0 * (Sxx ** 2 + Syy ** 2 + 2.0 * Sxy ** 2))
        return float(np.mean(S_mag))

    @staticmethod
    def spectral_peak_wavenumber(rho: np.ndarray) -> int:
        """Index k of peak in 1D shell-averaged power spectrum of ρ."""
        fft2 = np.fft.fft2(rho - np.mean(rho))
        power = np.abs(fft2) ** 2
        E_k = power.mean(axis=1)[:rho.shape[0] // 2]
        return int(np.argmax(E_k[1:]) + 1)

    # ------------------------------------------------------------------
    # Combined call
    # ------------------------------------------------------------------

    def compute_all(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,       # noqa: F841  (reserved for future use)
        dx: float,
        dy: float,
        vol: float,
    ) -> Dict[str, float]:
        """Compute all scalar diagnostics in one call.

        Args:
            rho, vx, vy, P: Primitive field arrays.
            dx, dy:         Grid spacings.
            vol:            Cell volume = dx * dy.

        Returns:
            Dict of named scalar metrics.
        """
        omega = self.vorticity(vx, vy, dx, dy)
        return {
            "enstrophy":       self.enstrophy(omega, vol),
            "kinetic_energy":  self.kinetic_energy(rho, vx, vy, vol),
            "max_vorticity":   self.max_vorticity(omega),
            "density_variance": self.density_variance(rho),
            "velocity_range":  self.velocity_range(vx),
            "strain_rate_mean": self.strain_rate_mean(vx, vy, dx, dy),
            "spectral_peak_k": float(self.spectral_peak_wavenumber(rho)),
        }
