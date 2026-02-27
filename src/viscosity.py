"""SGS viscosity models for compressible LES.

For non-viscous (inviscid) fluids the molecular viscosity is zero.
Only the subgrid-scale (SGS) term ν_sgs from the Smagorinsky model
contributes, providing physically motivated dissipation of sub-filter scales.

Smagorinsky model:
    ν_sgs = (Cs * Δ)^2 * |S|
where:
    Δ  = sqrt(dx * dy)               (filter width, 2D geometric mean)
    |S| = sqrt(2 * S_ij * S_ij)      (strain-rate magnitude)
    S_ij = 0.5 * (∂_i v_j + ∂_j v_i) (strain-rate tensor)

Viscous SGS stress (non-viscous: ν_mol = 0):
    τ_ij = ν_sgs * (∂_i v_j + ∂_j v_i - 2/3 δ_ij ∇·v)

Heat flux is also modelled with SGS Prandtl number Pr_sgs ≈ 0.9.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Type

import numpy as np

_R = -1
_L = 1


class ViscosityModel(abc.ABC):
    """Abstract base for viscosity / SGS models."""

    @abc.abstractmethod
    def get_nu_sgs(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        dx: float,
        dy: float,
    ) -> np.ndarray:
        """Return the SGS eddy viscosity field ν_sgs (shape same as rho)."""

    @abc.abstractmethod
    def viscous_fluxes(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,
        grads: Dict[str, np.ndarray],
        dx: float,
        dy: float,
        gamma: float,
    ) -> Dict[str, np.ndarray]:
        """Return viscous flux corrections (zero for Euler model).

        Returns a dict with the same keys as LaxFriedrichsFluxes:
            flux_momx_X, flux_momy_X, flux_en_X,
            flux_momx_Y, flux_momy_Y, flux_en_Y.
        Density flux has no viscous contribution (flux_rho_X/Y = 0).
        """


@dataclass
class EulerViscosity(ViscosityModel):
    """Zero viscosity — purely inviscid Euler model."""

    def get_nu_sgs(self, rho, vx, vy, dx, dy) -> np.ndarray:
        return np.zeros_like(rho)

    def viscous_fluxes(self, rho, vx, vy, P, grads, dx, dy, gamma) -> Dict[str, np.ndarray]:
        zero = np.zeros_like(rho)
        return {
            "flux_momx_X": zero, "flux_momy_X": zero, "flux_en_X": zero,
            "flux_momx_Y": zero, "flux_momy_Y": zero, "flux_en_Y": zero,
        }


@dataclass
class SmagorinskyLES(ViscosityModel):
    """Smagorinsky subgrid-scale model for non-viscous compressible LES.

    SGS eddy viscosity:
        ν_sgs(x) = (Cs · Δ)² · |S(x)|

    Only SGS viscosity is applied (ν_mol = 0 for non-viscous fluid).
    The viscous stress tensor and SGS heat flux correction are added
    to the inviscid fluxes via cell-centred averaging.

    Attributes:
        Cs:     Smagorinsky constant (typically 0.1 – 0.18 for KHI).
        Pr_sgs: SGS Prandtl number (≈ 0.9 for compressible flows).
    """

    Cs: float = 0.12
    Pr_sgs: float = 0.9

    def _strain_rate(
        self, vx: np.ndarray, vy: np.ndarray, dx: float, dy: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute strain-rate components and magnitude.

        Returns:
            (Sxx, Syy, Sxy, |S|)
        """
        vx_gx = (np.roll(vx, _R, 0) - np.roll(vx, _L, 0)) / (2.0 * dx)
        vx_gy = (np.roll(vx, _R, 1) - np.roll(vx, _L, 1)) / (2.0 * dy)
        vy_gx = (np.roll(vy, _R, 0) - np.roll(vy, _L, 0)) / (2.0 * dx)
        vy_gy = (np.roll(vy, _R, 1) - np.roll(vy, _L, 1)) / (2.0 * dy)
        div_v = vx_gx + vy_gy

        Sxx = vx_gx - div_v / 3.0
        Syy = vy_gy - div_v / 3.0
        Sxy = 0.5 * (vx_gy + vy_gx)
        S_mag = np.sqrt(2.0 * (Sxx**2 + Syy**2 + 2.0 * Sxy**2))
        return Sxx, Syy, Sxy, S_mag, vx_gx, vx_gy, vy_gx, vy_gy, div_v

    def get_nu_sgs(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        dx: float,
        dy: float,
    ) -> np.ndarray:
        """Compute the Smagorinsky eddy viscosity field."""
        Delta = np.sqrt(dx * dy)
        _, _, _, S_mag, *_ = self._strain_rate(vx, vy, dx, dy)
        return (self.Cs * Delta) ** 2 * S_mag

    def viscous_fluxes(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,
        grads: Dict[str, np.ndarray],
        dx: float,
        dy: float,
        gamma: float,
    ) -> Dict[str, np.ndarray]:
        """Compute SGS viscous flux corrections using Smagorinsky model.

        The viscous fluxes are added to the inviscid fluxes computed by
        LaxFriedrichsFluxes.  Cell-centred stress tensors are averaged to
        approximate face values (first-order face interpolation).

        For non-viscous fluid (ν_mol = 0):
            τ_ij = ν_sgs * (S_ij - 1/3 δ_ij ∇·v)  (deviatoric, traceless)
            q_i  = -κ_sgs * ∂_i T  ≈ -κ_sgs * (1/(ρ·c_v)) * ∂_i P
        """
        Sxx, Syy, Sxy, S_mag, vx_gx, vx_gy, vy_gx, vy_gy, div_v = self._strain_rate(
            vx, vy, dx, dy
        )
        Delta = np.sqrt(dx * dy)
        nu_sgs = (self.Cs * Delta) ** 2 * S_mag

        # Deviatoric stress tensor components (traceless by construction)
        tau_xx = 2.0 * nu_sgs * Sxx   # = nu_sgs*(2*vx_gx - 2/3*div_v)
        tau_yy = 2.0 * nu_sgs * Syy   # = nu_sgs*(2*vy_gy - 2/3*div_v)
        tau_xy = 2.0 * nu_sgs * Sxy   # = nu_sgs*(vx_gy + vy_gx)

        # SGS thermal conductivity (SGS Prandtl number Pr_sgs)
        # κ_sgs = ρ * ν_sgs * c_p / Pr_sgs   (c_p = γ/(γ-1) for ideal gas)
        kappa_sgs = rho * nu_sgs * gamma / ((gamma - 1.0) * self.Pr_sgs)

        # Temperature gradient (ideal gas: T ~ P/rho)
        T = np.maximum(P, 1.0e-10) / np.maximum(rho, 1.0e-10)
        T_gx = (np.roll(T, _R, 0) - np.roll(T, _L, 0)) / (2.0 * dx)
        T_gy = (np.roll(T, _R, 1) - np.roll(T, _L, 1)) / (2.0 * dy)
        qx = -kappa_sgs * T_gx
        qy = -kappa_sgs * T_gy

        # --- X-face viscous fluxes (face averages of cell-centred tensors) ---
        # Simple average of cell and right neighbour values as face estimate
        def face_x(q):
            return 0.5 * (q + np.roll(q, _R, axis=0))

        def face_y(q):
            return 0.5 * (q + np.roll(q, _R, axis=1))

        f_momx_X_v = face_x(tau_xx)
        f_momy_X_v = face_x(tau_xy)
        f_en_X_v   = face_x(vx * tau_xx + vy * tau_xy - qx)

        f_momx_Y_v = face_y(tau_xy)
        f_momy_Y_v = face_y(tau_yy)
        f_en_Y_v   = face_y(vx * tau_xy + vy * tau_yy - qy)

        return {
            "flux_momx_X": f_momx_X_v,
            "flux_momy_X": f_momy_X_v,
            "flux_en_X":   f_en_X_v,
            "flux_momx_Y": f_momx_Y_v,
            "flux_momy_Y": f_momy_Y_v,
            "flux_en_Y":   f_en_Y_v,
        }


class ViscosityModelFactory:
    """Build ViscosityModel instances from a config dict."""

    _registry: Dict[str, Type[ViscosityModel]] = {
        "euler":       EulerViscosity,
        "smagorinsky": SmagorinskyLES,
    }

    @classmethod
    def from_config(cls, config: dict) -> ViscosityModel:
        """Instantiate the correct model from ``config['viscosity']``.

        Args:
            config: Full simulation config dict.

        Returns:
            Configured ViscosityModel.

        Raises:
            ValueError: If model name is unregistered.
        """
        visc_cfg = config.get("viscosity", {})
        model_name = visc_cfg.get("model", "euler").lower()

        if model_name not in cls._registry:
            raise ValueError(
                f"Unknown viscosity model '{model_name}'. "
                f"Available: {list(cls._registry)}"
            )

        cls_ref = cls._registry[model_name]

        if model_name == "euler":
            return cls_ref()
        elif model_name == "smagorinsky":
            return cls_ref(
                Cs=float(visc_cfg.get("Cs", 0.12)),
                Pr_sgs=float(visc_cfg.get("Pr_sgs", 0.9)),
            )
        else:
            return cls_ref()
