"""Local Lax-Friedrichs (Rusanov) flux calculator for compressible Euler equations.

Computes inviscid numerical fluxes through cell faces using the
Lax-Friedrichs / Rusanov Riemann solver, which adds a stabilising
dissipation term proportional to the local maximum wave speed:

    F_LF = F*(U_L, U_R) - C/2 * (U_R - U_L)

where C = max(|u_L| + c_L, |u_R| + c_R) is the Rusanov signal speed.

All array operations use JAX (jax.numpy), enabling JIT compilation via
jax.jit when called from FiniteVolumeSolver._spatial_operator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import jax.numpy as jnp


@dataclass
class LaxFriedrichsFluxes:
    """Compute 2D inviscid numerical fluxes via local Lax-Friedrichs.

    Attributes:
        gamma: Adiabatic index.
    """

    gamma: float

    def inviscid_fluxes(
        self, face_states: Dict[str, jnp.ndarray]
    ) -> Dict[str, jnp.ndarray]:
        """Calculate face fluxes for all conserved quantities.

        The face-state naming convention (from reconstruction.py):
          - *_XL / *_XR: left/right states at x-faces (axis=0).
          - *_YL / *_YR: left/right states at y-faces (axis=1).
          - 'L' states are already rolled so index [i] is the state from
            cell [i-1] looking rightward, matching cell [i]'s leftward view.

        Args:
            face_states: Dict of shape-(nx,ny) JAX arrays with keys:
                rho_XL, rho_XR, rho_YL, rho_YR,
                vx_XL, ..., vy_..., P_...

        Returns:
            Dict of numerical flux arrays:
                flux_rho_X, flux_rho_Y,
                flux_momx_X, flux_momx_Y,
                flux_momy_X, flux_momy_Y,
                flux_en_X, flux_en_Y.
        """
        g = self.gamma

        rho_XL = face_states["rho_XL"];  rho_XR = face_states["rho_XR"]
        rho_YL = face_states["rho_YL"];  rho_YR = face_states["rho_YR"]
        vx_XL  = face_states["vx_XL"];   vx_XR  = face_states["vx_XR"]
        vx_YL  = face_states["vx_YL"];   vx_YR  = face_states["vx_YR"]
        vy_XL  = face_states["vy_XL"];   vy_XR  = face_states["vy_XR"]
        vy_YL  = face_states["vy_YL"];   vy_YR  = face_states["vy_YR"]
        P_XL   = face_states["P_XL"];    P_XR   = face_states["P_XR"]
        P_YL   = face_states["P_YL"];    P_YR   = face_states["P_YR"]

        # ---- Compute averaged (star) states ----
        rho_Xs = 0.5 * (rho_XL + rho_XR)
        rho_Ys = 0.5 * (rho_YL + rho_YR)
        momx_Xs = 0.5 * (rho_XL * vx_XL + rho_XR * vx_XR)
        momx_Ys = 0.5 * (rho_YL * vx_YL + rho_YR * vx_YR)
        momy_Xs = 0.5 * (rho_XL * vy_XL + rho_XR * vy_XR)
        momy_Ys = 0.5 * (rho_YL * vy_YL + rho_YR * vy_YR)
        en_Xs = 0.5 * (
            P_XL / (g - 1) + 0.5 * rho_XL * (vx_XL ** 2 + vy_XL ** 2)
            + P_XR / (g - 1) + 0.5 * rho_XR * (vx_XR ** 2 + vy_XR ** 2)
        )
        en_Ys = 0.5 * (
            P_YL / (g - 1) + 0.5 * rho_YL * (vx_YL ** 2 + vy_YL ** 2)
            + P_YR / (g - 1) + 0.5 * rho_YR * (vx_YR ** 2 + vy_YR ** 2)
        )

        P_Xs = (g - 1) * (en_Xs - 0.5 * (momx_Xs ** 2 + momy_Xs ** 2) / rho_Xs)
        P_Ys = (g - 1) * (en_Ys - 0.5 * (momx_Ys ** 2 + momy_Ys ** 2) / rho_Ys)

        # ---- Central (inviscid) fluxes ----
        f_rho_X   = momx_Xs
        f_rho_Y   = momy_Ys
        f_momx_X  = momx_Xs ** 2 / rho_Xs + P_Xs
        f_momx_Y  = momy_Ys * momx_Ys / rho_Ys
        f_momy_X  = momx_Xs * momy_Xs / rho_Xs
        f_momy_Y  = momy_Ys ** 2 / rho_Ys + P_Ys
        f_en_X    = (en_Xs + P_Xs) * momx_Xs / rho_Xs
        f_en_Y    = (en_Ys + P_Ys) * momy_Ys / rho_Ys

        # ---- Local Rusanov (Lax-Friedrichs) signal speeds ----
        # C_X: max wave speed at x-faces, using normal component |vx|.
        # C_Y: max wave speed at y-faces, using normal component |vy|.
        # Keeping them separate prevents cross-face contamination.
        cs_XL = jnp.sqrt(g * jnp.maximum(P_XL, 1e-10) / jnp.maximum(rho_XL, 1e-10))
        cs_XR = jnp.sqrt(g * jnp.maximum(P_XR, 1e-10) / jnp.maximum(rho_XR, 1e-10))
        cs_YL = jnp.sqrt(g * jnp.maximum(P_YL, 1e-10) / jnp.maximum(rho_YL, 1e-10))
        cs_YR = jnp.sqrt(g * jnp.maximum(P_YR, 1e-10) / jnp.maximum(rho_YR, 1e-10))

        C_X = jnp.maximum(cs_XL + jnp.abs(vx_XL), cs_XR + jnp.abs(vx_XR))
        C_Y = jnp.maximum(cs_YL + jnp.abs(vy_YL), cs_YR + jnp.abs(vy_YR))

        # ---- Lax-Friedrichs dissipation ----
        def _en(rho_, vx_, vy_, P_):
            return P_ / (g - 1) + 0.5 * rho_ * (vx_ ** 2 + vy_ ** 2)

        f_rho_X  -= C_X * 0.5 * (rho_XL - rho_XR)
        f_rho_Y  -= C_Y * 0.5 * (rho_YL - rho_YR)
        f_momx_X -= C_X * 0.5 * (rho_XL * vx_XL - rho_XR * vx_XR)
        f_momx_Y -= C_Y * 0.5 * (rho_YL * vx_YL - rho_YR * vx_YR)
        f_momy_X -= C_X * 0.5 * (rho_XL * vy_XL - rho_XR * vy_XR)
        f_momy_Y -= C_Y * 0.5 * (rho_YL * vy_YL - rho_YR * vy_YR)
        f_en_X   -= C_X * 0.5 * (_en(rho_XL, vx_XL, vy_XL, P_XL) - _en(rho_XR, vx_XR, vy_XR, P_XR))
        f_en_Y   -= C_Y * 0.5 * (_en(rho_YL, vx_YL, vy_YL, P_YL) - _en(rho_YR, vx_YR, vy_YR, P_YR))

        return {
            "flux_rho_X":  f_rho_X,
            "flux_rho_Y":  f_rho_Y,
            "flux_momx_X": f_momx_X,
            "flux_momx_Y": f_momx_Y,
            "flux_momy_X": f_momy_X,
            "flux_momy_Y": f_momy_Y,
            "flux_en_X":   f_en_X,
            "flux_en_Y":   f_en_Y,
        }
