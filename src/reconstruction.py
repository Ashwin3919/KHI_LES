"""Linear reconstruction with optional slope limiting for finite-volume scheme.

Implements piecewise-linear MUSCL extrapolation in space and half-step
prediction in time (Hancock predictor) following Mocz (2016).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

_R = -1  # roll direction: right (+x / +y)
_L = 1   # roll direction: left  (-x / -y)


def _central_gradient_x(field: np.ndarray, dx: float) -> np.ndarray:
    """Second-order central difference in x (axis=0), periodic BCs."""
    return (np.roll(field, _R, axis=0) - np.roll(field, _L, axis=0)) / (2.0 * dx)


def _central_gradient_y(field: np.ndarray, dy: float) -> np.ndarray:
    """Second-order central difference in y (axis=1), periodic BCs."""
    return (np.roll(field, _R, axis=1) - np.roll(field, _L, axis=1)) / (2.0 * dy)


def _slope_limit_1d(grad: np.ndarray, phi: np.ndarray, h: float, axis: int) -> np.ndarray:
    """Apply minmod-style slope limiter along one axis.

    Limits the gradient so that no new extrema are introduced at cell faces.
    The MinMod limiter is applied in two passes (forward and backward).

    Args:
        grad:  Cell-centred gradient array.
        phi:   Primitive field array.
        h:     Grid spacing in the limiting direction.
        axis:  0 for x, 1 for y.

    Returns:
        Limited gradient array (same shape).
    """
    eps = 1.0e-8
    denom = grad + eps * (grad == 0)

    # Forward pass: ratio with left-neighbour difference
    r_fwd = (phi - np.roll(phi, _L, axis=axis)) / (h * denom)
    grad = np.maximum(0.0, np.minimum(1.0, r_fwd)) * grad

    # Recompute denom after first pass
    denom = grad + eps * (grad == 0)

    # Backward pass: ratio with right-neighbour difference
    r_bwd = -(phi - np.roll(phi, _R, axis=axis)) / (h * denom)
    grad = np.maximum(0.0, np.minimum(1.0, r_bwd)) * grad

    return grad


@dataclass
class LinearReconstruction:
    """Piecewise-linear MUSCL reconstruction with optional MinMod slope limiting.

    Attributes:
        use_slope_limiting: Enable MinMod limiter to suppress oscillations.
    """

    use_slope_limiting: bool = False

    def gradients(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,
        dx: float,
        dy: float,
    ) -> Dict[str, np.ndarray]:
        """Compute cell-centred gradients for all primitive variables.

        Args:
            rho, vx, vy, P: Primitive variable arrays, shape (nx, ny).
            dx, dy: Grid spacings.

        Returns:
            Dict with keys: rho_gx, rho_gy, vx_gx, vx_gy,
                            vy_gx, vy_gy, P_gx, P_gy.
        """
        fields = {"rho": rho, "vx": vx, "vy": vy, "P": P}
        grads: Dict[str, np.ndarray] = {}

        for name, phi in fields.items():
            gx = _central_gradient_x(phi, dx)
            gy = _central_gradient_y(phi, dy)

            if self.use_slope_limiting:
                gx = _slope_limit_1d(gx, phi, dx, axis=0)
                gy = _slope_limit_1d(gy, phi, dy, axis=1)

            grads[f"{name}_gx"] = gx
            grads[f"{name}_gy"] = gy

        return grads

    def extrapolate(
        self,
        rho: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        P: np.ndarray,
        grads: Dict[str, np.ndarray],
        dt: float,
        dx: float,
        dy: float,
        gamma: float,
    ) -> Dict[str, np.ndarray]:
        """Time + space extrapolation to cell faces (Hancock predictor).

        Computes left (XL, YL) and right (XR, YR) face states for each
        primitive variable. The 'L' states are shifted by np.roll so they
        represent the right-side view from the neighbouring cell.

        Args:
            rho, vx, vy, P: Cell-centred primitives.
            grads: Output of :meth:`gradients`.
            dt: Current timestep.
            dx, dy: Grid spacings.
            gamma: Adiabatic index.

        Returns:
            Dict of face-state arrays: rho_XL, rho_XR, rho_YL, rho_YR,
            vx_XL, ..., vy_..., P_...
        """
        rho_gx = grads["rho_gx"]
        rho_gy = grads["rho_gy"]
        vx_gx  = grads["vx_gx"]
        vx_gy  = grads["vx_gy"]
        vy_gx  = grads["vy_gx"]
        vy_gy  = grads["vy_gy"]
        P_gx   = grads["P_gx"]
        P_gy   = grads["P_gy"]

        # Half-step time-predicted cell-centred values
        div_v = vx_gx + vy_gy

        rho_p = rho - 0.5 * dt * (
            vx * rho_gx + rho * vx_gx + vy * rho_gy + rho * vy_gy
        )
        vx_p = vx - 0.5 * dt * (
            vx * vx_gx + vy * vx_gy + (1.0 / rho) * P_gx
        )
        vy_p = vy - 0.5 * dt * (
            vx * vy_gx + vy * vy_gy + (1.0 / rho) * P_gy
        )
        P_p = P - 0.5 * dt * (
            gamma * P * div_v + vx * P_gx + vy * P_gy
        )

        # Spatial extrapolation to faces + periodic shift for 'left' states
        def _face_states(phi_p, gx, gy):
            """Return (XL, XR, YL, YR) for a predicted field."""
            xr = phi_p + gx * dx / 2.0
            xl = np.roll(phi_p - gx * dx / 2.0, _R, axis=0)
            yr = phi_p + gy * dy / 2.0
            yl = np.roll(phi_p - gy * dy / 2.0, _R, axis=1)
            return xl, xr, yl, yr

        rho_XL, rho_XR, rho_YL, rho_YR = _face_states(rho_p, rho_gx, rho_gy)
        vx_XL,  vx_XR,  vx_YL,  vx_YR  = _face_states(vx_p,  vx_gx,  vx_gy)
        vy_XL,  vy_XR,  vy_YL,  vy_YR  = _face_states(vy_p,  vy_gx,  vy_gy)
        P_XL,   P_XR,   P_YL,   P_YR   = _face_states(P_p,   P_gx,   P_gy)

        return {
            "rho_XL": rho_XL, "rho_XR": rho_XR,
            "rho_YL": rho_YL, "rho_YR": rho_YR,
            "vx_XL":  vx_XL,  "vx_XR":  vx_XR,
            "vx_YL":  vx_YL,  "vx_YR":  vx_YR,
            "vy_XL":  vy_XL,  "vy_XR":  vy_XR,
            "vy_YL":  vy_YL,  "vy_YR":  vy_YR,
            "P_XL":   P_XL,   "P_XR":   P_XR,
            "P_YL":   P_YL,   "P_YR":   P_YR,
        }
