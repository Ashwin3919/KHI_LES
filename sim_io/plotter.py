"""Quick 2D visualisation utilities for KHI simulations.

Provides density and vorticity imshow plots suitable for both interactive
notebook use and headless output (no plt.show() call in headless mode).
"""
from __future__ import annotations

from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Non-interactive backends that have no display loop — plt.pause() is a no-op
# there and will print backend-specific warnings on some versions.
_HEADLESS_BACKENDS = frozenset({"agg", "pdf", "svg", "ps", "cairo"})


class Plotter:
    """Quick visualisation of 2D primitive fields.

    Args:
        headless: If True, suppress plt.show() and plt.pause() calls.
                  Use for batch/CI runs without a display.
    """

    def __init__(self, headless: bool = False) -> None:
        self.headless = headless

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def plot_density(
        self,
        rho: np.ndarray,
        t: float,
        vmin: float = 0.8,
        vmax: float = 2.2,
        title: Optional[str] = None,
    ) -> plt.Figure:
        """Density colour map (imshow, y-axis inverted).

        Args:
            rho:   Density array, shape (nx, ny).
            t:     Current simulation time (shown in title).
            vmin:  Colour scale lower bound.
            vmax:  Colour scale upper bound.
            title: Custom title (defaults to 'Density  t=…').

        Returns:
            matplotlib Figure.
        """
        fig, ax = plt.subplots(figsize=(5, 5))
        im = ax.imshow(rho.T, origin="upper", vmin=vmin, vmax=vmax, cmap="inferno")
        ax.set_title(title or f"Density  t={t:.3f}")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if not self.headless and matplotlib.get_backend().lower() not in _HEADLESS_BACKENDS:
            plt.pause(0.001)
        return fig

    def plot_vorticity(
        self,
        omega: np.ndarray,
        t: float,
        sym_clim: Optional[float] = None,
        title: Optional[str] = None,
    ) -> plt.Figure:
        """Vorticity colour map (diverging blue-red palette).

        Args:
            omega:    Vorticity ω = ∂_xv_y − ∂_yv_x, shape (nx, ny).
            t:        Current simulation time.
            sym_clim: Symmetric colour limit ±sym_clim.  If None, uses ±max|ω|.
            title:    Custom title.

        Returns:
            matplotlib Figure.
        """
        clim = sym_clim or float(np.max(np.abs(omega)))
        fig, ax = plt.subplots(figsize=(5, 5))
        im = ax.imshow(omega.T, origin="upper", vmin=-clim, vmax=clim, cmap="RdBu_r")
        ax.set_title(title or f"Vorticity  t={t:.3f}")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if not self.headless and matplotlib.get_backend().lower() not in _HEADLESS_BACKENDS:
            plt.pause(0.001)
        return fig

    def plot_metrics(
        self,
        t_list: list,
        metrics_history: list,
        keys: Optional[list] = None,
    ) -> plt.Figure:
        """Time-series plot of selected scalar metrics.

        Args:
            t_list:          List of simulation times.
            metrics_history: List of metric dicts (one per output step).
            keys:            Metric keys to plot. Default: enstrophy, KE.

        Returns:
            matplotlib Figure.
        """
        keys = keys or ["enstrophy", "kinetic_energy"]
        fig, axes = plt.subplots(len(keys), 1, figsize=(8, 3 * len(keys)), sharex=True)
        if len(keys) == 1:
            axes = [axes]

        for ax, key in zip(axes, keys):
            vals = [m.get(key, float("nan")) for m in metrics_history]
            ax.plot(t_list, vals, lw=1.5)
            ax.set_ylabel(key.replace("_", " ").title())
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Simulation time t")
        fig.tight_layout()
        return fig

    @staticmethod
    def save(fig: plt.Figure, path: str) -> None:
        """Save a figure to disk (PNG, PDF, etc.)."""
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
