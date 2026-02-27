"""Initial conditions for KHI simulations.

Each IC class implements the interface:
    get_primitives(nx, ny, dx, dy) -> (rho, vx, vy, P)

Factory pattern allows config-driven instantiation.
All returned arrays are JAX arrays.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Dict, Tuple, Type

import jax.numpy as jnp


class InitialCondition(abc.ABC):
    """Abstract base for initial conditions."""

    @abc.abstractmethod
    def get_primitives(
        self, nx: int, ny: int, dx: float, dy: float
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Return primitive variables (rho, vx, vy, P) on cell-centred grid.

        Args:
            nx: Number of cells in x.
            ny: Number of cells in y.
            dx: Cell width in x.
            dy: Cell width in y.

        Returns:
            Tuple of shape-(nx, ny) JAX arrays: (rho, vx, vy, P).
        """


@dataclass
class KelvinHelmholtzIC(InitialCondition):
    """KHI initial conditions from Mocz (2016).

    Two layers of fluid with opposite velocity and a sinusoidal transverse
    perturbation localised at both shear interfaces.

    Attributes:
        w0:    Amplitude of transverse velocity perturbation.
        sigma: Width of Gaussian localising the perturbation.
        gamma: Adiabatic index (used to set pressure).
    """

    w0: float = 0.1
    sigma: float = 0.05 / 2.0 ** 0.5   # 0.05/sqrt(2) — plain float, not jnp scalar
    gamma: float = 5.0 / 3.0

    def get_primitives(
        self, nx: int, ny: int, dx: float, dy: float
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Build KHI primitive fields.

        Domain: [0, 1] x [0, 1], periodic BCs (handled by jnp.roll in solver).
        """
        box_x = nx * dx
        box_y = ny * dy

        # Cell-centred coordinates
        x_vals = jnp.linspace(0.5 * dx, box_x - 0.5 * dx, nx)
        y_vals = jnp.linspace(0.5 * dy, box_y - 0.5 * dy, ny)
        Y, X = jnp.meshgrid(y_vals, x_vals)  # shape (nx, ny)

        # Density: 2 in |y-0.5| < 0.25, else 1
        inner = jnp.abs(Y - 0.5) < 0.25
        rho = 1.0 + inner.astype(jnp.float64)

        # x-velocity: -0.5 in outer, +0.5 in inner layer
        vx = -0.5 + inner.astype(jnp.float64)

        # y-velocity: sinusoidal perturbation near both interfaces
        gauss1 = jnp.exp(-((Y - 0.25) ** 2) / (2.0 * self.sigma ** 2))
        gauss2 = jnp.exp(-((Y - 0.75) ** 2) / (2.0 * self.sigma ** 2))
        vy = self.w0 * jnp.sin(4.0 * jnp.pi * X) * (gauss1 + gauss2)

        # Pressure: uniform
        P = jnp.full_like(X, 2.5)

        return rho, vx, vy, P


@dataclass
class GaussianAdvectionIC(InitialCondition):
    """Smooth Gaussian pulse in density for convergence studies.

    Density: rho(x,y) = 1 + exp(-((x-0.5)^2 + (y-0.5)^2) / (2*sigma^2))
    Velocity: uniform (u0, v0)
    Pressure: uniform
    """
    sigma: float = 0.1
    u0: float = 1.0
    v0: float = 0.0
    P0: float = 10.0
    gamma: float = 5.0 / 3.0

    def get_primitives(
        self, nx: int, ny: int, dx: float, dy: float
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        box_x = nx * dx
        box_y = ny * dy
        x_vals = jnp.linspace(0.5 * dx, box_x - 0.5 * dx, nx)
        y_vals = jnp.linspace(0.5 * dy, box_y - 0.5 * dy, ny)
        Y, X = jnp.meshgrid(y_vals, x_vals)

        rho = 1.0 + jnp.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / (2.0 * self.sigma**2))
        vx = jnp.full_like(X, self.u0)
        vy = jnp.full_like(X, self.v0)
        P = jnp.full_like(X, self.P0)
        return rho, vx, vy, P


class InitialConditionFactory:
    """Construct InitialCondition instances from a config dict."""

    _registry: Dict[str, Type[InitialCondition]] = {
        "kelvin_helmholtz": KelvinHelmholtzIC,
        "gaussian_advection": GaussianAdvectionIC,
    }

    @classmethod
    def register(cls, name: str, ic_class: Type[InitialCondition]) -> None:
        """Register a new IC type."""
        cls._registry[name] = ic_class

    @classmethod
    def from_config(cls, config: dict) -> InitialCondition:
        """Build an IC from ``config['initial_condition']`` sub-dict.

        Args:
            config: Full simulation config dict.

        Returns:
            Configured InitialCondition instance.

        Raises:
            ValueError: If IC type is unknown.
        """
        ic_cfg = config.get("initial_condition", {})
        ic_type = ic_cfg.get("type", "kelvin_helmholtz")

        if ic_type not in cls._registry:
            raise ValueError(
                f"Unknown initial_condition type '{ic_type}'. "
                f"Available: {list(cls._registry)}"
            )

        cls_ref = cls._registry[ic_type]
        gamma = config.get("simulation", {}).get("gamma", 5.0 / 3.0)

        kwargs = {
            k: v
            for k, v in ic_cfg.items()
            if k != "type" and k in cls_ref.__dataclass_fields__
        }
        kwargs.setdefault("gamma", gamma)
        return cls_ref(**kwargs)
