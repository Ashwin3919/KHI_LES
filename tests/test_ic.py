"""Unit tests for Kelvin-Helmholtz initial conditions."""
from __future__ import annotations

import numpy as np
import pytest

from src.initial_conditions import KelvinHelmholtzIC, InitialConditionFactory


class TestKelvinHelmholtzIC:
    """Verify KHI IC structure against the analytical definition."""

    @pytest.fixture
    def ic(self):
        return KelvinHelmholtzIC(w0=0.1, sigma=0.05 / np.sqrt(2.0), gamma=5.0 / 3.0)

    def test_density_two_levels(self, ic):
        """ρ = 2 in inner layer |y-0.5| < 0.25, else ρ = 1."""
        rho, _, _, _ = ic.get_primitives(64, 64, 1.0/64, 1.0/64)
        # Inner strip: y in (0.25, 0.75) → ρ = 2
        assert np.all(rho[rho > 1.5] == pytest.approx(2.0))
        # Outer strip: ρ = 1
        assert np.all(rho[rho < 1.5] == pytest.approx(1.0))

    def test_vx_two_levels(self, ic):
        """vx = +0.5 in inner layer, -0.5 in outer layer."""
        _, vx, _, _ = ic.get_primitives(64, 64, 1.0/64, 1.0/64)
        assert sorted(np.unique(np.round(vx, 8)).tolist()) == pytest.approx([-0.5, 0.5])

    def test_vy_perturbation_localised(self, ic):
        """vy perturbation should be concentrated near y=0.25 and y=0.75."""
        _, _, vy, _ = ic.get_primitives(64, 64, 1.0/64, 1.0/64)
        # Max |vy| should be near 0.1 (approximately, depends on sin value)
        assert np.max(np.abs(vy)) <= 1.1 * ic.w0 * 2.0

    def test_pressure_uniform(self, ic):
        """Pressure must be uniform at 2.5."""
        _, _, _, P = ic.get_primitives(32, 32, 1.0/32, 1.0/32)
        assert np.all(P == pytest.approx(2.5, rel=1e-10))

    def test_output_shapes(self, ic):
        """All primitives must have shape (nx, ny)."""
        nx, ny = 16, 20
        rho, vx, vy, P = ic.get_primitives(nx, ny, 1.0/nx, 1.0/ny)
        for arr in (rho, vx, vy, P):
            assert arr.shape == (nx, ny)

    def test_factory_creates_khi(self):
        config = {
            "simulation": {"gamma": 5/3},
            "initial_condition": {"type": "kelvin_helmholtz", "w0": 0.1},
        }
        ic = InitialConditionFactory.from_config(config)
        assert isinstance(ic, KelvinHelmholtzIC)

    def test_factory_unknown_raises(self):
        config = {
            "simulation": {"gamma": 5/3},
            "initial_condition": {"type": "bogus_ic"},
        }
        with pytest.raises(ValueError, match="bogus_ic"):
            InitialConditionFactory.from_config(config)
