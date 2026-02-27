"""Unit tests for MetricsExtractor — verify diagnostic formulas."""
from __future__ import annotations

import numpy as np
import pytest

from sim_io.metrics_extractor import MetricsExtractor

mx = MetricsExtractor()


class TestEnstrophy:
    def test_zero_velocity(self):
        """Zero velocity → zero vorticity → zero enstrophy."""
        n = 16
        vx = np.zeros((n, n))
        vy = np.zeros((n, n))
        omega = mx.vorticity(vx, vy, dx=1.0/n, dy=1.0/n)
        assert np.allclose(omega, 0.0)
        assert mx.enstrophy(omega, vol=1.0/n**2) == pytest.approx(0.0)

    def test_non_negative(self):
        rng = np.random.default_rng(42)
        n = 16
        vx = rng.uniform(-1, 1, (n, n))
        vy = rng.uniform(-1, 1, (n, n))
        omega = mx.vorticity(vx, vy, dx=1.0/n, dy=1.0/n)
        assert mx.enstrophy(omega, vol=1.0/n**2) >= 0.0


class TestKineticEnergy:
    def test_zero_velocity(self):
        n = 16
        rho = np.ones((n, n))
        vx  = np.zeros((n, n))
        vy  = np.zeros((n, n))
        assert mx.kinetic_energy(rho, vx, vy, vol=1.0/n**2) == pytest.approx(0.0)

    def test_uniform_flow(self):
        """KE = 0.5 * rho * V^2 * domain_area for uniform flow."""
        n = 8
        rho = np.ones((n, n)) * 2.0
        V = 0.5
        vx = np.ones((n, n)) * V
        vy = np.zeros((n, n))
        vol = 1.0 / n**2
        expected = 0.5 * 2.0 * V**2  # domain area = 1
        assert mx.kinetic_energy(rho, vx, vy, vol) == pytest.approx(expected, rel=1e-6)


class TestDensityVariance:
    def test_uniform_density_zero_variance(self):
        rho = np.ones((16, 16)) * 1.5
        assert mx.density_variance(rho) == pytest.approx(0.0, abs=1e-14)

    def test_non_uniform_positive_variance(self):
        rho = np.ones((8, 8))
        rho[:4, :] = 2.0
        assert mx.density_variance(rho) > 0.0


class TestVelocityRange:
    def test_uniform_zero_range(self):
        vx = np.ones((8, 8)) * 0.3
        assert mx.velocity_range(vx) == pytest.approx(0.0, abs=1e-14)

    def test_correct_range(self):
        vx = np.linspace(-0.5, 0.5, 64).reshape(8, 8)
        expected = vx.max() - vx.min()
        assert mx.velocity_range(vx) == pytest.approx(expected, rel=1e-6)


class TestComputeAll:
    def test_returns_all_keys(self):
        n = 16
        rho = np.ones((n, n))
        vx  = np.zeros((n, n))
        vy  = np.zeros((n, n))
        P   = np.ones((n, n)) * 2.5
        result = mx.compute_all(rho, vx, vy, P, dx=1.0/n, dy=1.0/n, vol=1.0/n**2)
        expected_keys = {
            "enstrophy", "kinetic_energy", "max_vorticity",
            "density_variance", "velocity_range", "strain_rate_mean", "spectral_peak_k"
        }
        assert expected_keys.issubset(set(result.keys()))
