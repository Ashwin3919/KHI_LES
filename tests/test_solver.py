"""Unit tests for FiniteVolumeSolver: CFL, conservation, LES integration."""
from __future__ import annotations

import numpy as np
import pytest

from src.solver import FiniteVolumeSolver
from src.time_stepping import CFLTimeStepper


class TestCFLTimeStepper:
    """Verify CFL timestep bounds."""

    def test_dt_positive(self):
        stepper = CFLTimeStepper(courant_fac=0.4, dx=1/8, dy=1/8, gamma=5/3)
        rho = np.ones((8, 8)) * 1.5
        vx  = np.ones((8, 8)) * 0.5
        vy  = np.zeros((8, 8))
        P   = np.ones((8, 8)) * 2.5
        dt = stepper.compute_dt(rho, vx, vy, P)
        assert dt > 0.0

    def test_dt_physical_upper_bound(self):
        """dt must be ≤ courant * h / c_max."""
        courant = 0.4
        dx = dy = 1.0 / 8
        stepper = CFLTimeStepper(courant_fac=courant, dx=dx, dy=dy, gamma=5/3)
        rho = np.ones((8, 8))
        vx  = np.zeros((8, 8))
        vy  = np.zeros((8, 8))
        P   = np.ones((8, 8)) * 1.0
        dt = stepper.compute_dt(rho, vx, vy, P)
        c_s = np.sqrt(5/3 * 1.0 / 1.0)
        dt_max = courant * dx / c_s
        assert dt <= dt_max + 1.0e-10

    def test_dt_with_nu_sgs_smaller(self):
        """Viscous constraint should reduce dt."""
        stepper = CFLTimeStepper(courant_fac=0.4, dx=1/8, dy=1/8, gamma=5/3)
        rho = np.ones((8, 8)) * 0.5
        vx  = np.zeros((8, 8))
        vy  = np.zeros((8, 8))
        P   = np.ones((8, 8)) * 0.1
        dt_inv = stepper.compute_dt(rho, vx, vy, P, nu_sgs=None)
        nu_large = np.ones((8, 8)) * 1.0  # huge SGS visc
        dt_visc = stepper.compute_dt(rho, vx, vy, P, nu_sgs=nu_large)
        assert dt_visc < dt_inv


class TestSolverConservation:
    """Mass and energy conservation for the inviscid Euler solver."""

    def _run_n_steps(self, solver: FiniteVolumeSolver, n: int) -> FiniteVolumeSolver:
        for _ in range(n):
            solver.step()
        return solver

    def test_mass_conservation(self, initialised_solver):
        """Total mass must be conserved to machine precision (periodic BCs)."""
        solver = initialised_solver
        mass_init = float(solver.Mass.sum())
        self._run_n_steps(solver, 5)
        mass_final = float(solver.Mass.sum())
        assert abs(mass_final - mass_init) / (abs(mass_init) + 1e-14) < 1.0e-10

    def test_step_returns_metrics(self, initialised_solver):
        """step() must return all expected diagnostic keys."""
        solver = initialised_solver
        metrics = solver.step()
        expected = {"enstrophy", "kinetic_energy", "max_vorticity",
                    "density_variance", "velocity_range", "strain_rate_mean"}
        assert expected.issubset(set(metrics.keys()))

    def test_enstrophy_finite_positive(self, initialised_solver):
        metrics = initialised_solver.step()
        assert np.isfinite(metrics["enstrophy"])
        assert metrics["enstrophy"] >= 0.0

    def test_kinetic_energy_finite_positive(self, initialised_solver):
        metrics = initialised_solver.step()
        assert np.isfinite(metrics["kinetic_energy"])
        assert metrics["kinetic_energy"] >= 0.0

    def test_les_solver_runs(self, tiny_les_config):
        """LES solver must initialise and step without error."""
        solver = FiniteVolumeSolver(tiny_les_config)
        solver.initialize()
        metrics = solver.step()
        assert "enstrophy" in metrics

    def test_get_state_shapes(self, tiny_config):
        solver = FiniteVolumeSolver(tiny_config)
        solver.initialize()
        state = solver.get_state()
        for key in ["rho", "vx", "vy", "P", "omega"]:
            assert key in state
            assert state[key].shape == (8, 8)
