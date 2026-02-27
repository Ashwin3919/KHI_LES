"""Shared pytest fixtures for the KHI solver test suite."""
from __future__ import annotations

import pytest
import yaml

from src.solver import FiniteVolumeSolver


@pytest.fixture(scope="module")
def tiny_config() -> dict:
    """Minimal config for a fast 8×8 Euler test simulation."""
    return {
        "simulation": {
            "name": "test_tiny",
            "Nx": 8, "Ny": 8,
            "boxSizeX": 1.0, "boxSizeY": 1.0,
            "tEnd": 0.05, "tOut": 0.01,
            "courant_fac": 0.4,
            "gamma": 1.6667,
            "useSlopeLimiting": False,
        },
        "viscosity": {"model": "euler", "Cs": 0.0},
        "initial_condition": {"type": "kelvin_helmholtz", "w0": 0.1, "sigma": 0.03535},
        "io": {"output_dir": "runs", "save_fields": ["rho", "vx", "vy", "P", "omega"]},
    }


@pytest.fixture(scope="module")
def tiny_les_config() -> dict:
    """Minimal config for a fast 8×8 LES test simulation."""
    return {
        "simulation": {
            "name": "test_tiny_les",
            "Nx": 8, "Ny": 8,
            "boxSizeX": 1.0, "boxSizeY": 1.0,
            "tEnd": 0.05, "tOut": 0.01,
            "courant_fac": 0.4,
            "gamma": 1.6667,
            "useSlopeLimiting": False,
        },
        "viscosity": {"model": "smagorinsky", "Cs": 0.12, "Pr_sgs": 0.9},
        "initial_condition": {"type": "kelvin_helmholtz", "w0": 0.1, "sigma": 0.03535},
        "io": {"output_dir": "runs", "save_fields": ["rho", "vx", "vy", "P", "omega"]},
    }


@pytest.fixture(scope="module")
def initialised_solver(tiny_config):
    """An initialised Euler solver ready for stepping."""
    solver = FiniteVolumeSolver(tiny_config)
    solver.initialize()
    return solver
