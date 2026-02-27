"""Convergence study — verify 2nd-order spatial accuracy.

This test advects a smooth Gaussian density pulse for one full period on a 
sequence of doubling grid resolutions. We expect the L2 error to decrease
by approximately 4x (factor of doubling squared) each time.
"""
import numpy as np
import pytest
from src.solver import FiniteVolumeSolver

def run_advection_convergence(nx: int) -> float:
    """Run advection on nx*nx grid for one period and return L2 error."""
    u0, v0 = 1.0, 1.0
    L = 1.0
    # Period T = L/u0
    T_period = L / u0
    
    config = {
        "simulation": {
            "Nx": nx, "Ny": nx,
            "boxSizeX": L, "boxSizeY": L,
            "tEnd": T_period,
            "tOut": T_period * 2,  # no intermediate output
            "courant_fac": 0.2,    # small CFL to isolate spatial error
            "gamma": 1.4,
            "useSlopeLimiting": False, # Use linear reconstruction for order check
        },
        "initial_condition": {
            "type": "gaussian_advection",
            "u0": u0, "v0": v0,
            "sigma": 0.1,
        },
        "viscosity": {"model": "euler"},
        "io": {"output_dir": "runs_conv"},
    }
    
    solver = FiniteVolumeSolver(config)
    solver.initialize()
    
    # Get initial density
    rho_0 = solver.get_state()["rho"]
    
    # Run until T_period
    t = 0.0
    while t < T_period:
        metrics = solver.step()
        t = solver.t
        
    # After one period, numerical solution should match rho_0
    rho_f = solver.get_state()["rho"]
    
    # L2 Error = sqrt( sum( (rho_f - rho_0)^2 ) / (nx*ny) )
    l2_error = np.sqrt(np.mean((rho_f - rho_0)**2))
    return l2_error

@pytest.mark.slow
def test_spatial_convergence():
    """Verify ~2nd order convergence for smooth advection."""
    resolutions = [32, 64, 128]
    errors = []
    
    for nx in resolutions:
        err = run_advection_convergence(nx)
        errors.append(err)
        
    # Compute convergence rates: log2(err1/err2)
    rates = []
    for i in range(len(errors) - 1):
        rate = np.log2(errors[i] / errors[i+1])
        rates.append(rate)
        
    # 2nd order means rate ~ 2.0
    # Lax-Friedrichs with 2nd order reconstruction is 2nd order on smooth fields.
    # We allow some slack (e.g., > 1.8) due to time error and RK4.
    mean_rate = np.mean(rates)
    
    print(f"\nResolutions: {resolutions}")
    print(f"L2 Errors: {errors}")
    print(f"Convergence Rates: {rates}")
    
    assert mean_rate > 1.7, f"Convergence rate {mean_rate:.2f} is below 2nd-order threshold (1.7)"
