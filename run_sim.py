"""CLI entry point for 2D compressible KHI finite-volume simulations.

Usage::

    python run_sim.py --config config/euler_base.yaml
    python run_sim.py --config config/les_cs012.yaml --no-plot
    python run_sim.py --config config/euler_low.yaml --t-end 0.5

The script:
1. Loads a YAML config file.
2. Initialises the FiniteVolumeSolver.
3. Runs the time integration, printing progress.
4. Writes all output snapshots to a single HDF5 file in ``runs/``.
5. Optionally shows/saves density animation frames.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import yaml

# Allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.solver import FiniteVolumeSolver
from sim_io.hdf5_writer import HDF5Writer
from sim_io.plotter import Plotter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a 2D compressible KHI simulation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", required=True,
        help="Path to YAML configuration file, e.g. config/euler_base.yaml"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Disable interactive plot during simulation (headless mode)."
    )
    parser.add_argument(
        "--t-end", type=float, default=None,
        help="Override tEnd from config."
    )
    parser.add_argument(
        "--save-figs", action="store_true",
        help="Save density PNG frames to runs/<name>/figs/."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ---- Load config ----
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    sim_cfg = config.get("simulation", config)
    if args.t_end is not None:
        sim_cfg["tEnd"] = args.t_end

    run_name   = sim_cfg.get("name", "sim")
    output_dir = config.get("io", {}).get("output_dir", "runs")
    h5_path    = os.path.join(output_dir, f"{run_name}.h5")
    fig_dir    = os.path.join(output_dir, run_name, "figs")

    os.makedirs(output_dir, exist_ok=True)

    headless = args.no_plot
    plotter  = Plotter(headless=headless)

    # ---- Build solver ----
    solver = FiniteVolumeSolver(config)
    solver.initialize()

    vis_model  = config.get("viscosity", {}).get("model", "euler")
    cs_val     = config.get("viscosity", {}).get("Cs", 0.0)
    print(
        f"\n{'='*60}\n"
        f"  Sim: {run_name}\n"
        f"  Grid: {solver.nx}×{solver.ny}  |  tEnd={solver.t_end}\n"
        f"  Viscosity: {vis_model}  |  Cs={cs_val}\n"
        f"  Output: {h5_path}\n"
        f"{'='*60}\n"
    )

    save_fields = config.get("io", {}).get("save_fields", ["rho", "vx", "vy", "P", "omega"])
    metrics_log = []
    t_log       = []
    wall_start  = time.perf_counter()

    # ---- Simulation loop ----
    with HDF5Writer(h5_path, solver.nx, solver.ny, solver.dx, solver.dy,
                    fields=save_fields) as writer:

        # Save IC snapshot at t=0
        state0 = solver.get_state()
        writer.write_snapshot(0.0, state0)

        step_count = 0
        while solver.t < solver.t_end:
            metrics = solver.step()
            step_count += 1

            if solver.should_output():
                state = solver.get_state()
                writer.write_snapshot(solver.t, state)
                t_log.append(solver.t)
                metrics_log.append(metrics)

                ens = metrics.get("enstrophy", float("nan"))
                ke  = metrics.get("kinetic_energy", float("nan"))
                wall_elapsed = time.perf_counter() - wall_start
                print(
                    f"  t={solver.t:.4f}  |  E={ens:.4e}  |  KE={ke:.4e}"
                    f"  |  step={step_count:5d}  |  wall={wall_elapsed:.1f}s"
                )

                if not headless:
                    plotter.plot_density(state["rho"], solver.t)

                if args.save_figs:
                    os.makedirs(fig_dir, exist_ok=True)
                    idx = len(t_log)
                    fig = plotter.plot_density(state["rho"], solver.t)
                    plotter.save(fig, os.path.join(fig_dir, f"rho_{idx:04d}.png"))

    # ---- Summary ----
    wall_total = time.perf_counter() - wall_start
    print(
        f"\n{'='*60}\n"
        f"  Done! {step_count} steps | {len(t_log)} snapshots saved\n"
        f"  HDF5: {h5_path}\n"
        f"  Wall time: {wall_total:.1f} s\n"
        f"{'='*60}\n"
    )


if __name__ == "__main__":
    main()
