"""Extract 0D time-series metrics from HDF5 simulation outputs.

Reads 2D snapshots from a .h5 file and computes domain-global scalar metrics
for each time step. Results are saved as a CSV to runs/0d/<name>_0d.csv.

CLI usage::

    python postprocess/time_series.py --h5 runs/euler_base.h5

Programmatic usage::

    from postprocess.time_series import TimeSeriesExtractor
    df = TimeSeriesExtractor("runs/euler_base.h5").extract()
"""
from __future__ import annotations

import argparse
import os

import h5py
import numpy as np
import pandas as pd

from sim_io.metrics_extractor import MetricsExtractor


class TimeSeriesExtractor:
    """Load an HDF5 file and compute 0D metrics for every stored snapshot.

    Args:
        h5_path: Path to the HDF5 file produced by HDF5Writer.
        out_dir: Directory to write the CSV.  Defaults to ``runs/0d``.
    """

    def __init__(self, h5_path: str, out_dir: str = "runs/0d") -> None:
        self.h5_path = h5_path
        self.out_dir = out_dir
        self._mx = MetricsExtractor()

    def extract(self, save_csv: bool = True) -> pd.DataFrame:
        """Compute metrics for every snapshot and return a DataFrame.

        Args:
            save_csv: If True, write CSV to *out_dir*.

        Returns:
            pandas DataFrame with columns:
            t, enstrophy, kinetic_energy, max_vorticity,
            density_variance, velocity_range, strain_rate_mean, spectral_peak_k.
        """
        with h5py.File(self.h5_path, "r") as f:
            t_arr  = f["t"][:]
            dx     = float(f.attrs["dx"])
            dy     = float(f.attrs["dy"])
            vol    = dx * dy
            rho_ds = f["rho"]
            vx_ds  = f["vx"]
            vy_ds  = f["vy"]
            P_ds   = f["P"]

            rows = []
            for i, t in enumerate(t_arr):
                rho = rho_ds[i].astype(float)
                vx  = vx_ds[i].astype(float)
                vy  = vy_ds[i].astype(float)
                P   = P_ds[i].astype(float)

                m = self._mx.compute_all(rho, vx, vy, P, dx, dy, vol)
                m["t"] = float(t)
                rows.append(m)

        df = pd.DataFrame(rows)
        # Reorder columns
        col_order = [
            "t", "enstrophy", "kinetic_energy", "max_vorticity",
            "density_variance", "velocity_range", "strain_rate_mean", "spectral_peak_k",
        ]
        df = df[[c for c in col_order if c in df.columns]]

        if save_csv:
            os.makedirs(self.out_dir, exist_ok=True)
            name = os.path.splitext(os.path.basename(self.h5_path))[0]
            csv_path = os.path.join(self.out_dir, f"{name}_0d.csv")
            df.to_csv(csv_path, index=False)
            print(f"[TimeSeriesExtractor] Saved: {csv_path}")

        return df


def _parse_args():
    parser = argparse.ArgumentParser(description="Extract 0D metrics from HDF5 simulation.")
    parser.add_argument("--h5", required=True, help="Path to input .h5 file.")
    parser.add_argument("--out-dir", default="runs/0d", help="CSV output directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    extractor = TimeSeriesExtractor(args.h5, out_dir=args.out_dir)
    df = extractor.extract(save_csv=True)
    print(df.tail())
