"""Compare multiple simulation runs against a high-resolution reference.

Computes RMSE of enstrophy and kinetic energy vs a reference CSV, producing
convergence tables and plots for multiple runs (e.g. Euler at various
resolutions vs LES).

CLI usage::

    python postprocess/compare_runs.py \\
        --ref runs/0d/high_res_0d.csv \\
        --runs runs/0d/euler_low_0d.csv runs/0d/euler_base_0d.csv runs/0d/les_cs012_0d.csv \\
        --labels euler_64 euler_128 les_128
"""
from __future__ import annotations

import argparse
import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class RunComparator:
    """RMSE-based comparison of simulation runs against a reference.

    Args:
        ref_csv:   Path to the reference (high-res) 0D CSV.
        run_csvs:  List of paths to CSVs being compared.
        labels:    Human-readable labels for each run.
        metrics:   Which metric columns to compare.
        out_dir:   Where to write output plots.
    """

    def __init__(
        self,
        ref_csv: str,
        run_csvs: List[str],
        labels: List[str],
        metrics: Optional[List[str]] = None,
        out_dir: str = "runs",
    ) -> None:
        self.ref_csv   = ref_csv
        self.run_csvs  = run_csvs
        self.labels    = labels
        self.metrics   = metrics or ["enstrophy", "kinetic_energy"]
        self.out_dir   = out_dir

    def load_and_interpolate(self) -> tuple[pd.DataFrame, List[pd.DataFrame]]:
        """Load reference and run CSVs, interpolating runs to reference time grid."""
        ref = pd.read_csv(self.ref_csv).sort_values("t")
        runs = []
        for csv_path in self.run_csvs:
            df = pd.read_csv(csv_path).sort_values("t")
            # Interpolate each metric column to the reference time grid
            df_interp = pd.DataFrame({"t": ref["t"].values})
            for col in self.metrics:
                if col in df.columns:
                    df_interp[col] = np.interp(ref["t"].values, df["t"].values, df[col].values)
            runs.append(df_interp)
        return ref, runs

    def rmse_table(self) -> pd.DataFrame:
        """Compute RMSE of each run vs reference for each metric.

        Returns:
            DataFrame indexed by label with RMSE columns per metric.
        """
        ref, runs = self.load_and_interpolate()
        rows = []
        for label, df_r in zip(self.labels, runs):
            row = {"label": label}
            for col in self.metrics:
                if col in df_r.columns and col in ref.columns:
                    rmse = float(np.sqrt(np.mean((df_r[col].values - ref[col].values) ** 2)))
                    # Relative RMSE
                    ref_rms = float(np.sqrt(np.mean(ref[col].values ** 2)))
                    row[f"RMSE_{col}"] = rmse
                    row[f"relRMSE_{col}"] = rmse / (ref_rms + 1.0e-30)
            rows.append(row)
        return pd.DataFrame(rows).set_index("label")

    def plot_comparison(self, save: bool = True) -> plt.Figure:
        """Time-series comparison plot for each metric."""
        ref, runs = self.load_and_interpolate()
        n = len(self.metrics)
        fig, axes = plt.subplots(n, 1, figsize=(10, 4 * n), sharex=True)
        if n == 1:
            axes = [axes]

        colours = plt.cm.tab10(np.linspace(0, 0.9, len(runs)))

        for ax, col in zip(axes, self.metrics):
            if col in ref.columns:
                ax.plot(ref["t"], ref[col], "k--", lw=2, label="Reference (high-res)")
            for label, df_r, c in zip(self.labels, runs, colours):
                if col in df_r.columns:
                    ax.plot(df_r["t"], df_r[col], lw=1.5, label=label, color=c)
            ax.set_ylabel(col.replace("_", " ").title())
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Simulation time t")
        fig.suptitle("Run comparison vs high-res reference", fontsize=13)
        fig.tight_layout()

        if save:
            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(self.out_dir, "comparison.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"[RunComparator] Saved: {path}")

        return fig


def _parse_args():
    parser = argparse.ArgumentParser(description="Compare KHI simulation runs vs reference.")
    parser.add_argument("--ref", required=True, help="Reference (high-res) 0D CSV.")
    parser.add_argument("--runs", nargs="+", required=True, help="Comparison run CSVs.")
    parser.add_argument("--labels", nargs="+", required=True, help="Run labels.")
    parser.add_argument("--out-dir", default="runs", help="Output directory for plots.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cmp = RunComparator(
        ref_csv=args.ref,
        run_csvs=args.runs,
        labels=args.labels,
        out_dir=args.out_dir,
    )
    table = cmp.rmse_table()
    print("\n--- RMSE Table ---")
    print(table.to_string())
    cmp.plot_comparison(save=True)
