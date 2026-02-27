"""CalibrationDataset — loads Cs sweep CSVs for ML training.

Expected CSV format (from postprocess/time_series.py output + Cs annotation)::

    t, Cs, Nx, enstrophy, kinetic_energy, err_enstrophy, err_KE

where err_* = |(run metric) - (reference metric)| / |reference metric|.

The dataset class computes features and targets and returns PyTorch tensors.

Features: [t, Cs, Nx_norm]
Target:   Cs_opt_for_min_err (derived from sweep data)
"""
from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CalibrationDataset(Dataset):
    """PyTorch Dataset for Cs calibration regression.

    Loads one or more CSV files (from a Cs sweep), normalises features,
    and returns (feature, target) pairs.

    The target is the Cs value with minimum relative RMSE to the high-res
    reference at each time step t; if the CSV already has Cs and error
    columns it is used directly.

    Args:
        csv_paths: List of 0D metric CSVs, each with a 'Cs' column.
        feature_keys: Input feature names (subset of CSV columns + 't').
        target_key: Target column name.
    """

    def __init__(
        self,
        csv_paths: List[str],
        feature_keys: List[str] = None,
        target_key: str = "Cs",
    ) -> None:
        self.feature_keys = feature_keys or ["t", "Cs", "Nx"]
        self.target_key   = target_key

        frames = []
        for path in csv_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"CSV not found: {path}")
            df = pd.read_csv(path)
            frames.append(df)

        self.df = pd.concat(frames, ignore_index=True).dropna()
        self._validate_columns()
        self._normalise()

    def _validate_columns(self) -> None:
        missing = [k for k in self.feature_keys + [self.target_key] if k not in self.df.columns]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")

    def _normalise(self) -> None:
        """Normalise features to zero mean, unit variance."""
        X = self.df[self.feature_keys].values.astype(np.float32)
        y = self.df[self.target_key].values.astype(np.float32)

        self._X_mean = X.mean(axis=0)
        self._X_std  = X.std(axis=0) + 1.0e-8
        self._y_mean = float(y.mean())
        self._y_std  = float(y.std()) + 1.0e-8

        self.X_norm = (X - self._X_mean) / self._X_std
        self.y_norm = (y - self._y_mean) / self._y_std

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.X_norm[idx], dtype=torch.float32)
        y = torch.tensor(self.y_norm[idx], dtype=torch.float32)
        return x, y

    def denormalise_target(self, y_norm: torch.Tensor) -> torch.Tensor:
        """Convert normalised target back to Cs scale."""
        return y_norm * self._y_std + self._y_mean

    @property
    def n_features(self) -> int:
        return len(self.feature_keys)


def build_sweep_csv(
    run_csvs: List[str],
    cs_values: List[float],
    ref_csv: str,
    out_path: str,
) -> pd.DataFrame:
    """Build a calibration dataset CSV from a Cs sweep.

    For each (Cs, run_csv) pair, interpolates metrics to the reference time
    grid and computes relative errors.  Saves the result to *out_path*.

    Args:
        run_csvs:  Paths to per-Cs 0D metric CSVs.
        cs_values: Cs values corresponding to each CSV.
        ref_csv:   High-resolution reference CSV.
        out_path:  Output CSV path.

    Returns:
        Merged DataFrame.
    """
    ref = pd.read_csv(ref_csv).sort_values("t")
    rows = []

    for cs, csv_path in zip(cs_values, run_csvs):
        df = pd.read_csv(csv_path).sort_values("t")
        t_common = ref["t"].values
        for col in ["enstrophy", "kinetic_energy"]:
            if col not in df.columns or col not in ref.columns:
                continue
            run_interp = np.interp(t_common, df["t"].values, df[col].values)
            ref_vals   = ref[col].values
            err_rel    = np.abs(run_interp - ref_vals) / (np.abs(ref_vals) + 1.0e-30)
            for t_val, err in zip(t_common, err_rel):
                rows.append({"t": t_val, "Cs": cs, "metric": col, "rel_error": err})

    result = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    result.to_csv(out_path, index=False)
    print(f"[build_sweep_csv] Saved: {out_path}")
    return result
