"""HDF5Writer: saves 2D simulation snapshots to a single HDF5 file.

Dataset layout::

    /t          (T,)           simulation times of saved snapshots
    /X          (nx, ny)       x-coordinates (written once)
    /Y          (nx, ny)       y-coordinates (written once)
    /rho        (T, nx, ny)    density
    /vx         (T, nx, ny)    x-velocity
    /vy         (T, nx, ny)    y-velocity
    /P          (T, nx, ny)    pressure
    /omega      (T, nx, ny)    vorticity

Usage (context-manager)::

    with HDF5Writer(path, nx, ny, dx, dy) as writer:
        writer.write_snapshot(t, state)   # state = solver.get_state()
"""
from __future__ import annotations

import os
from typing import Dict, List

import h5py
import numpy as np


class HDF5Writer:
    """Incremental HDF5 writer for 2D compressible flow snapshots.

    Opens the file on entry and closes on exit (context manager).
    Datasets grow along axis-0 (time) via h5py resizable datasets.

    Args:
        filepath: Absolute or relative path to the output .h5 file.
        nx, ny:   Grid dimensions.
        dx, dy:   Cell spacings (used to build coordinate arrays).
        fields:   List of field names to save (must be keys in state dict).
    """

    def __init__(
        self,
        filepath: str,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        fields: List[str] = None,
    ) -> None:
        self.filepath = filepath
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.fields = fields or ["rho", "vx", "vy", "P", "omega"]
        self._file: h5py.File | None = None
        self._n_snaps: int = 0

    def __enter__(self) -> "HDF5Writer":
        os.makedirs(os.path.dirname(os.path.abspath(self.filepath)), exist_ok=True)
        self._file = h5py.File(self.filepath, "w")
        self._init_datasets()
        return self

    def __exit__(self, *args) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def write_snapshot(self, t: float, state: Dict[str, np.ndarray]) -> None:
        """Append one snapshot to the HDF5 file.

        Args:
            t:     Simulation time of this snapshot.
            state: Dict from FiniteVolumeSolver.get_state(), containing
                   keys 'rho', 'vx', 'vy', 'P', 'omega'.
        """
        if self._file is None:
            raise RuntimeError("HDF5Writer must be used as a context manager.")

        i = self._n_snaps
        self._file["t"].resize(i + 1, axis=0)
        self._file["t"][i] = t

        for name in self.fields:
            ds = self._file[name]
            ds.resize(i + 1, axis=0)
            ds[i, :, :] = state[name]

        self._file.flush()
        self._n_snaps += 1

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_datasets(self) -> None:
        """Create grid coordinate datasets and resizable field datasets."""
        f = self._file

        # Grid coordinates (written once)
        x_vals = np.linspace(0.5 * self.dx, self.nx * self.dx - 0.5 * self.dx, self.nx)
        y_vals = np.linspace(0.5 * self.dy, self.ny * self.dy - 0.5 * self.dy, self.ny)
        Y, X = np.meshgrid(y_vals, x_vals)
        f.create_dataset("X", data=X)
        f.create_dataset("Y", data=Y)
        f.attrs["nx"] = self.nx
        f.attrs["ny"] = self.ny
        f.attrs["dx"] = self.dx
        f.attrs["dy"] = self.dy

        # Time vector (resizable)
        f.create_dataset("t", shape=(0,), maxshape=(None,), dtype="f8")

        # Field datasets (T, nx, ny), resizable along axis=0
        for name in self.fields:
            f.create_dataset(
                name,
                shape=(0, self.nx, self.ny),
                maxshape=(None, self.nx, self.ny),
                dtype="f4",
                compression="gzip",
                compression_opts=4,
            )
