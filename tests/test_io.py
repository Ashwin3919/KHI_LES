"""Unit tests for HDF5Writer — roundtrip read/write verification."""
from __future__ import annotations

import os
import tempfile

import h5py
import numpy as np
import pytest

from sim_io.hdf5_writer import HDF5Writer


@pytest.fixture
def tmp_h5(tmp_path):
    return str(tmp_path / "test_sim.h5")


class TestHDF5Writer:

    def _make_state(self, nx, ny):
        rng = np.random.default_rng(0)
        return {
            "rho":   rng.uniform(0.8, 2.2, (nx, ny)),
            "vx":    rng.uniform(-1, 1, (nx, ny)),
            "vy":    rng.uniform(-0.5, 0.5, (nx, ny)),
            "P":     rng.uniform(1, 4, (nx, ny)),
            "omega": rng.uniform(-5, 5, (nx, ny)),
        }

    def test_single_snapshot_roundtrip(self, tmp_h5):
        """Written snapshot should be recoverable and match original."""
        nx, ny = 8, 8
        state = self._make_state(nx, ny)

        with HDF5Writer(tmp_h5, nx, ny, 1.0/nx, 1.0/ny) as writer:
            writer.write_snapshot(0.1, state)

        with h5py.File(tmp_h5, "r") as f:
            assert f["t"][0] == pytest.approx(0.1)
            np.testing.assert_allclose(f["rho"][0], state["rho"], atol=1e-4)

    def test_multiple_snapshots_shape(self, tmp_h5):
        """Dataset shapes should grow with each snapshot."""
        nx, ny = 8, 8
        n_snaps = 5

        with HDF5Writer(tmp_h5, nx, ny, 1.0/nx, 1.0/ny) as writer:
            for i in range(n_snaps):
                writer.write_snapshot(float(i) * 0.01, self._make_state(nx, ny))

        with h5py.File(tmp_h5, "r") as f:
            assert f["t"].shape == (n_snaps,)
            assert f["rho"].shape == (n_snaps, nx, ny)

    def test_grid_metadata_stored(self, tmp_h5):
        """Grid metadata (nx, ny, dx, dy) must be stored in attributes."""
        nx, ny = 8, 8
        dx = 1.0 / nx
        dy = 1.0 / ny
        with HDF5Writer(tmp_h5, nx, ny, dx, dy) as writer:
            writer.write_snapshot(0.0, self._make_state(nx, ny))

        with h5py.File(tmp_h5, "r") as f:
            assert f.attrs["nx"] == nx
            assert f.attrs["ny"] == ny
            assert f.attrs["dx"] == pytest.approx(dx)
            assert "X" in f and "Y" in f

    def test_context_manager_closes_file(self, tmp_h5):
        """File must be closed properly after context manager exit."""
        nx, ny = 4, 4
        writer = HDF5Writer(tmp_h5, nx, ny, 0.25, 0.25)
        with writer:
            writer.write_snapshot(0.0, self._make_state(nx, ny))
        # File should be closed; try re-opening
        with h5py.File(tmp_h5, "r") as f:
            assert "rho" in f

    def test_outside_context_raises(self, tmp_h5):
        """Writing outside of context should raise RuntimeError."""
        writer = HDF5Writer(tmp_h5, 4, 4, 0.25, 0.25)
        with pytest.raises(RuntimeError):
            writer.write_snapshot(0.0, self._make_state(4, 4))
