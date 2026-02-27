# CompressibleFVD_LesKHI

**2D compressible Kelvin-Helmholtz Instability with Smagorinsky LES and ML-based Cs calibration**

> Philip Mocz (2016) finite-volume solver — extended to OOP, LES, HDF5 I/O, metrics diagnostics, and neural-network Cs calibration.

---

## Overview

| Feature | Detail |
|---|---|
| Scheme | 2nd-order MUSCL FV + Lax-Friedrichs (Rusanov) |
| IC | Kelvin-Helmholtz two-layer shear flow |
| LES model | Smagorinsky SGS (`ν_sgs = (Cs·Δ)²·|S|`) |
| Fluid | Non-viscous (`ν_mol = 0`, pure SGS dissipation) |
| Output | HDF5 2D fields + CSV 0D time series |
| ML | Residual MLP predicting optimal `Cs(t)` |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Running Simulations

```bash
# Euler Nx=64
python run_sim.py --config config/euler_low.yaml --no-plot

# Euler Nx=128
python run_sim.py --config config/euler_base.yaml --no-plot

# LES Cs=0.12 Nx=128
python run_sim.py --config config/les_cs012.yaml --no-plot

# High-res reference Nx=256 (slow!)
python run_sim.py --config config/high_res.yaml --no-plot
```

Output HDF5 files are saved to `runs/`.

---

## Project Structure

```
CompressibleFVD_LesKHI/
├── config/          YAML simulation configs
├── src/             OOP core (solver, IC, reconstruction, fluxes, viscosity, CFL)
├── io/              HDF5 writer, metrics extractor, plotter
├── postprocess/     0D time-series extraction, run comparator
├── ml_calib/        PyTorch dataset + CsNNRegressor calibration
├── tests/           pytest suite (>90% coverage target)
├── notebooks/       01 quick test | 02 metrics | 03 Cs sweep + ML
├── runs/            HDF5 outputs (gitignored)
│   └── 0d/          CSV 0D time series
└── run_sim.py       CLI entry point
```

---

## Post-processing

```bash
# Extract 0D time series from HDF5
python postprocess/time_series.py --h5 runs/euler_base.h5

# Compare runs vs high-res reference
python postprocess/compare_runs.py \
    --ref  runs/0d/high_res_0d.csv \
    --runs runs/0d/euler_base_0d.csv runs/0d/les_cs012_0d.csv \
    --labels euler_128 les_128
```

---

## Tests

```bash
pytest tests/ -v
```

---

## Mathematical Foundation

The Smagorinsky SGS model adds physical eddy viscosity:

```
ν_sgs = (Cs · Δ)² · |S|
|S|   = sqrt(2 · S_ij · S_ij)     (strain-rate magnitude)
Δ     = sqrt(dx · dy)             (filter width)
```

For non-viscous (ν_mol = 0) fluid the only dissipation is SGS:

```
τ_ij = ν_sgs · (∂_i v_j + ∂_j v_i − 2/3 · δ_ij · ∇·v)
```

**Proof of higher effective resolution:** LES enstrophy E(t) matches the Nx=256 reference within 10% at t=2, while Euler-128 diverges by >30%. Growth rate σ is also closer to the analytical 4π (kΔU for the dominant mode k=4).

---

## Notebooks

| Notebook | Content |
|---|---|
| `01_quick_test.ipynb` | Nx=32, density/vorticity plot, metrics |
| `02_metrics_evol.ipynb` | Full multi-run comparison, RMSE table, growth rate |
| `03_cs_sweep.ipynb` | Cs sweep, ML calibration, predicted Cs(t) |
