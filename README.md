# KHI-LES — 2D Compressible Kelvin-Helmholtz Instability with Smagorinsky LES

## Author: Ashwin Shirke

![Kelvin-Helmholtz Instability Simulation](template.png)

A finite-volume solver for 2D compressible Kelvin-Helmholtz Instability (KHI) that demonstrates a complete turbulence-modelling pipeline. It features high-fidelity DNS-like reference runs, Large Eddy Simulation (LES) with the Smagorinsky subgrid-scale (SGS) model, quantitative calibration of the Smagorinsky constant `Cs`, and ML-assisted parameter identification.

---

## Quickstart

### Dependencies and Setup

A Python virtual environment is highly recommended. The project dependencies include `numpy`, `jax`, `torch`, and `ruff`.

```bash
# Create a virtual environment and install all dependencies via the Makefile
make install
```

Alternatively, set up the environment manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify your JAX installation (crucial for performance on the `main` branch):

```bash
make jax-info
```

### Running Simulations

Execution is driven through the command line or the Makefile targets.

```bash
# Fast baseline: Euler Nx=64 (~30s)
make run-euler-low

# Standard baseline: Euler Nx=128
make run-euler-base

# LES with SGS model enabled: Cs=0.12, Nx=128
make run-les

# Reference, DNS-like run: Euler Nx=256 (~10 min)
make run-high-res
```

Simulations can also be run directly via the CLI runner, allowing for configuration overrides:

```bash
python run_sim.py --config config/les_cs012.yaml --no-plot
python run_sim.py --config config/euler_base.yaml --t-end 1.0 --save-figs
```

HDF5 outputs are saved to `runs/<name>.h5`, structured as follows:

- `/t`: Simulation times `(T,)`
- `/X`, `/Y`: Cell-centred coordinates `(nx, ny)`
- `/rho`: Density `(T, nx, ny)`
- `/vx`, `/vy`: Velocity components `(T, nx, ny)`
- `/P`: Pressure `(T, nx, ny)`
- `/omega`: Vorticity $\omega = \frac{\partial v_y}{\partial x} - \frac{\partial v_x}{\partial y}$ `(T, nx, ny)`

### Post-processing

Extract 0D time series metrics to CSV and compare runs against a high-resolution reference:

```bash
# Extract 0D metrics
python postprocess/time_series.py --h5 runs/euler_base.h5

# Generate RMSE tables and comparison plots
python postprocess/compare_runs.py \
    --ref  runs/0d/high_res_0d.csv \
    --runs runs/0d/euler_base_0d.csv runs/0d/les_cs012_0d.csv \
    --labels euler_128 les_128
```

### Testing and Linting

The test suite covers initial conditions, conservation laws, RK4 diagnostics, LES integration, and I/O roundtrips.

```bash
# Run the pytest suite
make test

# Code quality checks
make lint
make fmt
```

---

## Architecture and Backend

The project maintains two distinct backends through branching to isolate the JAX transition from the fundamental Physics implementation.

| Branch | Back-end | Description |
|---|---|---|
| `cpu-numba` | NumPy | The reference implementation containing all fundamental physics and numerical methodology verification. |
| `main` | JAX / XLA | Drop-in replacement utilizing `jax.jit` on the RK4 advance step. Supports CPU, GPU, and TPU execution. |

### Hardware Acceleration (JAX)

The `main` branch utilizes JAX for XLA compilation, providing substantial speedups (5-20x on CPU, up to 200x on GPU) after an initial JIT compilation overhead of 1-3 seconds.

- **Precision**: 64-bit floats are globally enabled via `jax_enable_x64`.
- **API Parity**: The core solver utilizes `jax.numpy` identically to `numpy`. The I/O boundaries (`sim_io/`, `postprocess/`) lazily convert JAX arrays via `np.asarray()` to ensure compatibility without refactoring.
- **Dynamic Compilation**: The RK4 `dt` is passed as a traced 0-D array (`jnp.array(dt)`) to prevent recompilation during dynamic CFL-limited timestepping.

To benchmark the JIT compilation and execution speed:

```bash
make benchmark
```

Deploying to GPUs requires the appropriate `jaxlib` wheel:

```bash
# CUDA (NVIDIA)
pip install -U "jax[cuda12]"

# Apple Silicon (Metal)
pip install -U "jax-metal"
```

---

## Physics and Numerical Formulation

The simulation solves the 2D compressible Euler equations. The Kelvin-Helmholtz instability serves as a stringent test for compressible FV schemes, SGS models, and turbulent mixing kinematics.

### Governing Equations

The system is defined by the conservation of mass, momentum, and total energy:

$$ \frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{u}) = 0 $$

$$ \frac{\partial (\rho \mathbf{u})}{\partial t} + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u} + P \mathbf{I} - \boldsymbol{\tau}) = 0 $$

$$ \frac{\partial E}{\partial t} + \nabla \cdot ((E+P)\mathbf{u} - \boldsymbol{\tau} \cdot \mathbf{u} + \mathbf{q}) = 0 $$

Using the ideal-gas equation of state:

$$ P = (\gamma-1)\left( E - \frac{1}{2}\rho|\mathbf{u}|^2 \right), \quad \gamma = \frac{5}{3} $$

For purely inviscid (Euler) runs, the SGS stress tensor ($\boldsymbol{\tau}$) and heat flux ($\mathbf{q}$) are identically zero. 

### Smagorinsky LES Closure

For LES configurations, unresolved turbulent stresses are modeled via the Smagorinsky eddy-viscosity abstraction (1963). The kinematic eddy viscosity is:

$$ \nu_{sgs}(\mathbf{x}) = (C_s \cdot \Delta)^2 |\mathbf{S}| $$

Where:
- $\Delta = \sqrt{\Delta x \Delta y}$ is the filter width.
- $|\mathbf{S}| = \sqrt{2 S_{ij} S_{ij}}$ is the strain-rate magnitude.
- $S_{ij} = \frac{1}{2}(\partial_i v_j + \partial_j v_i)$ is the symmetric strain-rate tensor.

The deviatoric, traceless SGS stress tensor is:

$$ \tau_{ij} = 2 \nu_{sgs} \left( S_{ij} - \frac{1}{3}\delta_{ij} \nabla \cdot \mathbf{v} \right) $$

The SGS heat flux utilizes a turbulent Prandtl number ($Pr_{sgs} = 0.9$):

$$ q_i = -\kappa_{sgs} \frac{\partial T}{\partial x_i}, \quad \kappa_{sgs} = \frac{\rho \nu_{sgs} \gamma}{(\gamma-1) Pr_{sgs}} $$

These terms act as viscous corrections added to the inviscid fluxes ($\mathbf{F}_{total} = \mathbf{F}_{inv} - \boldsymbol{\tau}$), ensuring energy dissipation from resolved scales.

| $C_s$ Constant | Regime | Impact |
|---|---|---|
| 0.0 | Pure Euler | Under-resolves small scales; relies entirely on numerical diffusion. |
| 0.10–0.12 | Shear-flow LES | Recommended tuning for KHI. Provides necessary dissipation without suppressing growth. |
| 0.17–0.18 | Isotropic turbulence | Theoretical value derived by Lilly (1967). |
| > 0.20 | Over-dissipative | Artificially dampens instability development. |

---

## Numerical Discretization

The solver implementation strictly adheres to the Method of Lines (MoL) using a finite-volume approach.

| Component | Implementation | Characteristics |
|---|---|---|
| Spatial Reconstruction | MUSCL | 2nd-order TVD with MinMod slope limiting. |
| Riemann Solver | Local Lax-Friedrichs (Rusanov) | Utilizes direction-local signal speeds to prevent cross-face dissipation contamination. |
| Time Integration | Classical RK4 | 4th-order temporal accuracy. |
| Boundary Conditions | Fully Periodic | Machine-precision mass conservation. |

### RK4 Time Integration

The standard RK4 scheme advances the state $U^n \to U^{n+1}$ without a Hancock predictor step; temporal accuracy is derived entirely from the integration weights:

$$ k_1 = \mathcal{L}(U^n) $$
$$ k_2 = \mathcal{L}\left(U^n + \frac{\Delta t}{2} k_1\right) $$
$$ k_3 = \mathcal{L}\left(U^n + \frac{\Delta t}{2} k_2\right) $$
$$ k_4 = \mathcal{L}(U^n + \Delta t k_3) $$
$$ U^{n+1} = U^n + \frac{\Delta t}{6} (k_1 + 2k_2 + 2k_3 + k_4) $$

Where $\mathcal{L}(U) = -\nabla \cdot \mathbf{F}$.

### Rusanov Flux Formulation

Independent signal speeds for orthogonal faces prevent asymmetric diffusion artifacts.

$$ \mathbf{F}_{LF} = \frac{1}{2}(\mathbf{F}(U_L) + \mathbf{F}(U_R)) - \frac{1}{2} C (U_R - U_L) $$

$$ C_X = \max(c_{s,L} + |v_{x,L}|, c_{s,R} + |v_{x,R}|) $$
$$ C_Y = \max(c_{s,B} + |v_{y,B}|, c_{s,T} + |v_{y,T}|) $$

---

## Machine Learning Calibration

The repository includes a generalized ML pipeline (`03_cs_sweep.ipynb`) to predict optimal Smagorinsky constants $C_s^*(t)$ dynamically. 

A residual Multi-Layer Perceptron (Architecture: `Linear -> LayerNorm -> ReLU` $\times 3$) is trained on dataset sweeps minimizing enstrophy RMSE against high-resolution reference datasets. This allows for rapid inference of scaling parameters without exhaustive parameter search runs.

---

## Project Layout

```text
KHI/
├── src/
│   ├── solver.py            # Main solver, vorticity caching, execution loop
│   ├── time_stepping.py     # RK4 Integrator and CFL logic
│   ├── fluxes.py            # Rusanov flux implementation
│   ├── reconstruction.py    # MUSCL TVD formulation
│   ├── viscosity.py         # Subgrid-scale modeling
│   └── initial_conditions.py# KHI and Gaussian Advection definitions
│
├── sim_io/                  # HDF5 I/O and metric extraction
├── postprocess/             # Analysis and plotting utilities
├── ml_calib/                # PyTorch datasets and MLP Regressor
├── config/                  # YAML execution definitions
├── notebooks/               # Interactive exploration and ML sweeps
├── tests/                   # Core methodology validation
└── run_sim.py               # Top-level entrypoint
```

## References

1. Mocz, P. (2016). *Create Your Own Finite Volume Fluid Dynamics Solver.*
2. Smagorinsky, J. (1963). *General circulation experiments with the primitive equations.* Monthly Weather Review, 91.
3. Lilly, D. K. (1967). *The representation of small-scale turbulence in numerical simulation experiments.* NCAR Manuscript 281.
4. Gottlieb, S. & Shu, C.-W. (1998). *Total variation diminishing Runge-Kutta schemes.* Mathematics of Computation, 67.
