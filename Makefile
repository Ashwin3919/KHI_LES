.PHONY: all venv install test lint fmt \
        run-euler-low run-euler-base run-les run-high-res \
        jax-info benchmark postprocess \
        clean clean-runs clean-all distclean help

# ── Config ────────────────────────────────────────────────────────────────────
PYTHON     := python3
VENV       := .venv
VENV_BIN   := $(VENV)/bin
PIP        := $(VENV_BIN)/pip
PY         := $(VENV_BIN)/python
PYTEST     := $(VENV_BIN)/pytest
RUFF       := $(VENV_BIN)/ruff

# ── Default target ────────────────────────────────────────────────────────────
all: install

# ── Virtual environment ───────────────────────────────────────────────────────
$(VENV)/bin/activate:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip setuptools wheel --quiet

venv: $(VENV)/bin/activate
	@echo "✓  venv ready at $(VENV)/"

# ── Install dependencies ──────────────────────────────────────────────────────
install: venv
	$(PIP) install -r requirements.txt --quiet
	@echo "✓  Dependencies installed (numpy + JAX + torch + ruff)"

# ── Run test suite ────────────────────────────────────────────────────────────
test: install
	$(PYTEST) tests/ -v --tb=short

# ── Lint (ruff — fast Flake8 replacement) ─────────────────────────────────────
lint: install
	$(RUFF) check src/ sim_io/ postprocess/ ml_calib/ tests/ run_sim.py \
	    --select E,F,W,I --ignore E501 || true

# ── Auto-format (ruff format) ─────────────────────────────────────────────────
fmt: install
	$(RUFF) format src/ sim_io/ postprocess/ ml_calib/ tests/ run_sim.py

# ── JAX diagnostics ──────────────────────────────────────────────────────────
# Prints JAX version, enabled back-end, and visible devices.
# Useful to confirm GPU/TPU is detected before a long run.
jax-info: install
	$(PY) -c "\
import jax; \
import jax.numpy as jnp; \
print('JAX version :', jax.__version__); \
print('Backend     :', jax.default_backend()); \
print('Devices     :', jax.devices()); \
x = jnp.ones((4,4)); \
print('x64 enabled :', x.dtype == jnp.float64 if hasattr(jnp, 'float64') else False); \
print('Smoke test  : OK (jnp.ones(4,4) =', x.shape, x.dtype, ')')"

# ── JIT warm-up benchmark (Nx=32, 20 steps) ──────────────────────────────────
# Measures wall time of 20 solver steps after JIT compilation.
# Expected: first call triggers XLA compile (~1-3s), subsequent steps fast.
benchmark: install
	$(PY) -c "\
import time, yaml; \
from src.solver import FiniteVolumeSolver; \
cfg = {'simulation': {'name':'bench','Nx':32,'Ny':32,'boxSizeX':1.0,'boxSizeY':1.0,'tEnd':10.0,'tOut':100.0,'courant_fac':0.4,'gamma':1.6666667,'useSlopeLimiting':False}, 'viscosity':{'model':'smagorinsky','Cs':0.12,'Pr_sgs':0.9}, 'initial_condition':{'type':'kelvin_helmholtz','w0':0.1,'sigma':0.03536}, 'io':{}}; \
s = FiniteVolumeSolver(cfg); s.initialize(); \
t0 = time.perf_counter(); [s.step() for _ in range(1)]; t1 = time.perf_counter(); \
print(f'Step 1 (JIT compile+run): {t1-t0:.3f}s'); \
t0 = time.perf_counter(); [s.step() for _ in range(19)]; t1 = time.perf_counter(); \
print(f'Steps 2-20 (compiled)  : {t1-t0:.3f}s  ({(t1-t0)/19*1000:.1f} ms/step)')"

# ── Quick simulation runs ─────────────────────────────────────────────────────
run-euler-low:
	$(PY) run_sim.py --config config/euler_low.yaml --no-plot

run-euler-base:
	$(PY) run_sim.py --config config/euler_base.yaml --no-plot

run-les:
	$(PY) run_sim.py --config config/les_cs012.yaml --no-plot

run-high-res:
	$(PY) run_sim.py --config config/high_res.yaml --no-plot

# ── Post-process ──────────────────────────────────────────────────────────────
postprocess:
	$(PY) postprocess/time_series.py --h5 runs/euler_base.h5
	$(PY) postprocess/time_series.py --h5 runs/les_cs012.h5

# ── Clean artefacts ───────────────────────────────────────────────────────────
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache"   -exec rm -rf {} + 2>/dev/null || true
	@echo "✓  Build artefacts cleaned"

clean-runs:
	rm -f runs/*.h5 runs/0d/*.csv
	@echo "✓  Simulation outputs cleaned"

clean-all: clean clean-runs

# ── Remove venv (full reset) ──────────────────────────────────────────────────
distclean: clean-all
	rm -rf $(VENV)
	@echo "✓  venv removed — run 'make install' to rebuild"

# ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  KHI-LES solver — Makefile targets"
	@echo "  Branch: jax  (JAX/XLA back-end)"
	@echo ""
	@echo "  Setup"
	@echo "    make venv            Create .venv with $(PYTHON)"
	@echo "    make install         Install all deps (numpy, jax, torch, ruff, …)"
	@echo ""
	@echo "  Quality"
	@echo "    make test            Run pytest suite (30 tests)"
	@echo "    make lint            ruff check (E,F,W,I rules)"
	@echo "    make fmt             ruff format (auto-fix)"
	@echo ""
	@echo "  JAX"
	@echo "    make jax-info        Print JAX version, backend, devices"
	@echo "    make benchmark       JIT warm-up + 20-step timing (Nx=32)"
	@echo ""
	@echo "  Simulations"
	@echo "    make run-euler-low   Euler Nx=64  (fast baseline)"
	@echo "    make run-euler-base  Euler Nx=128"
	@echo "    make run-les         LES Cs=0.12 Nx=128"
	@echo "    make run-high-res    Euler Nx=256 (reference, slow)"
	@echo ""
	@echo "  Post-processing"
	@echo "    make postprocess     Extract 0D CSVs from completed runs"
	@echo ""
	@echo "  Cleanup"
	@echo "    make clean           Remove __pycache__, .pytest_cache"
	@echo "    make clean-runs      Remove HDF5 and CSV outputs"
	@echo "    make distclean       Remove venv + all build artefacts"
	@echo ""
