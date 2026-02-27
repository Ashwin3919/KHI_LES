.PHONY: all venv install test lint fmt run-euler-low run-les clean help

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
	@echo "✓  Dependencies installed"

# ── Run test suite ────────────────────────────────────────────────────────────
test: install
	$(PYTEST) tests/ -v --tb=short

# ── Lint (ruff — fast Flake8 replacement) ─────────────────────────────────────
lint: install
	$(VENV_BIN)/ruff check src/ sim_io/ postprocess/ ml_calib/ tests/ run_sim.py \
	    --select E,F,W,I --ignore E501 || true

# ── Auto-format (ruff format) ─────────────────────────────────────────────────
fmt: install
	$(VENV_BIN)/ruff format src/ sim_io/ postprocess/ ml_calib/ tests/ run_sim.py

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
	@echo "✓  venv removed"

# ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  CompressibleFVD_LesKHI — Makefile targets"
	@echo ""
	@echo "  make venv          Create .venv with Python $(PYTHON)"
	@echo "  make install       Install all requirements into .venv"
	@echo "  make test          Run pytest test suite"
	@echo "  make lint          Run ruff linter"
	@echo "  make fmt           Auto-format code with ruff"
	@echo "  make run-euler-low Run Euler Nx=64 simulation"
	@echo "  make run-euler-base Run Euler Nx=128 simulation"
	@echo "  make run-les       Run LES Cs=0.12 Nx=128 simulation"
	@echo "  make run-high-res  Run high-res Nx=256 reference"
	@echo "  make postprocess   Extract 0D metrics CSVs"
	@echo "  make clean         Remove __pycache__, .pytest_cache"
	@echo "  make clean-runs    Remove HDF5 and CSV outputs"
	@echo "  make distclean     Remove venv + all build artefacts"
	@echo ""
