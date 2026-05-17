#!/usr/bin/env bash
# Create the "sym_music_dif" conda environment with everything needed to run
# the top-level .py files and data/*.py files of this repo.
#
# Usage:
#   bash setup_env.sh
#
# Requires a working conda (Miniconda or Anaconda) installation already on PATH.

set -euo pipefail

ENV_NAME="sym_music_dif"
PY_VERSION="3.11"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ_FILE="${REPO_DIR}/requirements.txt"

# ---------------------------------------------------------------------------
# 1. Sanity: conda must be available
# ---------------------------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: 'conda' was not found on PATH."
    echo "Install Miniconda first: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Make `conda activate` work inside this non-interactive shell.
CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# ---------------------------------------------------------------------------
# 2. Create (or reuse) the environment
# ---------------------------------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo ">> Environment '${ENV_NAME}' already exists - reusing it."
else
    echo ">> Creating conda environment '${ENV_NAME}' with Python ${PY_VERSION}..."
    conda create -y -n "${ENV_NAME}" "python=${PY_VERSION}" pip
fi

conda activate "${ENV_NAME}"
echo ">> Active env: $(conda info --envs | grep '*' || true)"
echo ">> Python:     $(python --version)"

# ---------------------------------------------------------------------------
# 3. PyTorch (CUDA 12.1 build)
# ---------------------------------------------------------------------------
echo ">> Installing PyTorch (CUDA 12.1 build)..."
conda install -y -n "${ENV_NAME}" \
    -c pytorch -c nvidia \
    pytorch pytorch-cuda=12.1

# ---------------------------------------------------------------------------
# 4. Remaining Python deps via pip
# ---------------------------------------------------------------------------
echo ">> Installing pip dependencies from ${REQ_FILE}..."
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r "${REQ_FILE}"

# ---------------------------------------------------------------------------
# 5. flash_attn (optional, build can take a while; needs CUDA toolkit + nvcc)
# ---------------------------------------------------------------------------
echo ">> Attempting to install flash_attn (this may take several minutes)..."
echo "   If this step fails, the repo still runs - model.py has an SDPA fallback."
# packaging is a documented build-time requirement for flash_attn.
python -m pip install --upgrade packaging ninja
if ! python -m pip install flash-attn --no-build-isolation; then
    echo "!! flash_attn install failed. Continuing without it."
    echo "   model.py auto-detects this and falls back to torch SDPA."
fi

# ---------------------------------------------------------------------------
# 6. Done
# ---------------------------------------------------------------------------
echo ""
echo "Setup complete."
echo "Activate the environment with:"
echo "    conda activate ${ENV_NAME}"
