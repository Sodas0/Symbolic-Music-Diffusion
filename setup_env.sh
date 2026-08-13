#!/usr/bin/env bash
# Create the "sym_music_dif" conda environment, then install every dependency
# into it by delegating to install_dependencies.sh.
#
# Usage:
#   bash setup_env.sh                       # create the env + install everything
#   bash setup_env.sh --skip-flash-attn     # extra args pass through to
#                                           # install_dependencies.sh
#
# Requires a working conda (Miniconda or Anaconda) installation already on PATH.
# If the environment already exists, run install_dependencies.sh directly
# instead -- this script only adds the env creation on top of it.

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
# 3. Everything else -- PyTorch, requirements.txt, flash_attn and the vendored
#    MGEval -- comes from install_dependencies.sh, so the dependency list lives
#    in exactly one place. It installs into the environment activated above and
#    verifies every import at the end.
# ---------------------------------------------------------------------------
echo ">> Installing dependencies via install_dependencies.sh..."
bash "${REPO_DIR}/install_dependencies.sh" "$@"

# ---------------------------------------------------------------------------
# 4. Done
# ---------------------------------------------------------------------------
echo ""
echo "Setup complete."
echo "Activate the environment with:"
echo "    conda activate ${ENV_NAME}"
