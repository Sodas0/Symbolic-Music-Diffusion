#!/bin/bash
# Install EVERY dependency this repo needs, into the currently active Python
# environment, then verify that each one imports.
#
#   ./install_dependencies.sh                 # install everything
#   ./install_dependencies.sh --verify-only   # check what is installed, change nothing
#   ./install_dependencies.sh --skip-torch --skip-flash-attn
#
# This does NOT create an environment -- it installs into whatever `python` is
# first on PATH (a conda env, a venv, or the system interpreter), so activate
# the environment you want first. setup_env.sh creates the "sym_music_dif"
# conda env and then calls this script.
#
# What it installs:
#   1. PyTorch          skipped if torch already imports. With conda available
#                       it uses the CUDA 12.1 conda build (what the cluster env
#                       was built with); otherwise the default pip wheel.
#   2. requirements.txt numpy / scipy / einops / librosa / pretty_midi / tqdm /
#                       matplotlib / wandb / muspy / rapidfuzz / omegaconf /
#                       huggingface_hub
#   3. flash_attn       optional and best-effort: it needs nvcc and a long
#                       build, and model.py falls back to torch SDPA without it
#   4. MGEval           vendored into third_party/mgeval (used by
#                       eval_scripts/test_musicality.py and test_distribution.py)
#
# Why MGEval is vendored rather than pip-installed: it is not on PyPI, its repo
# has no setup.py/pyproject.toml, and mgeval/core.py is Python-2 source (two
# `print "..."` statements) that imports the Python-2-only `python-midi` package
# at module level. This script clones it and rewrites those two statements; the
# `midi` import is stubbed at runtime by the eval scripts, which only call the
# pretty_midi-based features (the midi-pattern ones are never used).
#
# Re-running is safe: every step is idempotent (pip skips satisfied
# requirements, the clone and the patch are both no-ops the second time).
#
# Run this on the cluster too -- third_party/ is git-ignored, so the vendored
# MGEval does not travel with SyncToServer.bash.

set -euo pipefail

cd "$(dirname "$0")"

SKIP_TORCH=0
SKIP_FLASH=0
VERIFY_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --skip-torch)       SKIP_TORCH=1 ;;
        --skip-flash-attn)  SKIP_FLASH=1 ;;
        --verify-only)      VERIFY_ONLY=1 ;;
        -h|--help)
            sed -n '2,38p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *)
            echo "ERROR: unknown option '$arg' (try --help)" >&2
            exit 1 ;;
    esac
done

echo ">> Python:  $(python --version 2>&1)  [$(command -v python)]"
echo ">> pip:     $(python -m pip --version 2>&1 | cut -d' ' -f1-2)"
[ -n "${CONDA_DEFAULT_ENV:-}" ] && echo ">> conda env: ${CONDA_DEFAULT_ENV}"

if [ "$VERIFY_ONLY" -eq 0 ]; then
    # -----------------------------------------------------------------------
    # 1. PyTorch
    # -----------------------------------------------------------------------
    if [ "$SKIP_TORCH" -eq 1 ]; then
        echo ">> [1/4] PyTorch: skipped (--skip-torch)"
    elif python -c "import torch" 2>/dev/null; then
        echo ">> [1/4] PyTorch: already installed ($(python -c 'import torch; print(torch.__version__)'))"
    elif command -v conda >/dev/null 2>&1 && [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
        echo ">> [1/4] PyTorch: installing the CUDA 12.1 conda build"
        conda install -y -c pytorch -c nvidia pytorch pytorch-cuda=12.1
    else
        echo ">> [1/4] PyTorch: no conda env active -- installing the default pip wheel."
        echo "         For a specific CUDA build see https://pytorch.org/get-started/locally/"
        python -m pip install torch
    fi

    # -----------------------------------------------------------------------
    # 2. Everything else from requirements.txt
    # -----------------------------------------------------------------------
    echo ">> [2/4] pip installing requirements.txt"
    python -m pip install --upgrade pip wheel setuptools
    python -m pip install -r requirements.txt

    # -----------------------------------------------------------------------
    # 3. flash_attn (optional)
    # -----------------------------------------------------------------------
    if [ "$SKIP_FLASH" -eq 1 ]; then
        echo ">> [3/4] flash_attn: skipped (--skip-flash-attn)"
    elif python -c "import flash_attn" 2>/dev/null; then
        echo ">> [3/4] flash_attn: already installed"
    else
        echo ">> [3/4] flash_attn: attempting the build (several minutes; needs nvcc)."
        echo "         Failure here is fine -- model.py falls back to torch SDPA."
        # packaging + ninja are documented build-time requirements; the build must
        # see the already-installed torch, hence --no-build-isolation.
        python -m pip install --upgrade packaging ninja
        python -m pip install flash-attn --no-build-isolation \
            || echo "!! flash_attn install failed. Continuing without it (SDPA fallback)."
    fi

    # -----------------------------------------------------------------------
    # 4. MGEval (vendored, Python-3 patched)
    # -----------------------------------------------------------------------
    MGEVAL_DIR="third_party/mgeval"
    if [ ! -d "$MGEVAL_DIR/.git" ]; then
        echo ">> [4/4] MGEval: cloning into $MGEVAL_DIR"
        mkdir -p third_party
        git clone --depth 1 https://github.com/RichardYang40148/mgeval.git "$MGEVAL_DIR"
    else
        echo ">> [4/4] MGEval: already cloned at $MGEVAL_DIR"
    fi
    python - "$MGEVAL_DIR/mgeval/core.py" <<'PY'
import re, sys
from pathlib import Path

path = Path(sys.argv[1])
src  = path.read_text()
# `print "text"` -> `print("text")`. Only these two lines are Python-2-only;
# everything else in core.py is valid Python 3.
patched, n = re.subn(r'^(\s*)print (".*")\s*$', r'\1print(\2)', src, flags=re.M)
if n:
    path.write_text(patched)
    print(f">>       patched {n} Python-2 print statement(s) in {path}")
PY
fi

# ---------------------------------------------------------------------------
# Verify: import everything and report. Required failures make this exit 1.
# ---------------------------------------------------------------------------
echo ""
echo ">> Verifying imports"
python - <<'PY'
import importlib, sys, types
from pathlib import Path

# (module, attribute holding the version, required?)
CHECKS = [
    ("numpy",           "__version__", True),
    ("scipy",           "__version__", True),
    ("torch",           "__version__", True),
    ("einops",          "__version__", True),
    ("tqdm",            "__version__", True),
    ("matplotlib",      "__version__", True),
    ("wandb",           "__version__", True),
    ("pretty_midi",     "__version__", True),
    ("librosa",         "__version__", True),
    ("muspy",           "__version__", True),
    ("rapidfuzz",       "__version__", True),
    # Optional by design -- the code paths that use these degrade gracefully, so
    # a missing one is reported but never fails the check.
    ("omegaconf",       "__version__", False),   # model_comp.py stubs it out
    ("huggingface_hub", "__version__", False),   # model_comp.py only
    ("flash_attn",      "__version__", False),   # model.py falls back to torch SDPA
]

missing = []
for name, attr, required in CHECKS:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, attr, "?")
        print(f"   OK        {name:<16} {ver}")
    except Exception as e:
        tag = "MISSING  " if required else "optional "
        print(f"   {tag} {name:<16} ({type(e).__name__}: {e})")
        if required:
            missing.append(name)

# MGEval is vendored, not installed: same sys.path + `midi` stub the eval
# scripts use (python-midi is Python-2 only and none of the features we call
# touch it).
mgeval_dir = Path("third_party/mgeval").resolve()
sys.path.insert(0, str(mgeval_dir))
sys.modules.setdefault("midi", types.ModuleType("midi"))
try:
    from mgeval import core
    core.metrics()
    print(f"   OK        {'mgeval':<16} vendored at {mgeval_dir}")
except Exception as e:
    print(f"   MISSING   {'mgeval':<16} ({type(e).__name__}: {e})")
    missing.append("mgeval")

# CUDA is a property of the machine, not of the install -- report, never fail.
try:
    import torch
    print(f"   ---       CUDA available: {torch.cuda.is_available()}"
          + (f"  ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
except Exception:
    pass

if missing:
    print(f"\n>> INCOMPLETE: {len(missing)} required dependency/ies missing: {', '.join(missing)}")
    sys.exit(1)
print("\n>> All required dependencies are installed.")
PY

echo ">> Done -- the training, generation and eval_scripts/ entry points are ready to run."
