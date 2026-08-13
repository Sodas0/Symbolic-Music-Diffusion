#!/bin/bash
# Install the extra dependencies eval_scripts/test_musicality.py needs, then verify they import.
#
#   ./install_musicality_deps.sh
#
# Installs:
#   muspy     (pip)  - pitch count / pitch range / pitch-in-scale rate / groove consistency
#   rapidfuzz (pip)  - Levenshtein distance on the realized token sequences
#   MGEval    (vendored clone into third_party/mgeval) - avg_IOI + the pitch-count /
#                      pitch-range reference implementations used by --verify
#
# Why MGEval is vendored rather than pip-installed: it is not on PyPI, its repo
# has no setup.py/pyproject.toml, and mgeval/core.py is Python-2 source (two
# `print "..."` statements) that imports the Python-2-only `python-midi` package
# at module level. This script clones it and rewrites those two statements; the
# `midi` import is stubbed out at runtime by eval_scripts/test_musicality.py, which only calls
# the pretty_midi-based features (the midi-pattern ones are never used).
# Re-running is safe: the clone and the patch are both idempotent.
#
# Run this on the cluster too -- third_party/ is git-ignored, so it does not
# travel with SyncToServer.bash.

set -euo pipefail

cd "$(dirname "$0")"

echo ">> pip installing muspy + rapidfuzz"
pip install muspy rapidfuzz

MGEVAL_DIR="third_party/mgeval"
if [ ! -d "$MGEVAL_DIR/.git" ]; then
    echo ">> cloning MGEval into $MGEVAL_DIR"
    mkdir -p third_party
    git clone --depth 1 https://github.com/RichardYang40148/mgeval.git "$MGEVAL_DIR"
else
    echo ">> MGEval already cloned at $MGEVAL_DIR"
fi

echo ">> patching MGEval's Python-2 print statements"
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
print(f">> patched {n} print statement(s) in {path}")
PY

echo ">> verifying imports"
python - <<'PY'
import sys, types
from pathlib import Path

import muspy, rapidfuzz, pretty_midi
sys.path.insert(0, str(Path("third_party/mgeval").resolve()))
sys.modules.setdefault("midi", types.ModuleType("midi"))  # python-midi is py2-only; unused here
from mgeval import core
core.metrics()
print(f">> OK  muspy {muspy.__version__}  rapidfuzz {rapidfuzz.__version__}  "
      f"pretty_midi {pretty_midi.__version__}  mgeval (vendored)")
PY

echo ">> done -- eval_scripts/test_musicality.py is ready to run"
