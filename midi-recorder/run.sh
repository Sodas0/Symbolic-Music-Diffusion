#!/usr/bin/env bash
# Launch the MIDI recorder using its local virtual environment.
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python midi_recorder.py
