# MIDI Recorder

A small Tkinter app that records from a MIDI input device and saves both a
`.mid` file and a rendered `.wav` (piano) to `./recordings/`.

## Run

```bash
./run.sh
```

or directly:

```bash
.venv/bin/python midi_recorder.py
```

## Usage

1. Pick your MIDI input device from the dropdown (use **Refresh** if you plug
   one in after launching).
2. Press **● Record** and play.
3. Press **■ Stop**. Two files appear in `recordings/`:
   - `recording_YYYYMMDD_HHMMSS.mid`
   - `recording_YYYYMMDD_HHMMSS.wav`

## Setup (if the venv is missing)

The app runs in a Python 3.12 virtual environment (`.venv`), because the
system Python 3.14 has no prebuilt wheels for some deps yet.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Notes

- WAV rendering copies `../data/data_conversions.py` (`midi_to_wav`): it uses
  the **FluidSynth CLI + a General MIDI SoundFont** for realistic samples when
  available, and falls back to `pretty_midi`'s additive-sine `synthesize()`
  otherwise. For the richer sound install FluidSynth and a `.sf2`, e.g.:

  ```bash
  sudo dnf install fluidsynth fluid-soundfont-gm
  ```

  (searched paths: `/usr/share/soundfonts/`, `/usr/share/sounds/sf2/`).
- The `Midi Through` loopback port is hidden from the device list when real
  devices are present.
