# manual_eval

Manual, qualitative evaluation tools for the **MistakeSimCorruptionV2** corruptor
and V2-trained models. Two CLI scripts (usable on their own) plus a PyQt6 GUI
that drives them.

## Files
| File | What it is |
|---|---|
| `mistakeSimV2.py` | CLI: corrupt one MIDI/SME file with the 10 V2 knobs → `.txt`/`.mid`/`.wav` + `params.json` |
| `mistakeSimV2Predictions.py` | CLI: run a MIDI/SME file through a V2 checkpoint (conditioning = the knobs) → `.txt`/`.mid`/`.wav` + manifest |
| `gui.py` | PyQt6 GUI: piano-roll editor + corruption/prediction front-end (shells out to the two scripts) |
| `manual_eval_common.py` | shared helpers for the two CLI scripts |
| `gui_core.py` | Qt-free logic for the GUI (parsing, geometry, NUL insertion, mask, params, commands) |

## The 10 corruption knobs
`--pp/--pstd` pitch, `--vp/--vstd` velocity, `--dp/--dstd` duration,
`--tp/--tstd` time_shift (each `prob`/`std`), `--i` insertion rate, `--d`
deletion rate. All default to 0 (no corruption / conditioning on that axis).

## CLI usage
```bash
# 1) corrupt a clean file
python manual_eval/mistakeSimV2.py INPUT.mid ./corrupted \
    --pp 0.15 --pstd 0.05 --tp 0.2 --tstd 0.1 --i 0.1 --d 0.1 --seed 42

# 2) run the corrupted file back through the model with the SAME knobs
python manual_eval/mistakeSimV2Predictions.py \
    saved_models/tiny/MistakeSimCorruptionV2/ \
    ./corrupted/INPUT_corrupted.txt ./predicted \
    --pp 0.15 --pstd 0.05 --tp 0.2 --tstd 0.1 --i 0.1 --d 0.1 --refining_steps 2
```

**Prediction mask** (`--prediction_mask CSV`): a `(seq_len//4) × 4` CSV, one row
per note, columns `[pitch, velocity, duration, time_shift]`. A cell of `0` LOCKS
that slot (the model copies the input token through unchanged); `1` lets the
model predict it. Default: no mask (predict every slot).

**Refining steps** (`--refining_steps R`): `0` = a single DIRECT prediction pass
(default). `R>0` adds R refinement passes (R+1 total): the conditioning is
decremented from the given levels toward 0 in equal steps, re-running the model
on its previous prediction each pass (no re-corruption between passes). NULs are
handled the same as a direct prediction.

## GUI
```bash
python manual_eval/gui.py            # or: python manual_eval/gui.py INPUT.mid
```
- **Open** a MIDI or SME `.txt`; it appears as a piano roll (velocity = color;
  NUL notes in the red lane below).
- **Select** notes (click / rubber-band). **Lock P/V/D/T** toggles a copy-through
  lock on the selection (→ the prediction-mask CSV) so those attributes can't be
  changed by the model. Locked edges are colored (pitch=left, vel=top, dur=right,
  time_shift=bottom).
- **Edit selected note(s)** — the panel edits pitch / velocity / duration (s) /
  time-shift (s) of every selected note (real notes *and* inserted/deleted NULs;
  the **NUL** checkbox sets/clears the pitch). Changing a field applies it to the
  whole selection and keeps the selection so you can edit several attributes.
- **Insert NUL** adds a "fake deleted" note after the selected note (borrowing a
  slice of its time-shift, so total timing is preserved; velocity/duration start
  random and are editable) for the model to fill in.
- **Delete → NUL** turns selected notes into NUL deletion markers in place
  (pitch removed, velocity/duration/time-shift kept) so the model restores them.
- **Remove** drops selected notes from the sequence entirely, donating each
  removed note's time-shift to the previous note so total timing is preserved.
- **Corruption** and **Prediction** each have their own parameter panel, JSON
  load/save, and output directory (defaults `./corrupted`, `./predicted`). Set
  **Refining Steps** for the prediction (0 = direct). The result appears in the lower "Result" pane;
  `▶` buttons play the input/corrupted/predicted audio.

Corruption always uses the clean loaded file (the lock/NUL edits apply only to
prediction). Runs use the first 256 notes (the model's context).
