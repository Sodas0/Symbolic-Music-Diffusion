"""Qt-free logic for the manual-eval GUI.

Everything here is plain Python (no PyQt, no torch) so it can be unit-tested
headlessly and keeps the GUI process lightweight -- the heavy corruption /
prediction work runs in a subprocess (mistakeSimV2.py / mistakeSimV2Predictions.py),
which loads torch on its own. This module handles:

  * parsing a MIDI or SME (.txt) file into an editable list of Notes,
  * piano-roll geometry (onset / duration / pitch / velocity per note),
  * inserting NUL "fake deleted" notes with corruptor-style time-shift splitting
    (so total timing is preserved),
  * the per-note prediction-mask matrix + CSV (0 = locked / copy-through),
  * SME serialization of the edited sequence,
  * params-JSON load/save (compatible with the scripts' *.params.json),
  * building the command lines that shell out to the two CLI scripts.

Token conventions come straight from tokenizer.py: notes are 4 tokens
[pitch, velocity, duration, time_shift]; DURATION_/TIME_SHIFT_ carry a BIN INDEX
into tokenizer.TIME_BINS (seconds); PITCH_/VELOCITY_ carry the raw MIDI value.
"""

from __future__ import annotations

import os
import sys
import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# repo root so `tokenizer` and the `data` package import (read-only use here).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tokenizer
from data import data_conversions

TIME_BINS = np.asarray(tokenizer.TIME_BINS)     # seconds per duration/timeshift bin index
N_TIME_BINS = len(TIME_BINS)
NUL = tokenizer.MISTAKE_TOKEN                    # '<NUL>'
EOS = tokenizer.PAD_TOKEN                        # '<EOS>'
MAX_PITCH = len(tokenizer.PITCH_BINS) - 1        # 127
MAX_VEL = len(tokenizer.VELOCITY_BINS) - 1       # 127

# CLI knob order (must match manual_eval_common.TVAL_ORDER).
KNOBS = ['pp', 'vp', 'dp', 'tp', 'pstd', 'vstd', 'dstd', 'tstd', 'i', 'd']
DEFAULT_KNOBS = {k: 0.0 for k in KNOBS}


# ---------------------------------------------------------------------------
# token helpers
# ---------------------------------------------------------------------------
def _tok_val(tok: str):
    """'PITCH_60'->60, 'TIME_SHIFT_3'->3; special tokens ('<NUL>','<EOS>')->None."""
    if not tok or tok.startswith('<'):
        return None
    return int(tok.rsplit('_', 1)[1])


def quantize_sec(sec: float) -> int:
    """Seconds -> nearest duration/time-shift bin index (like data_conversions._quantize)."""
    return int(np.argmin(np.abs(TIME_BINS - float(sec))))


def pitch_token(p: int) -> str:
    return f"PITCH_{int(np.clip(p, 0, MAX_PITCH))}"


def vel_token(v: int) -> str:
    return f"VELOCITY_{int(np.clip(v, 0, MAX_VEL))}"


def dur_token(idx: int) -> str:
    return f"DURATION_{int(np.clip(idx, 0, N_TIME_BINS - 1))}"


def shift_token(idx: int) -> str:
    return f"TIME_SHIFT_{int(np.clip(idx, 0, N_TIME_BINS - 1))}"


# ---------------------------------------------------------------------------
# note model
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class Note:
    """One note = 4 tokens + per-attribute lock flags.

    eq=False -> identity semantics: two notes with the same tokens are still
    distinct objects, so scene items and index lookups never confuse duplicate
    notes (very common in real music).

    A locked attribute (lock_* = True) becomes a 0 in the prediction mask, so the
    model is forced to copy that slot's input token through unchanged. is_nul is a
    user-inserted 'fake deleted' note (pitch == <NUL>) the model should fill."""
    pitch: str
    vel: str
    dur: str
    shift: str
    lock_pitch: bool = False
    lock_vel: bool = False
    lock_dur: bool = False
    lock_shift: bool = False

    @property
    def is_nul(self) -> bool:
        return self.pitch == NUL

    def tokens(self):
        return [self.pitch, self.vel, self.dur, self.shift]

    def locks(self):
        return [self.lock_pitch, self.lock_vel, self.lock_dur, self.lock_shift]


# ---------------------------------------------------------------------------
# parsing + geometry
# ---------------------------------------------------------------------------
def _input_to_tokens(input_path: Path) -> list:
    """MIDI (.mid/.midi) or SME (.txt) -> flat list of string tokens. MIDI is
    transcoded via data_conversions.midi_to_structured_text (temp file)."""
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()
    if suffix in ('.mid', '.midi'):
        fd, tmp = tempfile.mkstemp(suffix='.txt')
        os.close(fd)
        try:
            data_conversions.midi_to_structured_text(str(input_path), tmp)
            return Path(tmp).read_text().split()
        finally:
            os.unlink(tmp)
    if suffix == '.txt':
        return input_path.read_text().split()
    raise ValueError(f"Unsupported input '{input_path}': expected .mid/.midi or .txt")


def parse_file_to_notes(path) -> list:
    """Parse a MIDI or SME file into a list of Note. <EOS> pad notes are dropped;
    <NUL> notes (from a corrupted file) are kept."""
    tokens = _input_to_tokens(Path(path))
    notes = []
    for i in range(0, len(tokens) - 3, 4):
        p, v, d, s = tokens[i:i + 4]
        if p == EOS:                       # padding note
            continue
        notes.append(Note(p, v, d, s))
    return notes


def geometry(notes) -> list:
    """Per-note piano-roll geometry. Returns a list of dicts:
        {index, onset, dur, shift, pitch(int|None), vel(int), is_nul}
    onset[i] = cumulative time-shift of notes 0..i-1 (seconds); dur/shift in
    seconds. NUL notes advance the cursor by their own (split) shift too, so the
    displayed timeline matches the folded MIDI up to bin re-quantization."""
    out = []
    cursor = 0.0
    for idx, n in enumerate(notes):
        d_idx = _tok_val(n.dur)
        s_idx = _tok_val(n.shift)
        dur_sec = float(TIME_BINS[d_idx]) if d_idx is not None else 0.0
        shift_sec = float(TIME_BINS[s_idx]) if s_idx is not None else 0.0
        vel = _tok_val(n.vel)
        out.append(dict(index=idx, onset=cursor, dur=dur_sec, shift=shift_sec,
                        pitch=_tok_val(n.pitch), vel=vel if vel is not None else 0,
                        is_nul=n.is_nul))
        cursor += shift_sec
    return out


def total_time(notes) -> float:
    """Total timeline length (sum of time-shifts + last note's duration), seconds."""
    g = geometry(notes)
    if not g:
        return 0.0
    return max(d['onset'] + d['dur'] for d in g)


# ---------------------------------------------------------------------------
# NUL insertion with corruptor-style time-shift preservation
# ---------------------------------------------------------------------------
def insert_nul_at(notes, pos: int, rng=None):
    """Insert a NUL 'fake deleted' note at list index `pos`, preserving timing.

    Mirrors the mistake-sim insertion time-split: the NUL borrows a random
    fraction of the PRECEDING note's time-shift (notes[pos-1]); that note's shift
    shrinks by the same amount, so the pair's total time is unchanged up to bin
    re-quantization. A leading insertion (pos == 0, no preceding note) gets a
    random shift instead (nothing to borrow), exactly like the corruptor's
    leading mistakes. The NUL gets pitch=<NUL> and RANDOM velocity/duration
    (uniform over each category) -- the user can edit any of these afterward.

    Returns the inserted note's index (== pos)."""
    rng = rng or random
    pos = int(np.clip(pos, 0, len(notes)))

    if pos == 0:
        nul_shift_idx = rng.randint(0, N_TIME_BINS - 1)            # leading: random shift
    else:
        host = notes[pos - 1]
        s_idx = _tok_val(host.shift)
        D = float(TIME_BINS[s_idx]) if s_idx is not None else 0.0
        f = rng.random()
        host_sec = float(TIME_BINS[quantize_sec(f * D)])
        nul_sec = max(0.0, float(TIME_BINS[quantize_sec(D)]) - host_sec)
        host.shift = shift_token(quantize_sec(host_sec))          # host keeps its share
        nul_shift_idx = quantize_sec(nul_sec)

    nul = Note(
        pitch=NUL,
        vel=vel_token(rng.randint(0, MAX_VEL)),                   # random velocity
        dur=dur_token(rng.randint(0, N_TIME_BINS - 1)),          # random duration
        shift=shift_token(nul_shift_idx),
    )
    notes.insert(pos, nul)
    return pos


def delete_notes(notes, indices):
    """Turn each selected note into a NUL 'deleted' note IN PLACE: pitch -> <NUL>,
    velocity/duration/time-shift kept. The slot stays (so timing is unchanged)
    and moves to the NUL lane; the model should restore its pitch."""
    for i in indices:
        if 0 <= i < len(notes):
            notes[i].pitch = NUL


def remove_notes(notes, indices):
    """Remove notes from the sequence ENTIRELY, donating each removed note's
    time-shift to the previous note so total timing is preserved.

    Processed highest-index-first so earlier indices stay valid and, when a run
    of adjacent notes is removed, the donated time cascades back to the first
    surviving note. A removed first note (no previous) simply drops its time."""
    for i in sorted(set(int(x) for x in indices), reverse=True):
        if not (0 <= i < len(notes)):
            continue
        rem_idx = _tok_val(notes[i].shift)
        rem_sec = float(TIME_BINS[rem_idx]) if rem_idx is not None else 0.0
        if i > 0 and rem_sec > 0.0:
            prev = notes[i - 1]
            p_idx = _tok_val(prev.shift)
            p_sec = float(TIME_BINS[p_idx]) if p_idx is not None else 0.0
            prev.shift = shift_token(quantize_sec(p_sec + rem_sec))
        del notes[i]


# ---------------------------------------------------------------------------
# prediction mask + serialization
# ---------------------------------------------------------------------------
def mask_matrix(notes):
    """list of [pitch,vel,dur,shift] rows, 0 where locked (copy-through) else 1."""
    return [[0 if lk else 1 for lk in n.locks()] for n in notes]


def any_locks(notes) -> bool:
    return any(any(n.locks()) for n in notes)


def write_mask_csv(notes, path) -> str:
    with open(path, 'w') as f:
        for row in mask_matrix(notes):
            f.write(",".join(str(v) for v in row) + "\n")
    return str(path)


def write_sme(notes, path) -> str:
    """Serialize the (edited) sequence to an SME .txt -- NUL notes kept verbatim,
    so it round-trips through tokenizer.encode and is a valid model input."""
    lines = [" ".join(n.tokens()) for n in notes]
    Path(path).write_text(("\n".join(lines) + "\n") if lines else "")
    return str(path)


def notes_to_ids(notes) -> list:
    """Flatten notes to a token-id list (for the <NUL>-aware renderer)."""
    toks = []
    for n in notes:
        toks += n.tokens()
    return tokenizer.encode(toks)


def render_notes(notes, out_stem, program=0, sample_rate=44100, sf2=None,
                 compact=True):
    """Render a note list to <out_stem>.mid/.wav (for in-GUI playback of the
    edited input). compact folds each <NUL> note's time into the previous note,
    matching the scripts' default render. Returns (mid_path, wav_path)."""
    ids = notes_to_ids(notes)
    midi_lines = data_conversions.vec_to_structured_text(ids, include_nul=not compact)
    mid, wav = f"{out_stem}.mid", f"{out_stem}.wav"
    data_conversions.structured_lines_to_midi(midi_lines, mid, program=program)
    data_conversions.midi_to_wav(mid, wav, sample_rate=sample_rate, sf2_path=sf2)
    return mid, wav


# ---------------------------------------------------------------------------
# params JSON (compatible with the scripts' *.params.json)
# ---------------------------------------------------------------------------
def knobs_readable(knobs) -> dict:
    return {
        'pitch':          {'substitution_prob': knobs['pp'], 'jump_std': knobs['pstd']},
        'velocity':       {'substitution_prob': knobs['vp'], 'jump_std': knobs['vstd']},
        'duration':       {'substitution_prob': knobs['dp'], 'jump_std': knobs['dstd']},
        'time_shift':     {'substitution_prob': knobs['tp'], 'jump_std': knobs['tstd']},
        'insertion_rate': knobs['i'],
        'deletion_rate':  knobs['d'],
    }


def _from_readable(cp) -> dict:
    return {
        'pp': cp['pitch']['substitution_prob'],      'pstd': cp['pitch']['jump_std'],
        'vp': cp['velocity']['substitution_prob'],   'vstd': cp['velocity']['jump_std'],
        'dp': cp['duration']['substitution_prob'],   'dstd': cp['duration']['jump_std'],
        'tp': cp['time_shift']['substitution_prob'], 'tstd': cp['time_shift']['jump_std'],
        'i':  cp['insertion_rate'],                  'd':  cp['deletion_rate'],
    }


def load_params_json(path) -> dict:
    """Read a knobs dict {pp,..,d} from a params .json. Accepts the scripts'
    'knobs_flat', a nested 'corruption_parameters', a bare readable dict, or a
    flat {pp:..} dict. Missing keys default to 0."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and 'knobs_flat' in data:
        src = data['knobs_flat']
    elif isinstance(data, dict) and 'corruption_parameters' in data:
        return {k: float(v) for k, v in _from_readable(data['corruption_parameters']).items()}
    elif isinstance(data, dict) and all(k in data for k in ('pitch', 'velocity', 'duration', 'time_shift')):
        return {k: float(v) for k, v in _from_readable(data).items()}
    else:
        src = data
    return {k: float(src.get(k, 0.0)) for k in KNOBS}


def save_params_json(knobs, path) -> str:
    data = {'knobs_flat': {k: float(knobs[k]) for k in KNOBS},
            'corruption_parameters': knobs_readable(knobs)}
    Path(path).write_text(json.dumps(data, indent=2))
    return str(path)


# ---------------------------------------------------------------------------
# command builders (shell out to the CLI scripts)
# ---------------------------------------------------------------------------
def _knob_args(knobs):
    args = []
    for k in KNOBS:
        args += [f"--{k}", repr_num(knobs[k])]
    return args


def repr_num(v) -> str:
    """Compact number for the command line: 0.5->'0.5', 2.0->'2'."""
    return f"{float(v):g}"


def corruption_cmd(python_exe, input_txt, out_dir, knobs, name=None, seed=None,
                   seq_len=None):
    cmd = [python_exe, os.path.join(_HERE, 'mistakeSimV2.py'),
           str(input_txt), str(out_dir)] + _knob_args(knobs)
    if name is not None:
        cmd += ['--name', name]
    if seed is not None:
        cmd += ['--seed', str(seed)]
    if seq_len is not None:
        cmd += ['--seq_len', str(seq_len)]
    return cmd


def prediction_cmd(python_exe, model, input_txt, out_dir, knobs, refining_steps=0,
                   mask_csv=None, name=None, model_size=None, temperature=0.0,
                   seed=None):
    cmd = [python_exe, os.path.join(_HERE, 'mistakeSimV2Predictions.py'),
           str(model), str(input_txt), str(out_dir)] + _knob_args(knobs)
    cmd += ['--refining_steps', str(int(refining_steps))]
    if mask_csv is not None:
        cmd += ['--prediction_mask', str(mask_csv)]
    if name is not None:
        cmd += ['--name', name]
    if model_size is not None:
        cmd += ['--model_size', model_size]
    if temperature:
        cmd += ['--temperature', repr_num(temperature)]
    if seed is not None:
        cmd += ['--seed', str(seed)]
    return cmd
