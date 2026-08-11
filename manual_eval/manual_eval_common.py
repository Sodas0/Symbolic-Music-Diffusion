"""Shared helpers for the manual-eval CLI scripts (mistakeSimV2.py and
mistakeSimV2Predictions.py).

These two scripts back a GUI that calls them over the command line, so the
common plumbing lives here in one place: locating the repo modules regardless
of the working directory, loading a MIDI *or* SME (Structured MIDI Encoding)
text file into token ids, building the 10-dim MistakeSim-V2 conditioning
tensor from the CLI knobs, rendering token ids back out to .txt/.mid/.wav, and
the single-step / ancestral denoising passes (lifted from evaluate_pipeline.py
so both tools behave identically to the established pipeline).

The V2 conditioning layout is 10 values:
    [p_pitch, p_vel, p_dur, p_shift,          # dims 0-3: substitution PROBABILITY per category
     std_pitch, std_vel, std_dur, std_shift,  # dims 4-7: substitution jump STD per category
     insert, delete]                          # dims 8-9: global insertion / deletion rate
matching MistakeSimCorruptionV2 and model.py's (cond_groups=2, cond_global=2)
split. The CLI exposes them as: pp/pstd (pitch), vp/vstd (velocity),
dp/dstd (duration), tp/tstd (time_shift), i (insert), d (delete).
"""

from __future__ import annotations

import os
import sys
import tempfile
import dataclasses
from pathlib import Path
from types import SimpleNamespace

# --- make the repo-root modules importable no matter where we're launched from.
# When run as `python manual_eval/<script>.py` the script's own dir is sys.path[0]
# (so this module imports), but the repo root is not -- add it so `tokenizer`,
# `model`, `mistake_sim_corruptors`, and the `data` package resolve.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import model as model_lib
import tokenizer
import mistake_sim_corruptors as msc
from data import data_conversions

# Re-export so the entry scripts can call C.MistakeSimCorruptionV2 directly.
MistakeSimCorruptionV2 = msc.MistakeSimCorruptionV2


# ---------------------------------------------------------------------------
# Corruption knobs (the 10 V2 conditioning dims)
# ---------------------------------------------------------------------------
# Order the CLI knobs are assembled into the [1, 10] t_val tensor -- must match
# MistakeSimCorruptionV2's layout (probs, then stds, then insert/delete).
TVAL_ORDER = ['pp', 'vp', 'dp', 'tp', 'pstd', 'vstd', 'dstd', 'tstd', 'i', 'd']

# The human-readable V2 dim names, in TVAL_ORDER, for manifests / help text.
TVAL_LAYOUT = ['p_pitch', 'p_vel', 'p_dur', 'p_shift',
               'std_pitch', 'std_vel', 'std_dur', 'std_shift',
               'insert', 'delete']

# (flag, default, help) for each knob, grouped prob+std per category then globals.
_KNOB_SPECS = [
    ('pp',   'pitch substitution probability (how often a pitch is changed)'),
    ('pstd', 'pitch jump std, as a fraction of the pitch range (how far it moves)'),
    ('vp',   'velocity substitution probability'),
    ('vstd', 'velocity jump std (fraction of range)'),
    ('dp',   'duration substitution probability'),
    ('dstd', 'duration jump std (fraction of range)'),
    ('tp',   'time_shift substitution probability'),
    ('tstd', 'time_shift jump std (fraction of range)'),
    ('i',    'insertion rate (extra "mistake" notes added, relative to note count)'),
    ('d',    'deletion rate (notes dropped, relative to note count)'),
]


def add_corruption_knob_args(parser) -> None:
    """Register the 10 MistakeSim-V2 corruption knobs on an argparse parser.

    Every knob defaults to 0.0 (= no corruption / no conditioning on that axis),
    so an all-defaults call is a clean pass-through."""
    g = parser.add_argument_group('MistakeSimCorruptionV2 parameters (each 0..1, default 0)')
    for flag, helptext in _KNOB_SPECS:
        g.add_argument(f'--{flag}', type=float, default=0.0, help=helptext)


def knobs_from_args(args) -> dict:
    """Pull the 10 knob values off a parsed argparse namespace into a dict."""
    return {k: float(getattr(args, k)) for k in TVAL_ORDER}


def build_tvals(knobs: dict, device) -> torch.Tensor:
    """Assemble the [1, 10] V2 conditioning tensor from a knobs dict."""
    vals = [float(knobs[k]) for k in TVAL_ORDER]
    return torch.tensor(vals, dtype=torch.float32, device=device).unsqueeze(0)


def knobs_readable(knobs: dict) -> dict:
    """Group the flat knobs into a human-friendly nested dict for the manifest."""
    return {
        'pitch':          {'substitution_prob': knobs['pp'], 'jump_std': knobs['pstd']},
        'velocity':       {'substitution_prob': knobs['vp'], 'jump_std': knobs['vstd']},
        'duration':       {'substitution_prob': knobs['dp'], 'jump_std': knobs['dstd']},
        'time_shift':     {'substitution_prob': knobs['tp'], 'jump_std': knobs['tstd']},
        'insertion_rate': knobs['i'],
        'deletion_rate':  knobs['d'],
    }


# ---------------------------------------------------------------------------
# I/O: seeding, input loading (MIDI or SME text), rendering out
# ---------------------------------------------------------------------------
def seed_everything(seed) -> None:
    """Seed torch / numpy so the (random) corruption is reproducible. No-op if
    seed is None."""
    if seed is None:
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _input_to_tokens(input_path: Path) -> list:
    """Read a MIDI (.mid/.midi) or SME (.txt) file into a flat list of string
    tokens. MIDI is transcoded through data_conversions.midi_to_structured_text
    (via a temp .txt) so both paths land on the same tokenization."""
    suffix = input_path.suffix.lower()
    if suffix in ('.mid', '.midi'):
        fd, tmp = tempfile.mkstemp(suffix='.txt')
        os.close(fd)
        try:
            data_conversions.midi_to_structured_text(str(input_path), tmp)
            tokens = Path(tmp).read_text().split()
        finally:
            os.unlink(tmp)
        return tokens
    if suffix == '.txt':
        return input_path.read_text().split()
    raise SystemExit(f">> Unsupported input '{input_path}': expected a .mid/.midi "
                     f"or .txt (SME) file.")


def load_input_ids(input_path: Path, seq_len: int, device):
    """Load a MIDI or SME .txt file -> (ids [1, seq_len] long, attn [1, seq_len] float).

    Right-pads with PAD (or truncates) to `seq_len`. Notes are four tokens each
    (pitch/vel/dur/shift) so keeping seq_len a multiple of 4 preserves note
    alignment -- required by the V2 corruptor, which rebuilds note tuples."""
    tokens = _input_to_tokens(Path(input_path))
    ids = tokenizer.encode(tokens)
    if len(ids) > seq_len:
        print(f">> Input has {len(ids)} tokens (> length {seq_len}); truncating.")
        ids = ids[:seq_len]
    elif len(ids) < seq_len:
        ids = ids + [tokenizer.PAD_ID] * (seq_len - len(ids))
    ids_t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    attn = torch.where(ids_t == tokenizer.PAD_ID, 0.0, 1.0)
    return ids_t, attn


def load_prediction_mask_csv(csv_path, seq_len: int, device):
    """Read a per-note prediction mask from a CSV -> [1, seq_len] long tensor.

    The CSV is a (seq_len // 4) x 4 matrix: one row per note, columns in the
    fixed [pitch, velocity, duration, time_shift] order. Each cell is the
    prediction-mask VALUE for that (note, attribute) slot, using the model's
    convention:

        1  -> the model may PREDICT (change) this slot   (the default)
        0  -> the slot is LOCKED: the model is forced to copy the input token
              through unchanged (model.py hard-sets its logits to the input)

    So put 0 on any attribute of any note you want to hold fixed. The rows are
    flattened row-major into the 1024-slot sequence ([note0 pitch, vel, dur,
    shift, note1 ...]). A CSV shorter than seq_len//4 rows is padded with 1s
    (predict) for the trailing PAD notes; more rows than the model holds is an
    error."""
    import csv as _csv
    rows = []
    with open(csv_path, newline='') as f:
        for raw in _csv.reader(f):
            cells = [c.strip() for c in raw if c.strip() != '']
            if not cells:
                continue                                    # skip blank lines
            rows.append([int(round(float(x))) for x in cells])

    n_notes = seq_len // 4
    widths = {len(r) for r in rows}
    if widths - {4}:
        raise SystemExit(f">> prediction-mask CSV must have 4 columns per row "
                         f"(pitch,velocity,duration,time_shift); got row widths {sorted(widths)}.")
    if len(rows) > n_notes:
        raise SystemExit(f">> prediction-mask CSV has {len(rows)} note rows but the "
                         f"model holds {n_notes} notes (seq_len {seq_len}).")
    if len(rows) < n_notes:
        print(f">> prediction-mask CSV has {len(rows)} rows; padding to {n_notes} "
              f"notes with 1 (predict).")
        rows = rows + [[1, 1, 1, 1]] * (n_notes - len(rows))

    mat = torch.tensor(rows, dtype=torch.long, device=device)       # [n_notes, 4]
    n_locked = int((mat == 0).sum())
    print(f">> prediction mask: {n_locked} locked slot(s) (copy-through) out of {mat.numel()}.")
    return mat.reshape(1, -1).contiguous()                          # [1, seq_len]


def render(seq, out_dir: Path, basename: str, program: int, sample_rate: int,
           sf2, compact: bool) -> dict:
    """Write <basename>.txt/.mid/.wav for a token-id sequence into out_dir.

    The .txt is the FAITHFUL render (vec_to_structured_text(include_nul=True)):
    every <NUL> deletion/insertion marker is kept, so it round-trips back to the
    exact ids through tokenizer.encode (this is what the prediction script can
    re-load as input). The .mid/.wav are rendered from a MIDI-safe line list:
    by default (compact) each deleted note's time is folded into the previous
    note (include_nul=False); under compact=False the <NUL> notes are simply
    skipped so the audio shortens. Returns a dict of the written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = seq.detach().cpu() if hasattr(seq, 'detach') else seq
    txt = out_dir / f"{basename}.txt"
    mid = out_dir / f"{basename}.mid"
    wav = out_dir / f"{basename}.wav"

    txt_lines = data_conversions.vec_to_structured_text(seq, include_nul=True)
    midi_lines = data_conversions.vec_to_structured_text(seq, include_nul=not compact)

    txt.write_text(("\n".join(txt_lines) + "\n") if txt_lines else "")
    data_conversions.structured_lines_to_midi(midi_lines, str(mid), program=program)
    data_conversions.midi_to_wav(str(mid), str(wav), sample_rate=sample_rate, sf2_path=sf2)

    n_nul = sum(1 for l in txt_lines if l.startswith(tokenizer.MISTAKE_TOKEN))
    print(f">> wrote {txt.name}, {mid.name}, {wav.name}  "
          f"({len(txt_lines)} notes, {n_nul} <NUL>; {len(midi_lines)} rendered)  in {out_dir}")
    return {'txt': str(txt), 'mid': str(mid), 'wav': str(wav),
            'notes': len(txt_lines), 'nul_notes': n_nul}


# ---------------------------------------------------------------------------
# Model loading + denoising passes (prediction script only)
# ---------------------------------------------------------------------------
def resolve_checkpoint(model_path: Path) -> Path:
    """Accept either a .pt file or a directory of them (newest picked), matching
    evaluate_pipeline / the test runner so re-training just works."""
    if model_path.is_dir():
        pts = sorted(model_path.glob("*.pt"), key=lambda p: p.stat().st_mtime)
        if not pts:
            raise SystemExit(f">> No .pt checkpoint found in directory {model_path}")
        chosen = pts[-1]
        if len(pts) > 1:
            print(f">> {len(pts)} checkpoints in {model_path}; using newest: {chosen.name}")
        return chosen
    if not model_path.is_file():
        raise SystemExit(f">> Checkpoint not found: {model_path}")
    return model_path


def load_model(model_path, model_size, device):
    """Build a V2 DIT and load a checkpoint. `model_size` overrides the preset
    auto-detected from the saved_models/<size>/<corruptor>/<ckpt> path.

    Returns (model, seq_len, info_dict). The conditioning width is fixed by
    MistakeSimCorruptionV2.corruption_dimensions = (2, 2) -> 10 dims."""
    ckpt = resolve_checkpoint(Path(model_path))
    corruption_label = ckpt.parent.name
    if not corruption_label.startswith("MistakeSimCorruptionV2"):
        print(f">> WARNING: checkpoint dir '{corruption_label}' is not a "
              f"MistakeSimCorruptionV2 model; this tool builds a 10-dim V2 "
              f"conditioning vector and will likely mismatch the model.")

    if model_size is None:
        cand = ckpt.parent.parent.name
        model_size = cand if cand in model_lib.PRESETS else 'tiny'
        print(f">> Model size: {model_size} "
              f"({'from path' if cand in model_lib.PRESETS else 'default; path gave ' + repr(cand)})")

    cond_groups, cond_global = msc.MistakeSimCorruptionV2.corruption_dimensions
    cfg = dataclasses.replace(model_lib.PRESETS[model_size],
                              cond_groups=cond_groups, cond_global=cond_global)
    model = model_lib.DIT(SimpleNamespace(model=cfg), tokenizer.VOCAB_SIZE)
    model.load_state_dict(torch.load(str(ckpt), map_location=device))
    model = model.to(device).eval()
    print(f">> Loaded checkpoint: {ckpt}  |  seq_len={cfg.length}")
    info = {'checkpoint': str(ckpt), 'model_size': model_size,
            'corruptor_label': corruption_label, 'seq_len': int(cfg.length)}
    return model, cfg.length, info


@torch.no_grad()
def predict_step(model, corrupt_ids, t_vals, attention_mask, prediction_mask, temperature):
    """One denoising pass, mirroring test.py / evaluate_pipeline: feed the
    (corrupted) sequence + the same per-token conditioning + prediction_mask,
    then read off per-position tokens. MASK tokens are forbidden (x0 is always a
    real token); <NUL> is allowed -- it is the model's legitimate 'this note
    should not exist' prediction. temperature 0 -> greedy argmax."""
    logits = model(indices=corrupt_ids, sigma=t_vals,
                   attention_mask=attention_mask, prediction_mask=prediction_mask)
    if tokenizer.MASK_IDs:
        logits[..., tokenizer.MASK_IDs] = float('-inf')
    if temperature and temperature > 0:
        B, S, V = logits.shape
        probs = torch.softmax(logits / temperature, dim=-1)
        idx = torch.multinomial(probs.reshape(-1, V), 1).reshape(B, S)
    else:
        idx = logits.argmax(dim=-1)
    return idx


@torch.no_grad()
def predict(model, ids, t_vals, attention_mask, prediction_mask, refining_steps, temperature):
    """Denoise `ids` with `refining_steps` refinement passes.

    refining_steps=0 (the default) is a single DIRECT prediction at level
    `t_vals`. Each additional refining step re-runs the model on its PREVIOUS
    prediction at a lower conditioning level: with R refining steps there are
    R+1 model passes, and at pass k (0..R) the conditioning is
    `t_vals * (1 - k/(R+1))`, decrementing from the full input level toward 0.
    There is NO re-corruption between passes.

    The same `prediction_mask` (locked / copy-through slots) and `attention_mask`
    are used at every pass, and NULs pass through unchanged at every pass (so a
    direct prediction and a refined one treat insertions/deletions identically)."""
    n_passes = max(0, int(refining_steps)) + 1
    seq = ids
    for k in range(n_passes):
        level = t_vals * (1.0 - k / n_passes)                   # [1, 10] decremented level
        seq = predict_step(model, seq, level, attention_mask, prediction_mask, temperature)
    return seq


def pick_device(prefer_cuda: bool = True) -> torch.device:
    dev = torch.device('cuda' if (prefer_cuda and torch.cuda.is_available()) else 'cpu')
    return dev
