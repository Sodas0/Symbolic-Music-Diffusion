"""End-to-end qualitative pipeline for the MistakeSim-V2 corruptor + model.

Given a trained DIT checkpoint, one SME (Structured MIDI Encoding) .txt file, and
a set of MistakeSimCorruptionV2 corruption parameters, this produces a nested
folder of listenable artifacts so a single example can be inspected by ear:

    <output_dir>/
      original_<stem>/
        <stem>.txt   <stem>.mid   <stem>.wav          (the clean input)
        corrupted_<stem>_<params>/
          corrupted_<stem>_<params>.txt / .mid / .wav  (input after V2 corruption)
          corrupted_<stem>_<params>.meta.json          (exact corrupt tokens + t_vals)
          predicted_<stem>_<params>/                    (single-step restoration)
            predicted_<stem>_<params>.txt / .mid / .wav
          predicted_<stem>_a<N>_<params>/               (N-step ancestral restoration)
            predicted_<stem>_a<N>_<params>.txt / .mid / .wav

where <params> encodes every corruption knob:
    pp<..>_pstd<..>_vp<..>_vstd<..>_dp<..>_dstd<..>_tp<..>_tstd<..>_i<..>_d<..>

The ten knobs map onto the V2 t_val layout
    [p_pitch, p_vel, p_dur, p_shift, std_pitch, std_vel, std_dur, std_shift,
     insert, delete]
as: pp/pstd -> pitch prob/std, vp/vstd -> velocity, dp/dstd -> duration,
tp/tstd -> time_shift, i -> insertion rate, d -> deletion rate. `p*` knobs are
the per-category substitution probabilities (how often a note is changed) and
`*std` are the Gaussian jump widths in category-fraction units (how far).

Example usage:
    # Full run: render the clean input, corrupt it with the given knobs, and write
    # a single-step restoration. The checkpoint arg is a .pt OR a directory of them
    # (newest auto-picked); the two positionals are the SME .txt input and the
    # output root. Every corruption knob defaults to 0 (no corruption on that axis).
    python evaluate_pipeline.py \
        saved_models/tiny/MistakeSimCorruptionV2/ \
        data/aria-text/test/000002_0__seg0000.txt \
        pipeline_out/ \
        --tp 0.3 --tstd 0.1 --dp 0.2 --dstd 0.1 --i 0.1 --d 0.1 --seed 42

    # Add a 5-step ancestral restoration to that SAME corrupted sample WITHOUT
    # re-corrupting (input_txt / output_dir / knobs are not needed when resuming --
    # the exact corrupt tokens + t_vals are read back from the .meta.json sidecar):
    python evaluate_pipeline.py \
        saved_models/tiny/MistakeSimCorruptionV2/ \
        --resume_from pipeline_out/original_000002_0__seg0000/corrupted_000002_0__seg0000_pp0_pstd0_vp0_vstd0_dp0.2_dstd0.1_tp0.3_tstd0.1_i0.1_d0.1 \
        --a 5

The prediction supports two modes:
  * single-step (default): mirrors test.py's one-shot denoising exactly (same
    prediction_mask handling) -- "here is the corruption, here is the fix".
  * n-step ancestral (--a N): iterative denoising that conditions on t evenly
    spaced from the original corruption levels down toward 0 (every dimension
    annealed by the same fraction), predicting x0 and re-noising via the model's
    OWN V2 kernel between steps -- the generate.py ancestral sampler, but seeded
    from the real corrupted input at its true level. The predicted folder/file
    name gains an `_a<N>` tag right after the stem, so both modes can coexist
    under one corrupted folder.

To add another prediction to an already-corrupted example WITHOUT re-corrupting
(so a fresh random seed can't change the corruption), resume from the corrupted
sample:

    evaluate_pipeline.py <model> --resume_from <corrupted_dir> --a 5

--resume_from points at an existing corrupted directory (or its .txt/.meta.json).
The original + corruption stages are skipped: the exact corrupted tokens and the
t_vals are read back from the .meta.json sidecar written when the corruption was
first made (falling back to the rendered corrupted .txt + the knobs parsed from
the folder name if no sidecar exists), and the new prediction is written under
that same corrupted directory. input_txt / output_dir are not needed when
resuming.
"""

import argparse
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import dataclasses
import numpy as np
import torch

import model as model_lib
import tokenizer
import mistake_sim_corruptors as msc
from data import data_conversions


# The V2 t_val layout (10 dims). CLI knobs are collected in this order so the
# assembled tensor matches what MistakeSimCorruptionV2 expects.
#   dims 0-3: per-category substitution PROBABILITY (p_pitch..p_shift)
#   dims 4-7: per-category jump STD            (std_pitch..std_shift)
#   dims 8-9: global insertion / deletion rate
_TVAL_ORDER = ['pp', 'vp', 'dp', 'tp', 'pstd', 'vstd', 'dstd', 'tstd', 'i', 'd']

# Order the knobs appear in the folder-name suffix (prob+std grouped per category,
# then insert/delete), as specified by the pipeline's naming convention.
_SUFFIX_ORDER = ['pp', 'pstd', 'vp', 'vstd', 'dp', 'dstd', 'tp', 'tstd', 'i', 'd']

def _fmt(v: float) -> str:
    """Compact number for filenames: 0.5 -> '0.5', 2.0 -> '2', 0 -> '0'."""
    return f"{v:g}"


def _params_suffix(knobs: dict) -> str:
    return "_".join(f"{k}{_fmt(knobs[k])}" for k in _SUFFIX_ORDER)


def _resolve_checkpoint(model_path: Path) -> Path:
    """Accept either a .pt file or a directory of them (as in the test command,
    which passes .../MistakeSimCorruptionV2/). For a directory pick the most
    recently modified .pt so re-training just works without editing the call."""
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


def _load_input_ids(txt_path: Path, seq_len: int):
    """Read an SME .txt file -> (ids [1, seq_len] long, attn [1, seq_len] float).

    Right-pads with PAD (or truncates) to the model's context length. The four
    tokens per line come in a fixed pitch/vel/dur/shift order, so truncating to a
    multiple-of-4 length keeps note alignment."""
    tokens = txt_path.read_text().split()
    ids = tokenizer.encode(tokens)
    if len(ids) > seq_len:
        print(f">> Input has {len(ids)} tokens (> model length {seq_len}); truncating.")
        ids = ids[:seq_len]
    elif len(ids) < seq_len:
        ids = ids + [tokenizer.PAD_ID] * (seq_len - len(ids))
    ids_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    attn = torch.where(ids_t == tokenizer.PAD_ID, 0.0, 1.0)
    return ids_t, attn


def _build_tvals(knobs: dict, device) -> torch.Tensor:
    """Assemble the [1, 10] V2 t_val tensor from the CLI knobs."""
    vals = [float(knobs[k]) for k in _TVAL_ORDER]
    return torch.tensor(vals, dtype=torch.float32, device=device).unsqueeze(0)


@torch.no_grad()
def _predict_step(model, corrupt_ids, t_vals, attention_mask, prediction_mask, temperature):
    """One denoising pass, mirroring test.py's evaluate(): feed the corrupted
    sequence + the same per-token conditioning + prediction_mask, then read off
    per-position tokens. MASK tokens are forbidden (x0 is always a real token);
    <NUL> is allowed -- it is the model's legitimate 'this note should not exist'
    prediction for insertions. temperature 0 -> greedy argmax."""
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
def _predict_ancestral(model, corrupt_ids, t_vals, n_steps, temperature):
    """n-step ancestral denoising over the V2 kernel.

    Seeded from the real corrupted input (already at level `t_vals`), the
    conditioning t is annealed from `t_vals` toward 0 in `n_steps` evenly-spaced
    fractions -- every corruption dimension scaled by the same frac so they reach
    0 together. Each step predicts x0 (prediction_mask=None, like generate.py's
    ancestral path), strips the model's <NUL> insertion flags to satisfy the
    kernel's contiguous-note input contract (timing folded into the prior note),
    then re-noises that prediction down to the next lower level via the model's
    OWN forward kernel so the next input stays in-distribution. The final step
    emits the clean x0. n_steps=1 reduces exactly to a single-step prediction."""
    seq = corrupt_ids
    for step in range(n_steps):
        t_hi = t_vals * (1.0 - step / n_steps)                 # [1, 10] current level
        attn = (seq != tokenizer.PAD_ID).float()
        idx = _predict_step(model, seq, t_hi, attn, None, temperature)  # x0 prediction
        idx = msc.clean_insertions(idx, preserve_timing=True)  # NUL -> clean note tuples
        if step == n_steps - 1:
            seq = idx                                          # clean output
        else:
            t_lo = t_vals * (1.0 - (step + 1) / n_steps)       # next lower level
            attn2 = (idx != tokenizer.PAD_ID).float()
            seq = msc.MistakeSimCorruptionV2(idx, attn2, t_val=t_lo)[1]  # re-noise
    return seq


def _write_corrupt_meta(corrupted_dir: Path, corrupted_stem: str, stem: str,
                        knobs: dict, t_vals, corrupt_ids, prediction_mask) -> Path:
    """Save the exact corruption state needed to resume from this corrupted sample:
    the raw corrupt token ids (including the <NUL>/<EOS> markers the render drops),
    the abstention prediction_mask, and the 10-dim t_vals -- so a later
    --resume_from reproduces the model input bit-for-bit regardless of RNG seed."""
    meta = {
        'stem':            stem,
        'knobs':           {k: float(knobs[k]) for k in _TVAL_ORDER},
        't_vals':          t_vals.reshape(-1).tolist(),
        'seq_len':         int(corrupt_ids.shape[1]),
        'corrupt_ids':     corrupt_ids.reshape(-1).tolist(),
        'prediction_mask': (prediction_mask.reshape(-1).tolist()
                            if prediction_mask is not None else None),
    }
    path = corrupted_dir / f"{corrupted_stem}.meta.json"
    path.write_text(json.dumps(meta))
    return path


def _parse_knobs_from_name(name: str):
    """Recover the corruption knobs from a corrupted folder/file name
    (pp<..>_pstd<..>_...). Fallback for when no .meta.json sidecar exists.
    Returns a knobs dict, or None if any knob is missing."""
    knobs = {}
    for k in _TVAL_ORDER:
        m = re.search(rf'(?:^|_){re.escape(k)}(-?\d+(?:\.\d+)?)(?=_|$|\.)', name)
        if m is None:
            return None
        knobs[k] = float(m.group(1))
    return knobs


def _load_resume(resume_path: str, seq_len: int, device):
    """Resolve --resume_from into
    (corrupted_dir, stem, knobs, t_vals, corrupt_ids, prediction_mask).

    Accepts the corrupted directory, its .meta.json, or its rendered .txt. Prefers
    the exact .meta.json sidecar; otherwise falls back to the rendered corrupted
    .txt (re-encoded) plus knobs parsed from the folder name. Because the render
    now keeps <NUL> markers (vec_to_structured_text(include_nul=True)), the
    fallback recovers the deletion NULs too; only the abstention prediction_mask
    (never written to the .txt) is still unavailable without the sidecar."""
    p = Path(resume_path)
    if not p.exists():
        raise SystemExit(f">> --resume_from path not found: {p}")

    if p.is_dir():
        corrupted_dir = p
    else:
        corrupted_dir = p.parent

    # locate a meta.json: the one paired with p if p names it, else any in the dir
    if p.is_file() and p.name.endswith(".meta.json"):
        meta_path = p
    else:
        metas = sorted(corrupted_dir.glob("*.meta.json"))
        meta_path = metas[0] if metas else None

    if meta_path is not None:
        meta = json.loads(meta_path.read_text())
        stem = meta['stem']
        knobs = meta['knobs']
        t_vals = torch.tensor(meta['t_vals'], dtype=torch.float32, device=device).reshape(1, -1)
        corrupt_ids = torch.tensor(meta['corrupt_ids'], dtype=torch.long, device=device).reshape(1, -1)
        pm = meta.get('prediction_mask')
        prediction_mask = (torch.tensor(pm, dtype=torch.long, device=device).reshape(1, -1)
                           if pm is not None else None)
        print(f">> Resume: exact corrupted sequence + t_vals from {meta_path.name}")
        return corrupted_dir, stem, knobs, t_vals, corrupt_ids, prediction_mask

    # --- fallback: no sidecar. Parse knobs from the dir name; re-encode the render.
    knobs = _parse_knobs_from_name(corrupted_dir.name)
    if knobs is None:
        raise SystemExit(
            f">> No .meta.json in {corrupted_dir} and could not parse corruption "
            f"knobs from its name. Re-generate the corrupted sample with the current "
            f"script (it writes a .meta.json now).")
    suffix = _params_suffix(knobs)
    name = corrupted_dir.name
    if name.startswith("corrupted_") and name.endswith("_" + suffix):
        stem = name[len("corrupted_"):-(len(suffix) + 1)]
    else:
        stem = name
    if p.is_file() and p.suffix == ".txt":
        ctxt = p
    else:
        rendered = [t for t in corrupted_dir.glob("corrupted_*.txt")]
        if not rendered:
            raise SystemExit(f">> No corrupted_*.txt to resume from in {corrupted_dir}.")
        ctxt = rendered[0]
    corrupt_ids, _ = _load_input_ids(ctxt, seq_len)
    corrupt_ids = corrupt_ids.to(device)
    t_vals = _build_tvals(knobs, device)
    print(f">> Resume: no .meta.json -- using rendered {ctxt.name} + knobs from the "
          f"folder name. <NUL> deletion markers are recovered from the render; the "
          f"abstention prediction_mask is not (regenerate with a sidecar for that).")
    return corrupted_dir, stem, knobs, t_vals, corrupt_ids, None


def _render(seq, out_dir: Path, stem: str, program: int, sample_rate: int, sf2,
            compact: bool):
    """Write <stem>.txt/.mid/.wav for a token-id sequence `seq` ([1, S] / [S])
    into out_dir.

    The .txt is the FAITHFUL rendering (vec_to_structured_text(include_nul=True)):
    every <NUL> deletion / insertion marker is kept, so the text round-trips back
    to the exact ids via tokenizer.encode -- this is what --resume_from re-reads,
    and it fixes the old lossy render that silently dropped deleted notes.

    The .mid/.wav are rendered from a MIDI-safe line list. By default (compact)
    that is the folded rendering (include_nul=False): each deleted note's time is
    preserved in the previous note. Under --no_compact_nul (compact=False) the
    faithful include_nul=True lines are rendered instead, whose <NUL> notes
    structured_lines_to_midi skips -- deletions become shortened time, matching
    the legacy no-compact render."""
    out_dir.mkdir(parents=True, exist_ok=True)
    txt = out_dir / f"{stem}.txt"
    mid = out_dir / f"{stem}.mid"
    wav = out_dir / f"{stem}.wav"

    txt_lines = data_conversions.vec_to_structured_text(seq, include_nul=True)
    midi_lines = data_conversions.vec_to_structured_text(seq, include_nul=not compact)

    txt.write_text(("\n".join(txt_lines) + "\n") if txt_lines else "")
    data_conversions.structured_lines_to_midi(midi_lines, str(mid), program=program)
    data_conversions.midi_to_wav(str(mid), str(wav), sample_rate=sample_rate, sf2_path=sf2)
    n_nul = sum(1 for l in txt_lines if l.startswith(tokenizer.MISTAKE_TOKEN))
    print(f">> wrote {txt.name}, {mid.name}, {wav.name}  "
          f"({len(txt_lines)} notes, {n_nul} <NUL>; {len(midi_lines)} rendered)  in {out_dir}")
    return txt, mid, wav


def main() -> None:
    p = argparse.ArgumentParser(
        description="Original -> V2-corrupted -> model-predicted MIDI/WAV pipeline "
                    "for a single SME .txt file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('model', type=str,
                   help="Path to a .pt checkpoint, or a directory of them "
                        "(newest is used).")
    p.add_argument('input_txt', type=str, nargs='?', default=None,
                   help="Path to an SME .txt file. Required unless --resume_from.")
    p.add_argument('output_dir', type=str, nargs='?', default=None,
                   help="Directory to write artifacts into. Required unless "
                        "--resume_from (which writes under the corrupted dir).")

    # Corruption knobs (all default 0 = no corruption on that axis).
    g = p.add_argument_group('MistakeSimCorruptionV2 corruption parameters (0..1)')
    g.add_argument('--pp',   type=float, default=0.0, help="pitch substitution probability")
    g.add_argument('--pstd', type=float, default=0.0, help="pitch jump std (fraction of range)")
    g.add_argument('--vp',   type=float, default=0.0, help="velocity substitution probability")
    g.add_argument('--vstd', type=float, default=0.0, help="velocity jump std (fraction of range)")
    g.add_argument('--dp',   type=float, default=0.0, help="duration substitution probability")
    g.add_argument('--dstd', type=float, default=0.0, help="duration jump std (fraction of range)")
    g.add_argument('--tp',   type=float, default=0.0, help="time_shift substitution probability")
    g.add_argument('--tstd', type=float, default=0.0, help="time_shift jump std (fraction of range)")
    g.add_argument('--i',    type=float, default=0.0, help="insertion rate")
    g.add_argument('--d',    type=float, default=0.0, help="deletion rate")

    p.add_argument('--model_size', type=str, default=None,
                   choices=list(model_lib.PRESETS.keys()),
                   help="DIT preset. Default: auto-detected from the checkpoint path "
                        "(saved_models/<size>/<corruptor>/...), else 'tiny'.")
    p.add_argument('--a', type=int, default=0, metavar='N',
                   help="Use N-step ancestral sampling for the prediction instead of "
                        "a single denoising step. Conditioning t is annealed from the "
                        "given corruption levels down toward 0 in N even steps, "
                        "re-noising via the model's own V2 kernel between steps. The "
                        "predicted folder/file gains an `_a<N>` tag. 0 (default) = "
                        "single-step.")
    p.add_argument('--resume_from', type=str, default=None, metavar='PATH',
                   help="Resume from an already-corrupted sample instead of "
                        "re-corrupting: PATH is an existing corrupted directory (or "
                        "its .meta.json / .txt). The original + corruption stages are "
                        "skipped and the exact saved corrupted tokens + t_vals are "
                        "reused, so a different RNG seed cannot change the corruption. "
                        "The new prediction is written under that corrupted directory. "
                        "input_txt / output_dir and the corruption knobs are ignored.")
    p.add_argument('--temperature', type=float, default=0.0,
                   help="Prediction softmax temperature; 0 = greedy argmax.")
    p.add_argument('--seed', type=int, default=None,
                   help="Optional RNG seed so the (random) corruption is reproducible.")
    p.add_argument('--no_compact_nul', action='store_true',
                   help="Affects the MIDI/WAV render only: do NOT fold deleted "
                        "notes' time into the previous note before rendering (the "
                        "<NUL> notes are just skipped, so the audio shortens). The "
                        ".txt always keeps every <NUL> marker either way. Off by "
                        "default (default folds, preserving total timing).")
    p.add_argument('--no_prediction_mask', action='store_true',
                   help="Do not pass the corruptor's prediction_mask to the model "
                        "(by default it is passed, matching training/eval, so inserted "
                        "velocity/duration slots are copied through).")
    p.add_argument('--program', type=int, default=0,
                   help="General MIDI program (instrument) for rendering.")
    p.add_argument('--sample_rate', type=int, default=44100)
    p.add_argument('--sf2', type=str, default=None,
                   help="SoundFont (.sf2) for WAV rendering; default auto-detects a "
                        "system GM SoundFont, else falls back to sine synthesis.")
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    ckpt = _resolve_checkpoint(Path(args.model))
    corruption_label = ckpt.parent.name
    if not corruption_label.startswith("MistakeSimCorruptionV2"):
        print(f">> WARNING: checkpoint dir '{corruption_label}' is not a "
              f"MistakeSimCorruptionV2 model; this pipeline builds a 10-dim V2 t_val "
              f"and will likely mismatch the model's conditioning width.")

    # Model size: auto-detect from saved_models/<size>/<corruptor>/<ckpt> unless given.
    if args.model_size is not None:
        model_size = args.model_size
    else:
        cand = ckpt.parent.parent.name
        model_size = cand if cand in model_lib.PRESETS else 'tiny'
        print(f">> Model size: {model_size} "
              f"({'from path' if cand in model_lib.PRESETS else 'default; path gave ' + cand!r})")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Device: {device}")

    # V2 conditioning width: (cond_groups, cond_global) = (2, 2) -> 2*4 + 2 = 10 dims.
    cond_groups, cond_global = msc.MistakeSimCorruptionV2.corruption_dimensions
    cfg = dataclasses.replace(model_lib.PRESETS[model_size],
                              cond_groups=cond_groups, cond_global=cond_global)
    model = model_lib.DIT(SimpleNamespace(model=cfg), tokenizer.VOCAB_SIZE)
    model.load_state_dict(torch.load(str(ckpt), map_location=device))
    model = model.to(device).eval()
    seq_len = cfg.length
    print(f">> Loaded checkpoint: {ckpt}  |  seq_len={seq_len}")

    compact = not args.no_compact_nul

    if args.resume_from:
        # ---- resume: reuse an existing corrupted sample, skip original+corrupt ----
        corrupted_dir, stem, knobs, t_vals, corrupt_ids, prediction_mask = _load_resume(
            args.resume_from, seq_len, device)
        suffix = _params_suffix(knobs)
        attention_mask = torch.where(corrupt_ids == tokenizer.PAD_ID, 0.0, 1.0)
        print(f">> Resume corruption params: {suffix}")
        print(f">> Writing prediction under: {corrupted_dir}")
    else:
        # ---- full run: original + corruption (+ meta sidecar) --------------
        if args.input_txt is None or args.output_dir is None:
            p.error("input_txt and output_dir are required unless --resume_from is given.")
        knobs = {k: getattr(args, k) for k in _TVAL_ORDER}
        suffix = _params_suffix(knobs)
        print(f">> Corruption params: {suffix}")

        input_txt = Path(args.input_txt)
        stem = input_txt.stem
        output_root = Path(args.output_dir)

        # original
        original_dir = output_root / f"original_{stem}"
        original_dir.mkdir(parents=True, exist_ok=True)
        orig_txt = original_dir / f"{stem}.txt"
        shutil.copyfile(input_txt, orig_txt)
        orig_mid = original_dir / f"{stem}.mid"
        orig_wav = original_dir / f"{stem}.wav"
        data_conversions.structured_text_to_midi(str(orig_txt), str(orig_mid), program=args.program)
        data_conversions.midi_to_wav(str(orig_mid), str(orig_wav),
                                     sample_rate=args.sample_rate, sf2_path=args.sf2)
        print(f">> original: wrote {orig_txt.name}, {orig_mid.name}, {orig_wav.name} in {original_dir}")

        # corruption
        ids, attn = _load_input_ids(input_txt, seq_len)
        ids, attn = ids.to(device), attn.to(device)
        target_ids, corrupt_ids, prediction_mask, t_vals = msc.MistakeSimCorruptionV2(
            ids, attn, t_val=_build_tvals(knobs, device))
        # Attention over the corruptor's (possibly restructured) target: only PAD is
        # masked out, exactly as the dataloader/eval do.
        attention_mask = torch.where(target_ids == tokenizer.PAD_ID, 0.0, 1.0)

        corrupted_dir = original_dir / f"corrupted_{stem}_{suffix}"
        corrupted_stem = f"corrupted_{stem}_{suffix}"
        _render(corrupt_ids, corrupted_dir, corrupted_stem,
                args.program, args.sample_rate, args.sf2, compact)
        # sidecar so future --resume_from reuses this exact corruption (seed-free)
        meta_path = _write_corrupt_meta(corrupted_dir, corrupted_stem, stem, knobs,
                                        t_vals, corrupt_ids, prediction_mask)
        print(f">> corrupted: wrote {meta_path.name} (resume sidecar)")

    # ---- predict (shared by full-run and resume) --------------------------
    # Ancestral (--a N) tags the predicted folder `_a<N>` right after the stem so
    # it coexists with the single-step prediction under the same corrupted folder.
    use_ancestral = args.a >= 1
    tag = f"_a{args.a}" if use_ancestral else ""
    predicted_stem = f"predicted_{stem}{tag}_{suffix}"
    predicted_dir = corrupted_dir / predicted_stem
    if use_ancestral:
        print(f">> prediction method: {args.a}-step ancestral")
        preds = _predict_ancestral(model, corrupt_ids, t_vals, args.a, args.temperature)
    else:
        print(">> prediction method: single-step")
        pred_mask = None if args.no_prediction_mask else prediction_mask
        preds = _predict_step(model, corrupt_ids, t_vals, attention_mask,
                              pred_mask, args.temperature)
    _render(preds, predicted_dir, predicted_stem,
            args.program, args.sample_rate, args.sf2, compact)

    print(f"\n>> Done. Prediction written to {predicted_dir}")


if __name__ == '__main__':
    main()
