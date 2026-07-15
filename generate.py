"""Minimal generation pipeline for the Symbolic Music Diffusion model.

Generates sequences by running the trained DIT as a reverse-diffusion
(denoising) sampler:

  1. Build fully-corrupted starting sequences — either random in-category
     tokens ('random') or per-position category mask tokens ('masked').
  2. Feed them to the model with the appropriate attention / prediction mask.
  3. Iteratively denoise for `--steps` steps, lowering the conditioned t toward
     0. Three sampler strategies are available:
       - 'confidence': absorbing-state reveal. Commit the most-confident
         not-yet-revealed positions each step and freeze them (prediction_mask
         shrinks over time). Natural match for masking-trained models.
       - 'resample':   full re-prediction. Re-predict every position each step
         and accept all of them; t conditioning drives convergence.
       - 'ancestral':  start from the kernel's OWN prior (the uniform prior for
         the dense/uniform kernels; the all-MASK prior for the masking kernel),
         predict x0, then RE-NOISE that prediction to the next lower level via
         the model's OWN forward kernel (keeps every input in-distribution). The
         kernel + its schedule (D3PM `match`, dense `variant`) are auto-detected
         from the checkpoint path; works for the gaussian corruptors (D3PM,
         DiscreteGaussian, dense D1/D2), Uniform, Masking, and MistakeSim (which
         re-noises by inserting/deleting whole mistake notes + substitutions;
         each x0 prediction is first compacted by removing NUL-pitch notes,
         and the model conditions on 6 t dims instead of 4). For the masking
         kernel the per-step prediction is restricted to currently-MASK positions
         (copy-through the rest), matching how the model was trained; the re-noise
         re-masks a fresh random fraction (a ReMDM-style remasking process), which
         is the source of sample diversity from the deterministic all-MASK seed.
         This is the DEFAULT for every model, so all models share one sampling
         protocol for cross-method comparability. The masking model can also use
         'confidence' (MaskGIT-style reveal) via --sampler as a robustness ablation.
  4. Decode and save each sequence, mirroring the model directory layout:
     data/model_generated/<size>/<corruption_type>/<checkpoint_stem>/<random_name>.txt

Note on terminology: this is the *reverse* diffusion process. The forward
process is the corruption applied by corruptors.py / gaussian_corruptors.py.
"""

import argparse
import dataclasses
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch

import corruptors
import gaussian_corruptors as gc
import mistake_sim_corruptors as msc
import model as model_lib
import tokenizer


# Per-category id ranges (inclusive), excluding each category's MASK token.
# Order matches the repeating tuplet layout: pitch, velocity, duration, time_shift.
_CAT_LO = [
    tokenizer.PITCH_IDS_START      + 1,
    tokenizer.VELOCITY_IDS_START   + 1,
    tokenizer.DURATION_IDS_START   + 1,
    tokenizer.TIME_SHIFT_IDS_START + 1,
]
_CAT_HI = [
    tokenizer.VELOCITY_IDS_START   - 1,
    tokenizer.DURATION_IDS_START   - 1,
    tokenizer.TIME_SHIFT_IDS_START - 1,
    tokenizer.VOCAB_SIZE           - 1,
]
# Per-category mask token ids, same order. (tokenizer.MASK_IDs is built in this
# order too: pitch, velocity, duration, time_shift.)
_CAT_MASK = list(tokenizer.MASK_IDs)

# Manual --corruptor override: maps the flag's input text to the corruption
# label that _detect_kernel (and the masking check) understand -- normally that
# label is read from the checkpoint's parent directory name. Passing --corruptor
# forces which forward kernel re-noises during sampling, regardless of where the
# checkpoint actually lives. Keys are the accepted --corruptor values.
_CORRUPTOR_OVERRIDES = {
    "uniform":      "UniformCorruption",
    "masking":      "MaskingCorruption",
    "d3pm":         "D3PMGaussianCorruption",
    "d3pm_mask":    "D3PMGaussianCorruption_mask",
    "d3pm_uniform": "D3PMGaussianCorruption_uniform",
    "d1":           "GaussianCorruptionDenseBase_D1",
    "d2_mask":      "GaussianCorruptionDenseBase_D2_mask",
    "d2_uniform":   "GaussianCorruptionDenseBase_D2_uniform",
    "og":                  "OGDiscreteGaussianCorruption",
    "mistake_sim":         "MistakeSimCorruptionV1",
    "mistake_sim_mask":    "MistakeSimCorruptionV1_mask",
    "mistake_sim_uniform": "MistakeSimCorruptionV1_uniform",
}


def _compact_nul_notes(seq: torch.Tensor) -> torch.Tensor:
    """Remove NUL-pitch notes from note-aligned sequences, left-shifting the
    survivors and PAD-filling the freed tail.

    The mistake-sim model marks "this note should not exist" by predicting NUL
    at the pitch slot. The mistake corruptor (used as the ancestral re-noise
    kernel) requires clean input -- contiguous real-note tuples followed only by
    PAD -- so every x0 prediction is compacted before re-noising, and the final
    prediction is compacted before saving.
    """
    B, S = seq.shape
    pitch = seq[:, 0::4]                                          # [B, S/4] each slot's pitch token
    keep = (pitch != tokenizer.MISTAKE_ID) & (pitch != tokenizer.PAD_ID)
    dest = keep.long().cumsum(1) - 1                              # kept slot k moves to slot dest[k]
    out = torch.full_like(seq, tokenizer.PAD_ID)
    b_idx, s_idx = keep.nonzero(as_tuple=True)
    d = dest[b_idx, s_idx]
    for off in range(4):
        out[b_idx, 4 * d + off] = seq[b_idx, 4 * s_idx + off]
    return out


def sample_tokens(logits: torch.Tensor, temperature: float):
    """Pick a token per position from masked logits.

    logits: [B, S, V], with disallowed (wrong-category / copy-through) entries
            already set to -inf by the model.
    temperature: 0 → greedy argmax; >0 → sample from softmax(logits / T).

    Returns (idx [B, S] long, conf [B, S] float), where conf is the chosen
    token's probability under the untempered softmax — a stable "model
    confidence" used to rank reveals in the confidence sampler.
    """
    # x0 is always a real data token, never a per-category MASK token -- forbid masks
    # so predictions stay in the real-token ranges (the model's category restriction
    # otherwise allows each category's MASK as an in-category candidate).
    if _CAT_MASK:
        logits = logits.clone()
        logits[..., _CAT_MASK] = float('-inf')
    probs = torch.softmax(logits, dim=-1)            # untempered, for confidence
    if temperature and temperature > 0:
        tprobs = torch.softmax(logits / temperature, dim=-1)
        B, S, V = tprobs.shape
        idx = torch.multinomial(tprobs.reshape(-1, V), 1).reshape(B, S)
    else:
        idx = logits.argmax(dim=-1)
    conf = probs.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    return idx, conf


@torch.no_grad()
def generate(model, device, *, sequence_type, sampler, steps, temperature,
             num_samples, seq_len, renoise_fn=None, t_start=1.0,
             ancestral_pred_masked=False, ancestral_compact_nul=False):
    """Run the reverse-diffusion sampler; return a [num_samples, seq_len] LongTensor.

    For the 'ancestral' sampler, `renoise_fn(idx, attn, t_vec)` re-noises an x0
    prediction to the per-category levels `t_vec` via the model's OWN forward
    kernel, and `t_start` is the top of the conditioning schedule (the max t the
    model was trained on for that kernel). `ancestral_pred_masked` (masking
    kernel) restricts each per-step prediction to currently-MASK positions and
    copies the rest through, matching the masking model's training convention."""
    B = num_samples
    mask_id_tensor = torch.tensor(_CAT_MASK, device=device)
    attn = torch.ones((B, seq_len), device=device)  # no PAD: every position is real

    # ----------------------------------------------------------------------
    # Stage 1: build the fully-corrupted starting sequences
    # ----------------------------------------------------------------------
    seq = torch.empty((B, seq_len), dtype=torch.long, device=device)
    for c in range(4):
        pos = torch.arange(c, seq_len, 4, device=device)  # positions of this category
        if sequence_type == 'random':
            # uniform in-category token id (inclusive of both endpoints)
            seq[:, pos] = torch.randint(_CAT_LO[c], _CAT_HI[c] + 1, (B, pos.numel()), device=device)
        else:  # 'masked'
            seq[:, pos] = _CAT_MASK[c]

    # ----------------------------------------------------------------------
    # Stage 2: per-step model pass with the right masks
    # ----------------------------------------------------------------------
    # The 'confidence' sampler passes a prediction_mask so the model only
    # predicts not-yet-revealed positions and copies committed ones through;
    # the 'resample' sampler passes None and predicts every position.
    def predict(current, t, pred_mask, cur_attn=None):
        # sigma width follows the model's conditioning contract (4 for the
        # per-category kernels, 6 for mistake-sim); every dim anneals together.
        sigma = torch.full((B, model.corrupt_dims), t, device=device)
        logits = model(indices=current, sigma=sigma,
                       attention_mask=attn if cur_attn is None else cur_attn,
                       prediction_mask=pred_mask)
        return sample_tokens(logits, temperature)

    # ----------------------------------------------------------------------
    # Stage 3: reverse-diffusion loop
    # ----------------------------------------------------------------------
    if sampler == 'ancestral':
        # Ancestral sampling, generic over the forward kernel. Init is the
        # uniform prior (Stage 1 with sequence_type='random'). Each step: predict
        # x0, then re-noise that prediction down to the next lower level via the
        # model's OWN forward kernel (`renoise_fn` at a fixed per-category t_val)
        # so the next input is in-distribution. The conditioning schedule runs
        # from `t_start` (the max t the kernel was trained on) down to ~0; the
        # final step emits the clean x0 prediction.
        for step in range(steps):
            t_hi = t_start * (1.0 - step / steps)
            # masking kernel: predict only currently-MASK positions and copy the
            # rest through (matches training); dense/uniform kernels predict all.
            pred_mask = (torch.isin(seq, mask_id_tensor).long()
                         if ancestral_pred_masked else None)
            # mistake-sim re-noising restructures sequences (insertion/deletion
            # of whole notes), leaving PAD tails -- recompute attention from the
            # current tokens. For the other kernels seq never contains PAD, so
            # this is identically the all-ones mask.
            cur_attn = (seq != tokenizer.PAD_ID).float()
            idx, _ = predict(seq, t_hi, pred_mask, cur_attn)  # x0 prediction
            if ancestral_compact_nul:
                # drop notes the model predicts as NUL ("shouldn't exist") so the
                # sequence is clean note tuples again -- required by the mistake
                # kernel's input contract, and the desired final output format.
                idx = _compact_nul_notes(idx)
            if step == steps - 1:
                seq = idx                                   # clean output
            else:
                t_lo = t_start * (1.0 - (step + 1) / steps)
                # re-noise the x0 prediction to the next lower level via the model's
                # own forward kernel (same level for every conditioning dim).
                t_vec = [t_lo] * model.corrupt_dims
                seq = renoise_fn(idx, attn, t_vec)
        return seq
    if sampler == 'confidence':
        # Absorbing-state reveal. Cumulative target reveal count grows linearly
        # so everything is committed by the final step; each step commits the
        # highest-confidence still-unrevealed positions.
        revealed = torch.zeros((B, seq_len), dtype=torch.bool, device=device)
        counts = [round((s + 1) / steps * seq_len) for s in range(steps)]
        counts[-1] = seq_len  # guarantee a fully-revealed sequence
        prev = 0
        for step in range(steps):
            t = 1.0 - step / steps                       # 1.0 -> 1/steps
            idx, conf = predict(seq, t, (~revealed).long())
            n_now = counts[step] - prev
            prev = counts[step]
            if n_now <= 0:
                continue
            # rank only unrevealed positions; n_now is identical across the
            # batch, so a single batched top-k works.
            conf_unrevealed = conf.masked_fill(revealed, float('-inf'))
            topk = conf_unrevealed.topk(n_now, dim=1).indices          # [B, n_now]
            seq.scatter_(1, topk, idx.gather(1, topk))
            revealed.scatter_(1, topk, True)
    else:  # 'resample'
        # Full re-prediction each step, accept all. t annealing toward 0 drives
        # the sequence from noise to a clean sample.
        for step in range(steps):
            t = 1.0 - step / steps                       # 1.0 -> 1/steps
            idx, _ = predict(seq, t, None)
            seq = idx

    return seq


def _detect_kernel(corruption_label: str, match_arg: str):
    """Map a checkpoint's corruption-dir name to its ancestral re-noise kernel.

    Returns a dict {renoise_fn, t_start, tag, desc} or None if the label isn't a
    recognized gaussian corruptor (so the caller falls back to confidence/resample).

    renoise_fn(idx, attn, t_vec) re-noises an x0 prediction to per-category levels
    t_vec via that model's OWN forward corruptor. t_start is the top of the
    conditioning schedule = the max t the kernel was trained on. Every kernel
    (dense D1/D2, D3PM, OG DiscreteGaussian, uniform) conditions on t in [0,1),
    so t_start=1.0 for all of them.
    """
    if corruption_label.startswith("D3PMGaussianCorruption"):
        detected = (corruption_label[len("D3PMGaussianCorruption_"):]
                    if corruption_label.startswith("D3PMGaussianCorruption_") else None)
        match = detected if match_arg == 'auto' else (None if match_arg == 'none' else match_arg)
        return {
            'renoise_fn': lambda idx, attn, tv: gc.D3PMGaussianCorruption(idx, attn, match=match, t_val=tv)[1],
            't_start': 1.0,
            'tag': f"ancestral-d3pm-{match or 'linear'}",
            'desc': f"D3PM(match={match or 'linear'})",
        }
    # "OGDiscreteGaussianCorruption" is the current function/registry name;
    # "DiscreteGaussianCorruption" is the legacy dir name from before the rename.
    if corruption_label in ("OGDiscreteGaussianCorruption", "DiscreteGaussianCorruption"):
        return {
            'renoise_fn': lambda idx, attn, tv: gc.OGDiscreteGaussianCorruption(idx, attn, t_val=tv)[1],
            't_start': 1.0,
            'tag': "ancestral-OGdiscrete",
            'desc': "OGDiscreteGaussian",
        }
    if corruption_label == "GaussianCorruptionDenseBase_D1":
        return {
            'renoise_fn': lambda idx, attn, tv: gc.GaussianCorruptionDenseBase(idx, attn, variant="D1", t_val=tv)[1],
            't_start': 1.0,
            'tag': "ancestral-D1",
            'desc': "DenseD1",
        }
    if corruption_label.startswith("GaussianCorruptionDenseBase_D2_"):
        dense_match = corruption_label[len("GaussianCorruptionDenseBase_D2_"):]  # 'mask'/'uniform'
        return {
            'renoise_fn': lambda idx, attn, tv: gc.GaussianCorruptionDenseBase(
                idx, attn, variant="D2", match=dense_match, t_val=tv)[1],
            't_start': 1.0,
            'tag': f"ancestral-D2-{dense_match}",
            'desc': f"DenseD2(match={dense_match})",
        }
    # Non-gaussian, but still ancestral-capable: UniformCorruption re-noises an
    # x0 prediction by replacing a per-category fraction t with uniform-random
    # in-category ids (its t_val is that fraction in [0,1), so t_start=1.0).
    if corruption_label == "UniformCorruption":
        return {
            'renoise_fn': lambda idx, attn, tv: corruptors.UniformCorruption(idx, attn, t_val=tv)[1],
            't_start': 1.0,
            'tag': "ancestral-uniform",
            'desc': "Uniform",
        }
    # Masking / absorbing kernel: ancestral sampling starts from the all-MASK
    # prior ('init') and re-noises an x0 prediction by re-masking a fresh
    # per-category fraction t of positions (its t_val is that fraction in [0,1),
    # so t_start=1.0). 'pred_masked' restricts each per-step prediction to
    # currently-MASK positions (copy-through the rest), matching how the masking
    # model was trained. Re-masking may re-mask already-revealed positions -- a
    # ReMDM-style remasking process (Wang et al., arXiv:2503.00307) -- which,
    # together with temperature-sampled x0, is what makes samples diverse from
    # the single deterministic all-MASK seed. This keeps the masking model on the
    # SAME ancestral protocol as every other kernel for cross-method comparability.
    if corruption_label == "MaskingCorruption":
        return {
            'renoise_fn': lambda idx, attn, tv: corruptors.MaskingCorruption(idx, attn, t_val=tv)[1],
            't_start': 1.0,
            'tag': "ancestral-masking",
            'desc': "Masking",
            'init': 'masked',
            'pred_masked': True,
        }
    # Mistake-sim kernel: re-noises an x0 prediction by inserting/deleting whole
    # mistake notes and substituting token values (6 t_val dims: 4 per-category
    # substitution levels + insertion rate + deletion rate, all annealed
    # together). The corruptor computes its own attention from the prediction's
    # PAD structure (compaction leaves PAD tails). 'compact_nul' makes the
    # sampler strip NUL-pitch notes from each x0 prediction first -- the
    # kernel's input contract is contiguous real-note tuples + PAD tail.
    if corruption_label.startswith("MistakeSimCorruptionV1"):
        detected = (corruption_label[len("MistakeSimCorruptionV1_"):]
                    if corruption_label.startswith("MistakeSimCorruptionV1_") else None)
        # optional H-matched substitution schedule (mask/uniform), mirroring D3PM;
        # applies to the 4 substitution dims only -- insertion/deletion rates
        # are raw probabilities with no entropy schedule.
        match = detected if match_arg == 'auto' else (None if match_arg == 'none' else match_arg)
        return {
            'renoise_fn': lambda idx, attn, tv: msc.MistakeSimCorruptionV1(
                idx, (idx != tokenizer.PAD_ID).float(), match=match, t_val=tv)[1],
            't_start': 1.0,
            'tag': f"ancestral-mistake-{match or 'linear'}",
            'desc': f"MistakeSim(V1, match={match or 'linear'})",
            'compact_nul': True,
        }
    return None


def main() -> None:
    # TODO (ablation, later): for the masked diffusion model, add MaskGIT-style
    # reveal options here as a controlled ablation -- e.g. --reveal {greedy,gumbel}
    # (Gumbel-perturbed confidence selection) and a cosine vs linear reveal
    # schedule. Keep them OFF the default path so the primary cross-corruption
    # comparison stays sampler-minimal; use them only to show the masking
    # baseline's ranking is robust to its standard (stronger) decoder.
    parser = argparse.ArgumentParser(
        description="Generate sequences from a trained DIT checkpoint."
    )
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to a saved .pt state-dict.')
    parser.add_argument('--corruptor', type=str, default=None,
                        choices=sorted(_CORRUPTOR_OVERRIDES),
                        help="Manually force the corruptor kernel used for sampling, "
                             "overriding auto-detection from the checkpoint directory "
                             "name. See _CORRUPTOR_OVERRIDES (top of file) for the "
                             "input -> corruptor mapping. Default: auto-detect.")
    parser.add_argument('--model_size', type=str, default='tiny',
                        choices=list(model_lib.PRESETS.keys()),
                        help='DIT preset size - must match the checkpoint (default: tiny).')
    parser.add_argument('--sequence_type', type=str, default='masked',
                        choices=['masked', 'random'],
                        help="Starting corruption: 'masked' = category mask tokens; "
                             "'random' = random in-category tokens (default: masked).")
    parser.add_argument('--sampler', type=str, default=None,
                        # Confidence commits to keeping the top n most confident predictions each time-step,
                        # resample re-samples the whole input each step, ancestral does proper ancestral
                        # sampling (predict x0, re-noise via the model's own forward kernel).
                        choices=['confidence', 'resample', 'ancestral'],
                        help="Reverse-process sampler. Default: 'ancestral' for EVERY model "
                             "(predict x0, re-noise via the model's own forward kernel) so the "
                             "protocol is identical across kernels. The masking model can be run "
                             "with 'confidence' (MaskGIT-style reveal) via --sampler as a "
                             "robustness ablation.")
    parser.add_argument('--match', type=str, default='auto',
                        choices=['auto', 'none', 'mask', 'uniform'],
                        help="D3PM schedule override for the 'ancestral' sampler on a D3PM "
                             "checkpoint. 'auto' detects it from the checkpoint directory name "
                             "(default). Ignored for non-D3PM kernels.")
    parser.add_argument('--steps', type=int, default=50,
                        help='Number of denoising steps (default: 50).')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Softmax temperature; 0 = greedy argmax (default: 1.0).')
    parser.add_argument('--num_samples', type=int, default=30,
                        help='Number of sequences to generate in one batch (default: 1).')
    parser.add_argument('--num_batches', type=int, default=1,
                        help='Number of batches to generate (default: 1). Total '
                             'sequences saved = num_batches * num_samples.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional RNG seed for reproducible generation.')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Base output dir; the <size>/<corruption_type>/<name>/ '
                             'substructure is appended under it (default: ./data/model_generated).')
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    # Determine the corruption label that drives kernel + sampler selection.
    # Default: read it from the checkpoint directory layout
    # (saved_models/<size>/<corruption_label>/<name>.pt), so the sampler
    # re-noises via the model's OWN forward kernel with the schedule (D3PM
    # `match`, dense `variant`) taken from the directory name. A --corruptor
    # value overrides that, forcing the kernel regardless of where the file lives.
    ckpt = Path(args.checkpoint)
    if args.corruptor is not None:
        corruption_label = _CORRUPTOR_OVERRIDES[args.corruptor]
        print(f">> Corruptor override: --corruptor {args.corruptor} -> {corruption_label} "
              f"(ignoring checkpoint dir '{ckpt.parent.name}')")
    else:
        corruption_label = ckpt.parent.name
    kernel = _detect_kernel(corruption_label, args.match)  # None if no own-kernel re-noise

    # Resolve the sampler. For cross-method comparability EVERY model defaults to
    # the ancestral sampler (predict x0, re-noise via the model's OWN forward
    # kernel) -- including the masking/absorbing model, which re-noises by
    # re-masking a fresh fraction each step (ReMDM-style) and predicts only the
    # currently-MASK positions. This keeps the sampling algorithm identical across
    # kernels (the corruption kernel is the only variable) and is stochastic, so
    # it fixes the near-deterministic collapse of greedy confidence decoding from
    # the single all-MASK seed. The masking model can still be run with
    # 'confidence' (MaskGIT-style reveal) via --sampler as a robustness ablation.
    if args.sampler is not None:
        sampler = args.sampler
    else:
        sampler = 'ancestral'

    if sampler == 'ancestral' and kernel is None:
        raise SystemExit(
            f"--sampler ancestral re-noises via the model's OWN forward kernel, but the "
            f"checkpoint dir '{corruption_label}' has no registered kernel "
            f"(known: D3PM / DiscreteGaussian / dense D1,D2 / Uniform / Masking / MistakeSim). "
            f"Pass --sampler {{confidence,resample}} explicitly.")

    renoise_fn = kernel['renoise_fn'] if kernel else None
    t_start = kernel['t_start'] if kernel else 1.0

    # The ancestral sampler starts from the kernel's OWN prior: the uniform prior
    # for dense/uniform kernels, the all-MASK prior for the masking kernel.
    sequence_type = args.sequence_type
    if sampler == 'ancestral':
        init_mode = kernel.get('init', 'random') if kernel else 'random'
        if sequence_type != init_mode:
            print(f">> Note: ancestral sampler for this kernel uses the '{init_mode}' prior; "
                  f"forcing sequence_type='{init_mode}'.")
            sequence_type = init_mode
    # Masking + 'confidence' is a legitimate (MaskGIT-style) ablation, so don't
    # warn about it; only warn for the dense/gaussian kernels run off-protocol.
    if sampler != 'ancestral' and kernel is not None and corruption_label != "MaskingCorruption":
        print(f">> Note: using '{sampler}' sampler on a gaussian checkpoint (not the matched "
              f"'ancestral' sampler that re-noises via its own kernel); results may be unreliable.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Device: {device}")

    # corrupt_dims must match the width the checkpoint was trained with; it is
    # derived from the detected kernel's corruptor (each declares its width via
    # the corruption_dimensions attribute -- see train.py). No kernel -> the
    # 4-dim per-category default. `replace` copies the shared preset.
    n_corrupt_dims = (msc.MistakeSimCorruptionV1.corruption_dimensions
                      if corruption_label.startswith("MistakeSimCorruptionV1") else 4)
    cfg = dataclasses.replace(model_lib.PRESETS[args.model_size],
                              corrupt_dims=n_corrupt_dims)
    model = model_lib.DIT(SimpleNamespace(model=cfg), tokenizer.VOCAB_SIZE)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device).eval()

    # Sequence length is the model's context length; tuplets = length // 4.
    seq_len = cfg.length
    assert seq_len % 4 == 0, f"model length {seq_len} is not a multiple of 4"
    kernel_str = kernel['desc'] if (sampler == 'ancestral' and kernel) else 'n/a'
    print(f">> Loaded: {args.checkpoint}  |  seq_len={seq_len}  |  steps={args.steps}  "
          f"|  sampler={sampler}  |  kernel={kernel_str}  |  t_start={t_start}  "
          f"|  temp={args.temperature}  |  n={args.num_samples}")

    # Mirror the model directory layout under saved_models/. A checkpoint at
    # saved_models/<size>/<corruption_type>/<name>.pt has its generations saved
    # to <base>/<size>/<corruption_type>/<name>/<random>.txt
    base = Path(args.output_dir) if args.output_dir else Path('data/model_generated')
    out_dir = base / ckpt.parent.parent.name / ckpt.parent.name / ckpt.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    for batch in range(args.num_batches):
        if args.num_batches > 1:
            print(f">> Batch {batch + 1}/{args.num_batches}")
        seq = generate(
            model, device,
            sequence_type=sequence_type, sampler=sampler, steps=args.steps,
            temperature=args.temperature, num_samples=args.num_samples, seq_len=seq_len,
            renoise_fn=renoise_fn, t_start=t_start,
            ancestral_pred_masked=(kernel.get('pred_masked', False) if kernel else False),
            ancestral_compact_nul=(kernel.get('compact_nul', False) if kernel else False),
        )

        # ------------------------------------------------------------------
        # Stage 4: decode and save each sequence
        # ------------------------------------------------------------------
        for b in range(args.num_samples):
            tokens = tokenizer.decode(seq[b].tolist())
            lines = [' '.join(tokens[i:i + 4]) for i in range(0, len(tokens), 4)]
            # Drop PAD-tuple lines (mistake-sim compaction leaves a PAD tail;
            # the other kernels never emit PAD, so this is a no-op for them).
            lines = [ln for ln in lines if not ln.startswith(tokenizer.PAD_TOKEN)]
            text = '\n'.join(lines) + '\n'
            tag = kernel['tag'] if sampler == 'ancestral' else f"{sequence_type}_{sampler}"
            out_name = f"gen_{tag}_{args.steps}steps_{uuid.uuid4().hex[:8]}.txt"
            out_path = out_dir / out_name
            with open(out_path, 'w') as f:
                f.write(text)
            print(f">> Saved generation to {out_path}")


if __name__ == '__main__':
    main()
