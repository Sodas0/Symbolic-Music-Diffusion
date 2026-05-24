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
       - 'd3pm':       D3PM ancestral sampling for D3PMGaussianCorruption models.
         Start from the uniform prior, predict x0, then RE-NOISE that prediction
         to the next lower level via the model's own forward kernel (keeps every
         input in-distribution). Uses the same `match` schedule the model trained
         with (auto-detected from the checkpoint path). Auto-selected for D3PM
         checkpoints.
  4. Decode and save each sequence, mirroring the model directory layout:
     data/model_generated/<size>/<corruption_type>/<checkpoint_stem>/<random_name>.txt

Note on terminology: this is the *reverse* diffusion process. The forward
process is the corruption applied by corruptors.py / gaussian_corruptors.py.
"""

import argparse
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch

import gaussian_corruptors as gc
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

# Natural sampler for each starting corruption (overridable via --sampler).
_DEFAULT_SAMPLER = {'masked': 'confidence', 'random': 'resample'}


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
             num_samples, seq_len, match=None):
    """Run the reverse-diffusion sampler; return a [num_samples, seq_len] LongTensor."""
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
    def predict(current, t, pred_mask):
        sigma = torch.full((B, 4), t, device=device)
        logits = model(indices=current, sigma=sigma,
                       attention_mask=attn, prediction_mask=pred_mask)
        return sample_tokens(logits, temperature)

    # ----------------------------------------------------------------------
    # Stage 3: reverse-diffusion loop
    # ----------------------------------------------------------------------
    if sampler == 'd3pm':
        # D3PM ancestral sampling. Init is the uniform prior (Stage 1 with
        # sequence_type='random'). Each step: predict x0, then re-noise that
        # prediction down to the next lower level via the model's OWN forward
        # kernel (the D3PM corruptor called at a fixed t_val) so the next input
        # is in-distribution. The final step emits the clean x0 prediction.
        for step in range(steps):
            t_hi = 1.0 - step / steps
            idx, _ = predict(seq, t_hi, None)               # x0 prediction
            if step == steps - 1:
                seq = idx                                   # clean output
            else:
                t_lo = 1.0 - (step + 1) / steps
                # re-noise the x0 prediction to the next lower level via the model's
                # own forward kernel (corruptor at a fixed per-category t_val; this
                # sampler uses the same level for all 4 categories).
                t_vec = [t_lo, t_lo, t_lo, t_lo]            # [pitch, vel, dur, time_shift]
                seq = gc.D3PMGaussianCorruption(idx, attn, match=match, t_val=t_vec)[0]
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
    parser.add_argument('--model_size', type=str, default='tiny',
                        choices=list(model_lib.PRESETS.keys()),
                        help='DIT preset size - must match the checkpoint (default: tiny).')
    parser.add_argument('--sequence_type', type=str, default='masked',
                        choices=['masked', 'random'],
                        help="Starting corruption: 'masked' = category mask tokens; "
                             "'random' = random in-category tokens (default: masked).")
    parser.add_argument('--sampler', type=str, default=None,
                        # Confidence commits to keeping the top n most confident predictions each time-step,
                        # resample re-samples the whole input each step, d3pm does proper D3PM ancestral
                        # sampling (predict x0, re-noise via the model's own forward kernel).
                        choices=['confidence', 'resample', 'd3pm'],
                        help="Reverse-process sampler. Default: 'd3pm' for "
                             "D3PMGaussianCorruption checkpoints, else auto-pairs to "
                             "sequence_type (masked->confidence, random->resample).")
    parser.add_argument('--match', type=str, default='auto',
                        choices=['auto', 'none', 'mask', 'uniform'],
                        help="D3PM schedule for the 'd3pm' sampler: which forward-kernel "
                             "schedule the model was trained with. 'auto' detects it from "
                             "the checkpoint directory name (default).")
    parser.add_argument('--steps', type=int, default=50,
                        help='Number of denoising steps (default: 50).')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Softmax temperature; 0 = greedy argmax (default: 1.0).')
    parser.add_argument('--num_samples', type=int, default=1,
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

    # Detect the corruptor / D3PM match mode from the checkpoint directory layout
    # (saved_models/<size>/<corruption_label>/<name>.pt). This is the "safe default":
    # the sampler/schedule come from the model's own training corruptor.
    ckpt = Path(args.checkpoint)
    corruption_label = ckpt.parent.name
    is_d3pm = corruption_label.startswith("D3PMGaussianCorruption")
    detected_match = None
    if corruption_label.startswith("D3PMGaussianCorruption_"):
        detected_match = corruption_label[len("D3PMGaussianCorruption_"):]  # 'mask'/'uniform'

    # resolve the D3PM match (forward-kernel schedule)
    match = detected_match if args.match == 'auto' else (None if args.match == 'none' else args.match)

    # resolve the sampler: explicit > d3pm for D3PM checkpoints > sequence_type default
    if args.sampler is not None:
        sampler = args.sampler
    elif is_d3pm:
        sampler = 'd3pm'
    else:
        sampler = _DEFAULT_SAMPLER[args.sequence_type]

    # the d3pm sampler always starts from the uniform prior
    sequence_type = args.sequence_type
    if sampler == 'd3pm' and sequence_type != 'random':
        print(">> Note: d3pm sampler uses the uniform prior; forcing sequence_type='random'.")
        sequence_type = 'random'
    if sampler != 'd3pm' and is_d3pm:
        print(f">> Note: using '{sampler}' sampler on a D3PM checkpoint (not the matched "
              f"'d3pm' ancestral sampler); results may be unreliable.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Device: {device}")

    cfg = model_lib.PRESETS[args.model_size]
    model = model_lib.DIT(SimpleNamespace(model=cfg), tokenizer.VOCAB_SIZE)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device).eval()

    # Sequence length is the model's context length; tuplets = length // 4.
    seq_len = cfg.length
    assert seq_len % 4 == 0, f"model length {seq_len} is not a multiple of 4"
    match_str = match if sampler == 'd3pm' else 'n/a'
    print(f">> Loaded: {args.checkpoint}  |  seq_len={seq_len}  |  steps={args.steps}  "
          f"|  sampler={sampler}  |  match={match_str}  |  temp={args.temperature}  |  n={args.num_samples}")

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
            match=match,
        )

        # ------------------------------------------------------------------
        # Stage 4: decode and save each sequence
        # ------------------------------------------------------------------
        for b in range(args.num_samples):
            tokens = tokenizer.decode(seq[b].tolist())
            lines = [' '.join(tokens[i:i + 4]) for i in range(0, len(tokens), 4)]
            text = '\n'.join(lines) + '\n'
            tag = f"d3pm-{match or 'linear'}" if sampler == 'd3pm' else f"{sequence_type}_{sampler}"
            out_name = f"gen_{tag}_{args.steps}steps_{uuid.uuid4().hex[:8]}.txt"
            out_path = out_dir / out_name
            with open(out_path, 'w') as f:
                f.write(text)
            print(f">> Saved generation to {out_path}")


if __name__ == '__main__':
    main()
