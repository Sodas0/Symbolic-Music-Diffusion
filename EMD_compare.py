"""Per-category Earth Mover's Distance between two directories of token files.

Reads every .txt token file from two directories, then reports the per-category
EMD (pitch / velocity / duration / time_shift) between their token marginals.
Typical use: compare a model's generations against the held-out test set, or
compute the test-vs-train noise floor by pointing both args at real splits.

The EMD math is intentionally NOT reimplemented here -- it delegates to
generative_eval.per_category_emd (which wraps scipy.stats.wasserstein_distance)
so this script and the evaluation suite always share one definition of EMD.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wasserstein_distance

import tokenizer

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

WANDB_PROJECT = "symbolic-music-diffusion"
WANDB_ENTITY  = "symbolic-music-diffusion"

_CATS = ("pitch", "velocity", "duration", "time_shift")

def per_category_emd(
    generated_samples,      # LongTensor [N_samples_gen, seq_len]
    reference_samples,      # LongTensor [N_samples_ref, seq_len], from training/held-out set
    attention_mask_gen=None,   # optional [N_samples_gen, seq_len]
    attention_mask_ref=None,   # optional [N_samples_ref, seq_len]
    normalize=True,         # if True, EMD is reported in units of "fraction of category width"
):
    """Earth Mover's Distance between generated and reference token marginals,
    per token category.

    For each of the 4 categories (pitch, velocity, duration, time-shift),
    builds a histogram over the category's id range from the generated set
    and from the reference set, then computes the 1-Wasserstein distance
    between them. EMD respects the ordinal structure of token ids within a
    category — a generated distribution that's "off by one bin" everywhere
    scores much better than one that's randomly scrambled, which is the
    intuitively-right behavior for pitch/velocity/duration/time-shift but
    NOT what you'd get from KL divergence.

    Returns 4 numbers (one per category). Low = generated marginals match
    training marginals well. Useful as a fast first-look diagnostic before
    running the more expensive perplexity evaluation: if the marginal
    distributions are way off, samples can't be high-quality regardless of
    what the oracle perplexity says.

    Implementation notes:
      - Use the same category bookkeeping as corruptors.py (PITCH_IDS_START,
        VELOCITY_IDS_START, etc.) — bucketize tokens by id, then histogram
        within each bucket.
      - PAD tokens and MASK tokens MUST be filtered out before histogramming
        (they have no category-marginal meaning).
      - `normalize=True` divides each EMD by the category width N, putting
        all four categories on a comparable scale so the four numbers can
        sensibly be averaged or plotted on one axis. Without normalization
        pitch and time-shift EMDs aren't directly comparable.
      - scipy.stats.wasserstein_distance is fine for the implementation;
        nothing fancy needed.

    Returns:
        dict with keys:
            "emd_pitch":      float
            "emd_velocity":   float
            "emd_duration":   float
            "emd_time_shift": float
            "emd_mean":       float, average across categories (sanity-check
                              single number; normalize=True recommended)
    """
    # Accept torch tensors or numpy arrays; collapse to numpy for scipy.
    def _to_numpy(x):
        if x is None:
            return None
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    gen = _to_numpy(generated_samples)
    ref = _to_numpy(reference_samples)
    gen_mask = _to_numpy(attention_mask_gen)
    ref_mask = _to_numpy(attention_mask_ref)

    # If attention masks aren't provided, derive them from PAD_ID. The dataloader
    # builds masks the same way (dataloader.py:49), so this matches the training-
    # time convention when callers pass raw token tensors.
    if gen_mask is None:
        gen_mask = (gen != tokenizer.PAD_ID)
    if ref_mask is None:
        ref_mask = (ref != tokenizer.PAD_ID)

    # Flatten + drop PAD positions in one step.
    gen_tokens = gen[gen_mask.astype(bool)]
    ref_tokens = ref[ref_mask.astype(bool)]

    # MASK token ids (one per category) have no semantic position in any
    # category's ordinal id range, so they shouldn't contribute to per-category
    # marginals. Filter them out before bucketing.
    mask_ids = np.asarray(tokenizer.MASK_IDs)
    gen_tokens = gen_tokens[~np.isin(gen_tokens, mask_ids)]
    ref_tokens = ref_tokens[~np.isin(ref_tokens, mask_ids)]

    # Category bounds match the (mask-excluding) ranges used by the corruptors;
    # see corruptors.py:44-53. The lo bound is start+1 (skipping the MASK
    # token at the start of each range); the hi bound is the last real id.
    categories = [
        ("pitch",      tokenizer.PITCH_IDS_START      + 1, tokenizer.VELOCITY_IDS_START  - 1),
        ("velocity",   tokenizer.VELOCITY_IDS_START   + 1, tokenizer.DURATION_IDS_START  - 1),
        ("duration",   tokenizer.DURATION_IDS_START   + 1, tokenizer.TIME_SHIFT_IDS_START - 1),
        ("time_shift", tokenizer.TIME_SHIFT_IDS_START + 1, tokenizer.VOCAB_SIZE          - 1),
    ]

    results = {}
    emds = []
    for name, lo, hi in categories:
        gen_cat = gen_tokens[(gen_tokens >= lo) & (gen_tokens <= hi)]
        ref_cat = ref_tokens[(ref_tokens >= lo) & (ref_tokens <= hi)]

        if len(gen_cat) == 0 or len(ref_cat) == 0:
            # scipy errors on empty inputs. Return NaN so callers can spot it
            # rather than silently propagating a misleading zero.
            emd = float("nan")
        else:
            # Pass raw observations to scipy; it handles the sort + CDF math
            # internally. Equivalent to building histograms over [lo, hi] and
            # passing them as weighted bins, just simpler.
            emd = float(wasserstein_distance(gen_cat, ref_cat))
            if normalize:
                emd = emd / (hi - lo + 1)

        results[f"emd_{name}"] = emd
        emds.append(emd)

    # Skip NaNs in the mean so a single empty category doesn't poison the
    # summary statistic.
    valid = [e for e in emds if not np.isnan(e)]
    results["emd_mean"] = float(np.mean(valid)) if valid else float("nan")

    return results

def load_tokens(directory: str) -> tuple[torch.Tensor, int]:
    """Concatenate all token ids from every .txt file in `directory`.

    Returns a 1-D LongTensor of ids and the number of files read. No padding or
    fixed length is imposed: per_category_emd works on the flattened marginal,
    so files of any length are fine.
    """
    files = sorted(Path(directory).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no .txt files found in {directory}")
    ids: list[int] = []
    for f in files:
        ids.extend(tokenizer.encode(f.read_text().split()))
    return torch.tensor(ids, dtype=torch.long), len(files)


def _label(directory: str) -> str:
    """Compact, descriptive tag from a directory's last two path parts,
    e.g. .../GaussianCorruptionDenseBase_D1/DIT_epoch=56 -> 'GaussianCorruptionDenseBase_D1-DIT_epoch=56'."""
    return "-".join(Path(directory).resolve().parts[-2:])


def _model_size(directory: str) -> str | None:
    """Pull the model-size segment out of a model_generated path.

    Layout is data/model_generated/<size>/<corruption>/<save_file_name>/...,
    so the size is the path part immediately following 'model_generated'.
    Returns None if the path doesn't follow that layout (e.g. the test dir)."""
    parts = Path(directory).resolve().parts
    if "model_generated" in parts:
        i = parts.index("model_generated")
        if i + 1 < len(parts):
            return parts[i + 1]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-category EMD between two directories of token files."
    )
    parser.add_argument("--gen_dir", type=str, required=True,
                        help="First directory (e.g. a model's generations).")
    parser.add_argument("--ref_dir", type=str, default="./data/textro/test",
                        help="Second / reference directory (default: ./data/textro/test).")
    parser.add_argument("--raw", action="store_true",
                        help="Report raw EMD in token-id units instead of "
                             "normalizing by category width (default: normalized).")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Override the wandb run name (default: EMD_<gen>_vs_<ref>).")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Skip wandb logging; print only.")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load both directories
    # ------------------------------------------------------------------
    gen_ids, n_gen = load_tokens(args.gen_dir)
    ref_ids, n_ref = load_tokens(args.ref_dir)
    print(f">> gen: {n_gen} files, {gen_ids.numel():,} tokens  ({args.gen_dir})")
    print(f">> ref: {n_ref} files, {ref_ids.numel():,} tokens  ({args.ref_dir})")

    # ------------------------------------------------------------------
    # 2. Per-category EMD (shared implementation from generative_eval)
    # ------------------------------------------------------------------
    results = per_category_emd(gen_ids, ref_ids, normalize=not args.raw)

    # ------------------------------------------------------------------
    # 3. Print + log to wandb
    # ------------------------------------------------------------------
    units = "token-ids" if args.raw else "frac. of category width"
    print(f"\n  PER-CATEGORY EMD  ({units}) -- lower = closer marginals")
    for cat in _CATS:
        print(f"    {cat:<11}: {results[f'emd_{cat}']:.5f}")
    print(f"    {'mean':<11}: {results['emd_mean']:.5f}\n")

    log = not args.no_wandb
    if args.no_wandb is False and not _WANDB_AVAILABLE:
        print(">> wandb not installed -- skipping logging. Run: pip install wandb")
        log = False

    if log:
        size = _model_size(args.gen_dir)
        if args.run_name:
            run_name = args.run_name
        else:
            run_name = f"EMD_{_label(args.gen_dir)}_vs_{_label(args.ref_dir)}"
            if size:
                run_name = f"EMD_{size}_{_label(args.gen_dir)}_vs_{_label(args.ref_dir)}"
        wandb.init(
            project=WANDB_PROJECT, entity=WANDB_ENTITY, name=run_name,
            config={
                "gen_dir":   args.gen_dir,
                "ref_dir":   args.ref_dir,
                "model_size": size,
                "n_gen_files": n_gen,
                "n_ref_files": n_ref,
                "normalize": not args.raw,
            },
        )
        wandb.log({f"emd/{cat}": results[f"emd_{cat}"] for cat in _CATS}
                  | {"emd/mean": results["emd_mean"]})
        print(f">> wandb: {wandb.run.url}")
        wandb.finish()


if __name__ == "__main__":
    main()
