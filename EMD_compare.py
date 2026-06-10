"""Per-category Earth Mover's Distance between two directories of token files.

Reads every .txt token file from two directories, then reports the per-category
EMD (pitch / velocity / duration / time_shift) between their token marginals.
Typical use: compare a model's generations against the held-out test set, or
compute the test-vs-train noise floor by pointing both args at real splits.

The EMD math is intentionally NOT reimplemented here -- it delegates to
generative_eval.per_category_emd (which wraps scipy.stats.wasserstein_distance)
so this script and the evaluation suite always share one definition of EMD.
"""

from __future__ import annotations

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

# How many sequences to use for the O(N^2) pairwise-similarity metric. The
# reference set has thousands of files; comparing every pair is needless work,
# so we randomly subsample down to this many for that one metric (all other
# metrics use every file). 200 -> ~20k pairs, plenty for a stable mean.
_MAX_PAIRWISE = 200
# Number of leading events used for the prefix-collision metric.
_PREFIX_EVENTS = 8


def _category_bounds() -> list[tuple[str, int, int]]:
    """(name, lo, hi) per category, matching per_category_emd / the corruptors.
    lo skips the per-category MASK token at the start of each id range."""
    return [
        ("pitch",      tokenizer.PITCH_IDS_START      + 1, tokenizer.VELOCITY_IDS_START   - 1),
        ("velocity",   tokenizer.VELOCITY_IDS_START   + 1, tokenizer.DURATION_IDS_START   - 1),
        ("duration",   tokenizer.DURATION_IDS_START   + 1, tokenizer.TIME_SHIFT_IDS_START - 1),
        ("time_shift", tokenizer.TIME_SHIFT_IDS_START + 1, tokenizer.VOCAB_SIZE           - 1),
    ]


def _band(value: float, thresholds: list[tuple[float, str]]) -> str:
    """Map a numeric value to an interpretation label. `thresholds` is a list of
    (upper_bound, label) checked in order; the first bound the value is < gets
    its label. The final entry should use float('inf') as a catch-all."""
    for upper, label in thresholds:
        if value < upper:
            return label
    return thresholds[-1][1]


def diversity_metrics(per_file: list[np.ndarray], seed: int = 0) -> dict:
    """Diversity / mode-collapse diagnostics for a set of generated sequences.

    EMD compares only the POOLED token marginal, so it is blind to diversity: a
    model that emits one sequence repeated N times scores the same EMD as one
    that emits N distinct sequences, as long as the pooled histogram matches.
    These metrics measure the thing EMD cannot see -- whether the samples are
    actually distinct from each other and internally varied.

    Returns a flat dict of raw numbers:
        unique_frac          fraction of fully-unique sequences (1.0 = no dups)
        pairwise_sim         mean fraction of positions two samples share
                             (Hamming similarity; high = samples look alike)
        within_sample_uniq   mean (distinct events / total events) within a
                             sample (low = the sample loops/repeats itself)
        prefix_uniq_frac     fraction of unique first-_PREFIX_EVENTS prefixes
        H_<cat>              marginal entropy (bits) per category
        n_distinct_<cat>     number of distinct ids used per category
    """
    n = len(per_file)
    out: dict = {}

    # 1. Exact-duplicate check over full sequences (length included via tuple).
    # Plain terms: are any two generated pieces identical, note-for-note? We make a
    # comparable "fingerprint" of each piece and count how many remain once exact
    # copies are merged together.
    #   - tuple(s.tolist()): turn one piece (its list of token ids) into a tuple --
    #     a fixed, comparable key we can drop into a set.
    #   - {... for s in per_file}: a set stores only ONE copy of each identical
    #     fingerprint, so exact-duplicate pieces collapse into a single entry.
    #   - len(uniq) / n: distinct pieces divided by total pieces. 1.0 = every piece
    #     is different; 0.5 = half the outputs are repeats of another piece.
    uniq = {tuple(s.tolist()) for s in per_file}
    out["unique_frac"] = len(uniq) / n

    # 2. Pairwise Hamming similarity on a common-length crop, subsampled.
    # Plain terms: take two pieces, lay them side by side, and ask "what fraction of
    # positions hold the exact same token?" Average that over many pairs. A high
    # score means different pieces look alike position-for-position (low diversity).
    rng = np.random.default_rng(seed)
    # Comparing every possible pair gets expensive with many pieces, so if there are
    # more than _MAX_PAIRWISE of them, randomly pick that many (no repeats);
    # otherwise use all of them. The fixed seed makes the pick the same every run.
    idx = (rng.choice(n, size=_MAX_PAIRWISE, replace=False)
           if n > _MAX_PAIRWISE else np.arange(n))
    # Pieces can have different lengths; crop them all to the shortest one (L) so
    # they line up position-for-position.
    L = min(len(per_file[i]) for i in idx)
    # Stack the cropped pieces into a grid: one row per piece, one column per position.
    M = np.stack([per_file[i][:L] for i in idx])
    eq_counts = []
    for a in range(len(idx)):
        # Compare row a against all rows b>a in one vectorized shot.
        # (M[a] == M[a+1:]) is a true/false grid of "does this position match?", and
        # .mean(axis=1) turns each row into the fraction of matching positions --
        # one similarity number per (a, b) pair. Using only b>a skips comparing a
        # piece with itself and avoids counting each pair twice.
        if a + 1 < len(idx):
            eq_counts.append((M[a] == M[a + 1:]).mean(axis=1))
    # Average all the per-pair similarities into one "how alike are the samples"
    # score. If there were no pairs (a single piece) report not-a-number.
    out["pairwise_sim"] = float(np.concatenate(eq_counts).mean()) if eq_counts else float("nan")

    # 3. Within-sample event uniqueness (events = 4-tuples).
    # Plain terms: inside ONE piece, how repetitive is it? Tokens come in groups of
    # four (pitch, velocity, duration, time-shift) = one note/"event". We ask what
    # fraction of a piece's notes are distinct. Low = the piece loops the same note.
    ratios = []
    for s in per_file:
        # Drop any trailing tokens that don't complete a group of 4, then fold the
        # flat list into rows of 4 so each row is one whole note.
        ev = s[: (len(s) // 4) * 4].reshape(-1, 4)
        if len(ev) == 0:
            continue
        # distinct notes / total notes for this piece. The set {tuple(e) ...} keeps
        # one copy of each note that appears, so its size is the count of distinct notes.
        ratios.append(len({tuple(e) for e in ev.tolist()}) / len(ev))
    # Average that per-piece repetition score across all pieces.
    out["within_sample_uniq"] = float(np.mean(ratios)) if ratios else float("nan")

    # 4. Prefix-collision check.
    # Plain terms: look only at how each piece STARTS (its first _PREFIX_EVENTS
    # notes) and count how many distinct openings there are. This catches a softer
    # collapse where many pieces begin the same way even if they later drift apart.
    k = _PREFIX_EVENTS * 4                       # first _PREFIX_EVENTS notes = this many tokens
    # Set of distinct opening segments; pieces with the same start merge into one.
    prefixes = {tuple(s[:k].tolist()) for s in per_file}
    # Fraction of distinct openings: 1.0 = every piece opens differently.
    out["prefix_uniq_frac"] = len(prefixes) / n

    # 5. Per-category marginal entropy + coverage.
    # Plain terms: for each of the four token kinds, how varied are the values the
    # model actually used? "Marginal" just means we pool every token of that kind
    # from every piece and ignore order/position. Entropy is a single number for
    # "how spread out" that usage is: 0 = always the same value, higher = many
    # different values used fairly evenly (more diverse).
    flat = np.concatenate(per_file)             # all tokens from all pieces in one big pool
    for name, lo, hi in _category_bounds():
        # Keep only the tokens whose id falls inside this category's id range.
        sub = flat[(flat >= lo) & (flat <= hi)]
        if len(sub) == 0:                       # this category never appeared -> undefined
            out[f"H_{name}"] = float("nan")
            out[f"n_distinct_{name}"] = 0
            continue
        # List each distinct id that was used and how many times it appeared.
        _, cnts = np.unique(sub, return_counts=True)
        # Turn those counts into proportions (a probability distribution over ids).
        p = cnts / cnts.sum()
        # Shannon entropy in bits, -sum(p * log2 p): low = the model leans on a few
        # ids, high = it uses many ids evenly.
        out[f"H_{name}"] = float(-(p * np.log2(p)).sum())
        # How many different ids of this category were used at all.
        out[f"n_distinct_{name}"] = int(len(cnts))
    return out


# Interpretation bands per metric. Each maps a raw value -> a human label so the
# wandb summary and console show the verdict, not just a number.
_DIVERSITY_BANDS = {
    "unique_frac":        [(0.5, "collapsed"), (0.9, "low"), (float("inf"), "healthy")],
    "pairwise_sim":       [(0.2, "diverse"), (0.5, "low"), (float("inf"), "near-collapse")],
    "within_sample_uniq": [(0.5, "looping"), (0.9, "repetitive"), (float("inf"), "healthy")],
    "prefix_uniq_frac":   [(0.5, "collapsed"), (0.9, "low"), (float("inf"), "healthy")],
    # coverage = gen_H / ref_H, judged relative to the reference set's entropy.
    "coverage":           [(0.5, "collapsed"), (0.85, "narrow"),
                           (1.15, "matched"), (float("inf"), "over-dispersed")],
}


def report_diversity(gen_div: dict, ref_div: dict, log: bool) -> None:
    """Print gen-vs-ref diversity, with interpretation bands, and (if log) send
    the GEN values to wandb. Only gen values are logged as plotted scalars
    (wandb.log); ref values + all band labels go to wandb.config so the test set
    doesn't add redundant series to the graphs."""
    cats = [c[0] for c in _category_bounds()]
    scalar_keys = ["unique_frac", "pairwise_sim", "within_sample_uniq", "prefix_uniq_frac"]

    print("\n  DIVERSITY  (gen vs ref) -- guards the mode-collapse blind spot EMD can't see")
    print(f"    {'metric':<20} {'gen':>8} {'ref':>8}   interpretation (gen)")
    for k in scalar_keys:
        band = _band(gen_div[k], _DIVERSITY_BANDS[k])
        print(f"    {k:<20} {gen_div[k]:>8.3f} {ref_div[k]:>8.3f}   [{band}]")

    print(f"\n    per-category entropy (bits) + coverage = gen_H / ref_H:")
    coverage = {}
    for c in cats:
        gh, rh = gen_div[f"H_{c}"], ref_div[f"H_{c}"]
        cov = gh / rh if rh and not np.isnan(rh) else float("nan")
        coverage[c] = cov
        band = _band(cov, _DIVERSITY_BANDS["coverage"])
        print(f"    {c:<12} gen_H={gh:5.2f}  ref_H={rh:5.2f}  "
              f"coverage={cov:5.2f}  [{band}]  "
              f"({gen_div[f'n_distinct_{c}']} vs {ref_div[f'n_distinct_{c}']} distinct ids)")

    if not log:
        return

    # Plotted scalars: gen only.
    plotted = {f"diversity/{k}": gen_div[k] for k in scalar_keys}
    plotted |= {f"diversity/H_{c}": gen_div[f"H_{c}"] for c in cats}
    plotted |= {f"diversity/coverage_{c}": coverage[c] for c in cats}
    wandb.log(plotted)

    # Non-plotted context: gen band labels + the full ref report.
    wandb.config.update({
        "diversity_gen_bands": {k: _band(gen_div[k], _DIVERSITY_BANDS[k]) for k in scalar_keys}
        | {f"coverage_{c}": _band(coverage[c], _DIVERSITY_BANDS["coverage"]) for c in cats},
        "diversity_ref": ref_div,
    })


def load_tokens(directory: str) -> tuple[torch.Tensor, int, list[np.ndarray]]:
    """Read all token ids from every .txt file in `directory`.

    Returns (flat_ids, n_files, per_file) where flat_ids is a 1-D LongTensor of
    every id concatenated (for the marginal-based EMD), n_files is the file
    count, and per_file is a list of 1-D int arrays, one per file (for the
    per-sample diversity metrics, which care about sequence identity/structure).
    No padding or fixed length is imposed; files of any length are fine.
    """
    files = sorted(Path(directory).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no .txt files found in {directory}")
    per_file: list[np.ndarray] = []
    ids: list[int] = []
    for f in files:
        toks = tokenizer.encode(f.read_text().split())
        per_file.append(np.asarray(toks, dtype=np.int64))
        ids.extend(toks)
    return torch.tensor(ids, dtype=torch.long), len(files), per_file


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
    gen_ids, n_gen, gen_files = load_tokens(args.gen_dir)
    ref_ids, n_ref, ref_files = load_tokens(args.ref_dir)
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

    # ------------------------------------------------------------------
    # 4. Diversity / mode-collapse diagnostics. EMD only sees the pooled
    #    marginal, so a collapsed generator (one sequence repeated) can score a
    #    great EMD; these metrics measure the diversity EMD is blind to.
    # ------------------------------------------------------------------
    gen_div = diversity_metrics(gen_files)
    ref_div = diversity_metrics(ref_files)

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

    report_diversity(gen_div, ref_div, log)

    if log:
        print(f">> wandb: {wandb.run.url}")
        wandb.finish()


if __name__ == "__main__":
    main()
