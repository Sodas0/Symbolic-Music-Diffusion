"""Compute and save empirical per-category token priors + the H_uniform_exact(t)
lookup table from the training corpus.

One-off: training data is fixed, so the output is the same every run. Saving
to disk lets the training loop / D2-uniform-match calibration skip the data
pass. Prints a human-readable summary per category as it goes so the result
can be eyeballed for sanity.

Usage (from project root):
    python data/compute_uniform_entropy_priors.py
    python data/compute_uniform_entropy_priors.py --data-dir data/textro/train \
        --output data/uniform_entropy_priors.npz

Output schema (.npz):
    N_per_cat         (4,)  int    per-category corruptible vocab size
    H_Y_per_cat       (4,)  float  per-category empirical entropy (nats)
    p_Y_0..p_Y_3      (N_c,) float per-category token probability vector
    t_grid            (n_grid,) float
    H_uniform_table   (n_grid, 4) float  H_uniform_exact(t) per category
    category_starts   (4,)  int    tokenizer.<CAT>_IDS_START + 1
    category_maxs     (4,)  int    upper id of each category window
    num_files         (1,)  int    files iterated
    num_tokens        (4,)  int    valid-token count per category
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Project root on sys.path so we can import the in-repo modules.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import tokenizer  # noqa: E402
from dataloader import SymbolicMusicDataset  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

CATEGORY_NAMES = ["pitch", "velocity", "duration", "time_shift"]


def compute_empirical_priors(data_source, batch_size=32, num_workers=0):
    """Build per-category empirical token-frequency priors p_Y from training data.

    One pass over the data, counting tokens that fall inside each category's
    valid [start, max] window (PAD, the four mask ids, and OOV land outside
    every window and are skipped). Histogram index v ∈ [0, N_cat) corresponds
    to token id `category_starts[c] + v`. Returns counts, normalized priors,
    per-category entropy, and per-category corruptible vocab size.
    """
    category_starts = np.array([
        tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
        tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1,
    ])
    category_maxs = np.array([
        tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
        tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1,
    ])
    N_per_cat = category_maxs - category_starts + 1 # [4]

    counts = [np.zeros(int(N_per_cat[c]), dtype=np.int64) for c in range(4)] # [4, |Vocab|]

    # Agnostic to use as Dataset type or other iterable.
    if isinstance(data_source, Dataset):
        loader = DataLoader(data_source, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, drop_last=False)
    else:
        loader = data_source

    for batch in loader:
        ids = batch['input_ids'] if isinstance(batch, dict) else batch
        if torch.is_tensor(ids):
            ids_np = ids.detach().cpu().numpy().ravel()
        else:
            ids_np = np.asarray(ids).ravel()
        for c in range(4): # For each catagory
            lo, hi = int(category_starts[c]), int(category_maxs[c])
            in_cat = (ids_np >= lo) & (ids_np <= hi)
            if in_cat.any(): # Count occurences of each token separated by vocab catagory
                counts[c] += np.bincount(ids_np[in_cat] - lo,
                                         minlength=int(N_per_cat[c]))

    p_Y_per_cat = []
    H_Y_per_cat = np.zeros(4)
    for c in range(4):
        total = counts[c].sum()
        if total == 0:
            raise RuntimeError(
                f"category {c} ({CATEGORY_NAMES[c]}) had zero tokens across the "
                f"entire corpus — the data is malformed or the [start, max] "
                f"window is wrong."
            )
        p = counts[c] / total # division by total broadcasts over the tensor to get prob of each token
        p_Y_per_cat.append(p)
        H_Y_per_cat[c] = -np.sum(p * np.log(p + 1e-12)) # Definition of entropy + small normalizing factor

    return p_Y_per_cat, H_Y_per_cat, N_per_cat, counts


def H_uniform_exact(t, p_Y, H_Y):
    """Exact per-position H(Y_i | X_{t,i}) for the uniform-replacement kernel
    under an arbitrary prior p_Y, via H(Y|X_t) = H(Y) − H(X_t) + H(X_t|Y).
    See IansNotes/entropy-comparison-methodology.md for the derivation.

    Shapes:
        t    : scalar or array of arbitrary shape S (typically (n_grid,))
        p_Y  : (N,)  empirical prior for one category
        H_Y  : scalar — entropy of p_Y in nats

    Returns:
        H    : array of shape S (or scalar if t is scalar) — H_uniform_exact(t)
               for the given prior, in nats.
    """
    p_Y = np.asarray(p_Y, dtype=np.float64)
    N = p_Y.shape[0]
    t_arr = np.asarray(t, dtype=np.float64) # [S]

    # Broadcast t against p_Y to compute the mixture marginal p(X_t) per t:
    #   t_b   shape S + (1,)
    #   p_Xt  shape S + (N,)        (sum over last axis = 1 per t)
    t_b = np.expand_dims(t_arr, axis=-1) # inflate to [S, 1] to broadcast
    # There is a (prob of not replacing)*(baseline prob of value y) probability that Xt is
    # Xt because it was that way in Y + a (t/N) prob that it was because of a token replacement.
    p_Xt = (1.0 - t_b) * p_Y + t_b / N 
    #entropy calculation for Xt
    H_Xt = -np.sum(p_Xt * np.log(p_Xt + 1e-12), axis=-1)  # shape S

    # Prob of replacing a given token position with a particular token
    q_kernel = t_arr / N
    # Prob that a given token position has it's original value
    p_kernel = (1.0 - t_arr) + t_arr / N
    eps = 1e-12
    H_X_given_Y = (-p_kernel * np.log(p_kernel + eps) 
                   - (N - 1) * q_kernel * np.log(q_kernel + eps))

    # H_Y is scalar; H_Xt and H_X_given_Y are shape S → output is shape S.
    # H(Y | Xt) = H_Y - H_Xt + H_X_given_Y
    # derived from the mutual information identity.
    return H_Y - H_Xt + H_X_given_Y # [S]


def build_H_uniform_lookup(p_Y_per_cat, H_Y_per_cat, n_grid=200):
    """Precompute the H_uniform_exact(t) curve per category on a uniform t grid.

    Shapes:
        p_Y_per_cat   list of 4 arrays, each (N_c,)
        H_Y_per_cat   (4,)
        t_grid        (n_grid,)
        H_table       (n_grid, 4)  rows = t values, cols = categories
                                   (order: pitch, velocity, duration, time_shift)
    """
    t_grid = np.linspace(0.0, 1.0, n_grid)  # (n_grid,)

    # [n_grid, 4] table containing, entropy for each token Y at corruption level s 
    # for catagory c at H_table[s, c]
    H_table = np.stack(
        [H_uniform_exact(t_grid, p_Y_per_cat[c], H_Y=float(H_Y_per_cat[c]))
         for c in range(4)],
        axis=1,
    )  # (n_grid, 4)
    return t_grid, H_table


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path,
                   default=_REPO_ROOT / "data" / "textro" / "train",
                   help="Folder of tokenized .txt files (default: data/textro/train).")
    p.add_argument("--output", type=Path,
                   default=_REPO_ROOT / "data" / "uniform_entropy_priors.npz",
                   help="Destination .npz path.")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-grid", type=int, default=200,
                   help="Number of t samples on [0, 1] for the lookup table.")
    p.add_argument("--max-files", type=int, default=None,
                   help="Cap files for a quick smoke run (default: use all).")
    p.add_argument("--top-k", type=int, default=10,
                   help="How many most-frequent tokens to print per category.")
    return p.parse_args()


def print_category_summary(name, p_Y, H_Y, count, top_k, start_id):
    log_N = np.log(p_Y.shape[0])
    print(f"\n=== {name} ===")
    print(f"  N (corruptible ids):   {p_Y.shape[0]}")
    print(f"  observed tokens:       {count:,}")
    print(f"  H(Y_i) empirical:      {H_Y:.4f} nats   ({H_Y / np.log(2):.4f} bits)")
    print(f"  H(Y_i) uniform-prior:  {log_N:.4f} nats   ({log_N / np.log(2):.4f} bits)")
    print(f"  empirical / uniform:   {H_Y / log_N:.4f}   (1.0 == perfectly flat prior)")
    print(f"  top {top_k} tokens by frequency:")
    order = np.argsort(p_Y)[::-1][:top_k]
    for rank, v in enumerate(order, start=1):
        token_id = int(start_id) + int(v)
        name_str = tokenizer.itos.get(token_id, f"<id={token_id}>")
        print(f"    {rank:>2}. {name_str:<18}  p = {p_Y[v]:.4%}")


def print_H_uniform_samples(category_idx, p_Y, H_Y, sample_ts):
    name = CATEGORY_NAMES[category_idx]
    H_vals = H_uniform_exact(np.asarray(sample_ts), p_Y, H_Y=float(H_Y))
    print(f"\n  H_uniform_exact(t) for {name}:")
    print(f"    {'t':>6}   {'H (nats)':>10}   {'H₂(t) + t·H(Y)':>16}   {'gap':>8}")
    for t, H in zip(sample_ts, H_vals):
        # Closed-form upper bound for comparison.
        if 0 < t < 1:
            H2 = -t * np.log(t) - (1 - t) * np.log(1 - t)
        else:
            H2 = 0.0
        ub = H2 + t * H_Y
        gap = ub - H
        print(f"    {t:>6.3f}   {H:>10.4f}   {ub:>16.4f}   {gap:>8.4f}")


def print_outputs(args, dataset, results, sample_ts=None):
    """Human-readable summary of the run: config banner, per-category stats,
    and lookup-table summary. Pure stdout — skipping this call has no effect
    on the saved .npz."""
    if sample_ts is None:
        sample_ts = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]

    # Run config + dataset summary
    print(f"data dir:   {args.data_dir}")
    print(f"output:     {args.output}")
    print(f"seq_len:    {args.seq_len}")
    print(f"batch:      {args.batch_size}  (workers: {args.num_workers})")
    print(f"n_grid:     {args.n_grid}")
    print(f"vocab:      {tokenizer.VOCAB_SIZE} ids  (PAD={tokenizer.PAD_ID}, "
          f"MASK={tokenizer.MASK_IDs})")
    print(f"files:      {len(dataset):,}")

    # Per-category empirical summary + H_uniform sample table
    for c, name in enumerate(CATEGORY_NAMES):
        print_category_summary(name, results["p_Y_per_cat"][c],
                               results["H_Y_per_cat"][c],
                               int(results["totals"][c]),
                               args.top_k, int(results["cat_starts"][c]))
        print_H_uniform_samples(c, results["p_Y_per_cat"][c],
                                results["H_Y_per_cat"][c], sample_ts)

    # H_uniform lookup table summary
    t_grid = results["t_grid"]
    H_table = results["H_table"]
    print(f"\nH_uniform lookup table:")
    print(f"  t_grid:           {t_grid.shape}  [{t_grid[0]:.3f} .. {t_grid[-1]:.3f}]")
    print(f"  H_uniform_table:  {H_table.shape}")
    print(f"  per-category H range across t:")
    for c, name in enumerate(CATEGORY_NAMES):
        print(f"    {name:<11}  min={H_table[:, c].min():.4f}  "
              f"max={H_table[:, c].max():.4f}")


def main():
    args = parse_args()
    if not args.data_dir.is_dir():
        sys.exit(f"data dir not found: {args.data_dir}")

    # ----- Calculations -----
    dataset = SymbolicMusicDataset(str(args.data_dir), seq_len=args.seq_len)
    if args.max_files is not None and args.max_files < len(dataset):
        dataset.files = dataset.files[:args.max_files]

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, drop_last=False,
                        pin_memory=False)
    wrapped = tqdm(loader, desc="counting tokens", unit="batch")

    p_Y_per_cat, H_Y_per_cat, N_per_cat, counts_per_cat = compute_empirical_priors(wrapped)
    totals = np.array([int(c.sum()) for c in counts_per_cat], dtype=np.int64)

    cat_starts = np.array([
        tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
        tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1,
    ])
    cat_maxs = np.array([
        tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
        tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1,
    ])

    t_grid, H_table = build_H_uniform_lookup(
        p_Y_per_cat, H_Y_per_cat, n_grid=args.n_grid,
    )

    results = {
        "p_Y_per_cat": p_Y_per_cat,
        "H_Y_per_cat": H_Y_per_cat,
        "N_per_cat":   N_per_cat,
        "totals":      totals,
        "cat_starts":  cat_starts,
        "cat_maxs":    cat_maxs,
        "t_grid":      t_grid,
        "H_table":     H_table,
    }

    # ----- Printing -----
    print_outputs(args, dataset, results)

    # ----- Saving results -----
    save_payload = {
        "N_per_cat":       results["N_per_cat"].astype(np.int64),
        "H_Y_per_cat":     results["H_Y_per_cat"].astype(np.float64),    # used at runtime
        "t_grid":          results["t_grid"].astype(np.float64),          # used at runtime
        "H_uniform_table": results["H_table"].astype(np.float64),         # used at runtime
        "category_starts": results["cat_starts"].astype(np.int64),
        "category_maxs":   results["cat_maxs"].astype(np.int64),
        "num_files":       np.array([len(dataset)], dtype=np.int64),
        "num_tokens":      results["totals"].astype(np.int64),
        "computed_at":     np.array(
            [datetime.now().isoformat(timespec="seconds")], dtype=object),
        "data_dir":        np.array([str(args.data_dir)], dtype=object),
    }
    for c in range(4):
        save_payload[f"p_Y_{c}"] = results["p_Y_per_cat"][c].astype(np.float64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **save_payload)
    print(f"\nsaved -> {args.output}")
    print("done.")


if __name__ == "__main__":
    main()
