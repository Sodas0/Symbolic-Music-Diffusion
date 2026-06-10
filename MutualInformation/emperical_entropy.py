"""Empirical (sample-based) entropy & mutual information for the corruptors.

Estimates per-token entropy and mutual information for each corruptor directly
from corrupted samples, and plots the empirical MI-vs-t curves.

Quantities (all per-token, in NATS):
    channel_entropy(original, corrupted) -> H(X_t | Y)   (entropy injected by
                                            the channel, given the clean token)
    marginal_entropy(corrupted)          -> H(X_t)        (entropy of the
                                            corrupted token distribution)
    mutual_information(original, corrupted) = H(X_t) - H(X_t | Y) = I(Y; X_t)

How the estimate is formed
--------------------------
Each token position is one sample. A position's CATEGORY is its index mod 4 --
the token layout is a fixed (pitch, velocity, duration, time_shift) cycle, one
note = 4 tokens (verified against the data) -- which stays correct even when the
corrupted sequence holds <MASK> tokens (a value-based lookup would not). PAD
positions (id == PAD_ID) are dropped.

Entropies are computed PER CATEGORY and then averaged over the four categories
(weighted by valid token count). We do NOT pool all tokens into one histogram:
pooling would add a spurious log(4) "which category" term (a corrupted pitch is
still a pitch, so the category is never destroyed), which would stop MI from
reaching 0 at t=1. The per-category average measures the within-category
information, which is the quantity of interest.

Small-sample entropy is biased low, so we add the Miller-Madow correction
H_MM = H_plugin + (K_obs - 1) / (2n) by default (`correction=True`). It is a
cheap first-order debias; the residual bias is similar across corruptors so the
cross-method comparison is unaffected either way.

Sample-size caveat (why we pool sequences into GROUPS)
------------------------------------------------------
The marginal alphabet is ~128, but the JOINT (Y, X_t) alphabet is up to
128 x 128 ~ 16k cells, and you cannot estimate a joint entropy larger than
log(n). One sequence gives only ~256 tokens/category, which caps H(X_t | Y) and
inflates MI by ~1.9 nats exactly where the kernel mixes most (uniform / D3PM at
high t). So each MI estimate pools a GROUP of sequences (default 128); the bias
shrinks from ~1.9 nats at group_size=1 to ~0.05 at 128. The std across groups
still gives the error band. group_size=1 recovers the literal per-sequence
estimate but is heavily biased at high t -- use it only diagnostically.

Run the self-checks / regenerate the figure (from the repo root):
    python MutualInformation/emperical_entropy.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Repo root on sys.path so the in-repo modules import when run from anywhere.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import tokenizer  # noqa: E402
import corruptors  # noqa: E402
import gaussian_corruptors as gc  # noqa: E402
from dataloader import SymbolicMusicDataset  # noqa: E402

PAD_ID = tokenizer.PAD_ID
N_CATEGORIES = 4
CATEGORY_NAMES = ["pitch", "velocity", "duration", "time_shift"]
DEFAULT_T_VALS = np.round(np.linspace(0.0, 1.0, 11), 2)   # 0.0, 0.1, ..., 1.0
_DEFAULT_TRAIN_DIR = str(_REPO_ROOT / "data" / "textro" / "train")


# ---------------------------------------------------------------------------
# Low-level entropy helpers (nats)
# ---------------------------------------------------------------------------
def _to_np(a):
    # Move torch tensors to CPU numpy; pass numpy/lists straight through.
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def _plugin_entropy(counts, correction=True):
    """Shannon entropy of a count vector, optional Miller-Madow debias."""
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts > 0]                     # keep observed symbols only (0*log0 = 0)
    n = counts.sum()                                # total number of observations
    if n <= 0:
        return 0.0                                  # empty input -> zero entropy
    p = counts / n                                  # empirical probability of each symbol
    H = float(-(p * np.log(p)).sum())               # plug-in Shannon entropy (nats)
    if correction:
        H += (counts.size - 1) / (2.0 * n)          # Miller-Madow small-sample debias
    return H


def _conditional_entropy(y, x, correction=True):
    """H(X | Y) over paired samples (y_i, x_i) via H(Y, X) - H(Y)."""
    # Count each distinct (original, corrupted) pair -> the joint distribution.
    _, joint_counts = np.unique(np.stack([y, x], axis=1), axis=0, return_counts=True)
    # Count each distinct original value -> the marginal distribution of Y.
    _, y_counts = np.unique(y, return_counts=True)
    # Chain rule: H(X | Y) = H(Y, X) - H(Y).
    return _plugin_entropy(joint_counts, correction) - _plugin_entropy(y_counts, correction)


def _category_labels(n_rows, seq_len):
    """Per-position category id (index mod 4), flattened for an [n_rows, L] batch."""
    # One row's category pattern: position index mod 4 (pitch/vel/dur/tshift cycle).
    col = np.arange(seq_len) % N_CATEGORIES
    # Repeat that pattern for every row, then flatten to align with raveled tokens.
    return np.broadcast_to(col, (n_rows, seq_len)).ravel()


# ---------------------------------------------------------------------------
# 1 & 2: the two requested entropy estimators
# ---------------------------------------------------------------------------
def channel_entropy(original, corrupted, correction=True, per_category=False):
    """Empirical H(X_t | Y): entropy of the corrupted token given the original.

    `original` / `corrupted` are matched token-id sequences (1-D [L]) or batches
    ([B, L]); every position is a sample. Returns the per-token conditional
    entropy in nats, averaged over the four categories (or the length-4
    per-category vector if `per_category=True`).
    """
    # Accept torch tensors or numpy; work in numpy from here on.
    o = _to_np(original); x = _to_np(corrupted)
    # Normalize to 2-D [n_sequences, L] so a single 1-D sequence and a batch
    # are handled the same way (a lone sequence becomes one row).
    o = o.reshape(-1, o.shape[-1]); x = x.reshape(-1, x.shape[-1])
    # Tag every position with its category (0..3) from its column index mod 4.
    cats = _category_labels(*o.shape)
    # Flatten both grids to 1-D: each entry is now one (original, corrupted) pair.
    of, xf = o.ravel(), x.ravel()
    # Mark real positions; PAD (the right-side padding) is excluded from counts.
    valid = of != PAD_ID                                  # drop PAD positions

    # Per-category conditional entropy H[c] and how many tokens fed it w[c].
    H = np.zeros(N_CATEGORIES)
    w = np.zeros(N_CATEGORIES)
    for c in range(N_CATEGORIES):
        # Select this category's real positions (right category AND not PAD).
        m = valid & (cats == c)
        if m.any():                                       # skip empty categories
            # Estimate H(X_t | Y) from this category's (original, corrupted) pairs.
            H[c] = _conditional_entropy(of[m], xf[m], correction)
            # Token count for this category, used to weight the average below.
            w[c] = m.sum()
    # Optionally return the four per-category values instead of one number.
    if per_category:
        return H
    # Combine categories into one per-token figure, weighted by token count
    # (guard against an all-PAD input, which would have zero total weight).
    return float(np.average(H, weights=w)) if w.sum() > 0 else 0.0


def marginal_entropy(corrupted, correction=True, per_category=False):
    """Empirical H(X_t): entropy of a single token sequence's distribution.

    `corrupted` is a 1-D [L] sequence or [B, L] batch. Returns the per-token
    marginal entropy in nats, averaged over the four categories (or the
    length-4 per-category vector if `per_category=True`). <MASK> tokens are
    counted as ordinary output symbols; only PAD positions are dropped.
    """
    # Accept torch tensors or numpy; normalize to 2-D [n_sequences, L].
    x = _to_np(corrupted)
    x = x.reshape(-1, x.shape[-1])
    # Category (0..3) of every position, flattened to match the raveled tokens.
    cats = _category_labels(*x.shape)
    # Flatten to 1-D: one corrupted token per entry.
    xf = x.ravel()
    # Drop PAD positions; <MASK> ids are genuine outputs and stay counted.
    valid = xf != PAD_ID

    # Per-category marginal entropy H[c] and how many tokens fed it w[c].
    H = np.zeros(N_CATEGORIES)
    w = np.zeros(N_CATEGORIES)
    for c in range(N_CATEGORIES):
        # Select this category's real positions (right category AND not PAD).
        m = valid & (cats == c)
        if m.any():                                       # skip empty categories
            # Tally how often each token value occurs in this category.
            _, counts = np.unique(xf[m], return_counts=True)
            # Entropy of that token-frequency distribution.
            H[c] = _plugin_entropy(counts, correction)
            # Token count for this category, used to weight the average below.
            w[c] = m.sum()
    # Optionally return the four per-category values instead of one number.
    if per_category:
        return H
    # Combine categories into one per-token figure, weighted by token count
    # (guard against an all-PAD input, which would have zero total weight).
    return float(np.average(H, weights=w)) if w.sum() > 0 else 0.0


def mutual_information(original, corrupted, correction=True, per_category=False):
    """Empirical I(Y; X_t) = H(X_t) - H(X_t | Y), per token in nats."""
    # H(X_t): total uncertainty in the corrupted token.
    marg = marginal_entropy(corrupted, correction, per_category)
    # H(X_t | Y): uncertainty that remains once the original is known.
    chan = channel_entropy(original, corrupted, correction, per_category)
    # Their difference is the information the corrupted token shares with the original.
    return marg - chan


# ---------------------------------------------------------------------------
# 3: sample, corrupt over a t-sweep, return per-sample MI
# ---------------------------------------------------------------------------
def sample_corruptor_mutual_information(
        corruptor, n_samples=12, group_size=128, t_vals=None, dataset=None,
        seed=0, correction=True, normalize=False, samples=None, **corruptor_kwargs):
    """Draw sequences, corrupt them at each t, and return per-group MI.

    Each MI estimate pools `group_size` sequences (see the module docstring on
    why per-sequence MI is too biased at high t); `n_samples` such groups give
    the spread for an error band.

    Args:
        corruptor:  a corruptor fn (batch, attention_masks, t_val=..., **kw) ->
                    (corrupt_batch, _, _). e.g. corruptors.UniformCorruption,
                    gc.GaussianCorruptionDenseBase, gc.D3PMGaussianCorruption.
        n_samples:  number of groups = number of MI estimates returned.
        group_size: sequences pooled per MI estimate (1 = literal per-sequence,
                    biased at high t).
        t_vals:     iterable of conditioning levels (default 0.0, 0.1, ..., 1.0).
        dataset:    a SymbolicMusicDataset (default: the training split).
        seed:       RNG seed for which sequences are drawn (reproducible).
        normalize:  if True, divide each group's MI by that group's clean-data
                    entropy H(Y), giving the fraction of information preserved
                    in [0, 1] (1 = all preserved, 0 = none). The denominator is
                    t-independent (the clean data), so every t shares it.
        samples:    optional pre-fetched (input_ids, attention_mask) for at least
                    n_samples*group_size sequences, reused across corruptors.
        **corruptor_kwargs: forwarded to the corruptor (e.g. variant="D1",
                    match="mask").

    Returns:
        t_vals: float ndarray (T,)
        mi:     ndarray (n_groups, T) of per-group mutual information -- nats/token,
                or the [0, 1] preserved fraction if normalize=True.
    """
    # Resolve the t-sweep and the total number of sequences we need.
    t_vals = DEFAULT_T_VALS if t_vals is None else np.asarray(t_vals, dtype=float)
    need = n_samples * group_size

    if samples is None:
        # No pre-fetched batch: draw `need` random sequences from the dataset.
        if dataset is None:
            dataset = SymbolicMusicDataset(_DEFAULT_TRAIN_DIR)
        rng = np.random.default_rng(seed)             # reproducible draw for this seed
        idx = rng.choice(len(dataset), size=min(need, len(dataset)), replace=False)
        ids = torch.stack([dataset[int(i)]["input_ids"] for i in idx])
        attn = torch.stack([dataset[int(i)]["attention_mask"] for i in idx])
    else:
        ids, attn = samples                           # reuse the caller's shared sequences

    n_groups = ids.shape[0] // group_size           # whole groups only
    # Per-group clean-data entropy H(Y), the t-independent normalizer (so the
    # no-noise methods land at exactly 1.0 at t=0).
    if normalize:
        denom = np.array([marginal_entropy(ids[g * group_size:(g + 1) * group_size], correction)
                          for g in range(n_groups)])

    mi = np.zeros((n_groups, t_vals.shape[0]))        # one MI estimate per (group, t)
    for j, t in enumerate(t_vals):
        # Corrupt every sequence once at this level (same t for all 4 categories).
        corrupt = corruptor(ids, attn, t_val=[float(t)] * 4, **corruptor_kwargs)[0]
        for g in range(n_groups):
            sl = slice(g * group_size, (g + 1) * group_size)   # this group's rows
            # Pool the group's sequences for one low-bias MI estimate.
            val = mutual_information(ids[sl], corrupt[sl], correction)
            # Scale to the [0, 1] preserved fraction if requested.
            mi[g, j] = val / denom[g] if normalize else val
    return t_vals, mi


# ---------------------------------------------------------------------------
# 4: one MI curve per corruptor, mean +/- std over samples
# ---------------------------------------------------------------------------
# (label, corruptor callable, kwargs) for the default cross-method comparison.
DEFAULT_CORRUPTORS = [
    ("masking",          corruptors.MaskingCorruption,        {}),
    ("uniform",          corruptors.UniformCorruption,        {}),
<<<<<<< HEAD
    ("MelodicLog",       corruptors.MelodicLogCorruption,     {}),
    ("OldMelodicLog",    corruptors.OldMelodicLogCorruption,  {}),
    ("OG-gaussian",      gc.OGDiscreteGaussianCorruption,     {}),
    ("dense-D1",         gc.GaussianCorruptionDenseBase,      {"variant": "D1"}),
    ("dense-D2-mask",    gc.GaussianCorruptionDenseBase,      {"variant": "D2", "match": "mask"}),
    ("dense-D2-uniform", gc.GaussianCorruptionDenseBase,      {"variant": "D2", "match": "uniform"}),
    ("D3PM-linear",      gc.D3PMGaussianCorruption,           {}),
=======
    # ("OG-gaussian",      gc.OGDiscreteGaussianCorruption,     {}),
    # ("dense-D1",         gc.GaussianCorruptionDenseBase,      {"variant": "D1"}),
    # ("dense-D2-mask",    gc.GaussianCorruptionDenseBase,      {"variant": "D2", "match": "mask"}),
    # ("dense-D2-uniform", gc.GaussianCorruptionDenseBase,      {"variant": "D2", "match": "uniform"}),
    ("D3PM-default",      gc.D3PMGaussianCorruption,           {}),
>>>>>>> origin
    ("D3PM-mask",        gc.D3PMGaussianCorruption,           {"match": "mask"}),
    ("D3PM-uniform",     gc.D3PMGaussianCorruption,           {"match": "uniform"}),
]


def plot_mutual_information_curves(
        corruptor_specs=None, n_samples=12, group_size=128, t_vals=None,
        dataset=None, seed=0, correction=True, normalize=True, outfile=None):
    """Run the t-sweep for every corruptor and plot mean +/- std MI vs t.

    All corruptors are evaluated on the SAME drawn sequences (sampled once) so
    the curves are directly comparable. `n_samples` groups of `group_size`
    pooled sequences give the mean and the error band. With normalize=True
    (default) the y-axis is the fraction of information preserved I(Y;X_t)/H(Y)
    in [0, 1]; with normalize=False it is raw MI in nats/token. Returns
    (fig, results, outfile) where results maps label -> (t_vals, mean, std).

    The error band is drawn at +/- 3 std (the raw std is ~0.01-0.03, thinner
    than the line, because each estimate pools `group_size` sequences); 3 std
    makes the genuine spread visible without misrepresenting it.
    """
    # Fall back to the default corruptor list / t-sweep when not supplied.
    corruptor_specs = DEFAULT_CORRUPTORS if corruptor_specs is None else corruptor_specs
    t_vals = DEFAULT_T_VALS if t_vals is None else np.asarray(t_vals, dtype=float)

    # Sample the evaluation sequences ONCE, shared across all corruptors.
    if dataset is None:
        dataset = SymbolicMusicDataset(_DEFAULT_TRAIN_DIR)
    rng = np.random.default_rng(seed)
    need = min(n_samples * group_size, len(dataset))   # cap at dataset size
    idx = rng.choice(len(dataset), size=need, replace=False)
    ids = torch.stack([dataset[int(i)]["input_ids"] for i in idx])
    attn = torch.stack([dataset[int(i)]["attention_mask"] for i in idx])

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    results = {}
    band = 3.0          # plot +/- band*std so the (tiny) spread is visible
    for label, fn, kw in corruptor_specs:
        # MI curve for this corruptor on the shared sequences (per-group values).
        _, mi = sample_corruptor_mutual_information(
            fn, group_size=group_size, t_vals=t_vals, correction=correction,
            normalize=normalize, samples=(ids, attn), **kw)
        mean, std = mi.mean(axis=0), mi.std(axis=0)   # average + spread across groups
        results[label] = (t_vals, mean, std)
        line, = ax.plot(t_vals, mean, marker="o", markersize=3, label=label)  # mean curve
        ax.fill_between(t_vals, mean - band * std, mean + band * std,          # error band
                        alpha=0.2, color=line.get_color())

    ax.set_xlabel("conditioning level  t")
    if normalize:
        # Normalized: y-axis is the preserved fraction, naturally in [0, 1].
        ax.set_ylabel("fraction of information preserved   I(Y; X_t) / H(Y)")
        ax.set_ylim(-0.02, 1.05)
        kind = "normalized MI"
    else:
        # Raw: y-axis is mutual information in nats per token.
        ax.set_ylabel("empirical mutual information  I(Y; X_t)   [nats / token]")
        kind = "per-token MI"
    ax.set_title(f"Empirical {kind} vs t   "
                 f"(mean ± {band:g} std over {mi.shape[0]} groups of {group_size} seqs)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()

    # Default to a PNG beside this module unless the caller gives a path.
    if outfile is None:
        outfile = str(_REPO_ROOT / "MutualInformation" / "mi_curves.png")
    fig.savefig(outfile, dpi=150)
    return fig, results, outfile


# ===========================================================================
# Self-check: empirical sanity properties, then regenerate the figure.
# ===========================================================================
if __name__ == "__main__":
    os.chdir(_REPO_ROOT)                       # so the relative data path resolves
    torch.manual_seed(1)

    # ---- Sanity check on a pooled sample -------------------------------------
    # At t=0 corruption is (near-)identity, so H(X_t|Y) ~ 0 and MI ~ H(Y); MI
    # should then fall as t rises. Pool many sequences for a low-bias estimate.
    print("=== Empirical sanity check (pooled over many sequences) ===")
    ds = SymbolicMusicDataset(_DEFAULT_TRAIN_DIR)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), size=300, replace=False)
    ids = torch.stack([ds[int(i)]["input_ids"] for i in idx])
    attn = torch.stack([ds[int(i)]["attention_mask"] for i in idx])

    print(f"  {'method':<16} {'MI(t=0)':>8} {'MI(t=0.5)':>10} {'MI(t=1)':>8}")
    worst_increase = 0.0
    for label, fn, kw in DEFAULT_CORRUPTORS:
        # Pooled MI at three levels; corruption is applied to all 300 sequences.
        mis = [mutual_information(ids, fn(ids, attn, t_val=[t] * 4, **kw)[0])
               for t in (0.0, 0.5, 1.0)]
        # MI should be non-increasing in t -- track the largest upward step.
        worst_increase = max(worst_increase, mis[1] - mis[0], mis[2] - mis[1])
        print(f"  {label:<16} {mis[0]:>8.3f} {mis[1]:>10.3f} {mis[2]:>8.3f}")
    assert worst_increase < 0.02, \
        f"MI not monotonically decreasing in t (largest increase {worst_increase:.3f})"
    print("  [ok] MI is (non-strictly) decreasing in t for every corruptor.")

    # ---- Regenerate the cross-method figure (normalized 0..1) ----------------
    print("\n=== Plotting normalized MI curves for all corruptors ===")
    fig, results, outfile = plot_mutual_information_curves(
        n_samples=12, seed=0, normalize=True)   # group_size from the function default
    print(f"  saved figure -> {outfile}")
    print(f"  preserved fraction I(Y;X_t)/H(Y)   (std across groups in parens)")
    print(f"  {'method':<16} {'t=0':>13} {'t=0.5':>13} {'t=1':>13}")
    for label, (tv, mean, std) in results.items():
        cell = lambda k: f"{mean[k]:.3f}({std[k]:.3f})"
        print(f"  {label:<16} {cell(0):>13} {cell(5):>13} {cell(10):>13}")
    print("\nDone.")
