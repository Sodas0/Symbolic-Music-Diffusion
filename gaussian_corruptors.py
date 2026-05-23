import math

import tokenizer
import dataloader

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def OGDiscreteGaussianCorruption(batch, attention_masks):
    batch_size = batch.shape[0]

    # hyperparameter: gaussian_standard_deviations
    # for each item in the batch, this holds a collection of 4 standard deviations
    # each value is randomly chosen from between 0 and [num_tokens_for_attribute].
    # Ie. for pitch, this would be between 0 and ((tokenizer.VELOCITY_IDS_START - 1) - (tokenizer.PITCH_IDS_START + 1))
    # These values will be used to parameterize each of the gaussians for each catagory
    # later on.
    # (constructed below, once `category_starts` / `category_maxs` exist, since
    # `num_tokens_for_attribute` is just `category_maxs - category_starts`.)

    # For each sequence in the batch, create 4 masks: 1 for each attribute
    # - mask 1: pitch (values between 1 and 129)
    # - mask 2: velocity (values between 130 and 258)
    # - mask 3: duration (values between 259 and 365)
    # - mask 4: time shift (values between 366 and 473)
    # (These values can be derived from tokenizer.[attribute]_IDS_START) instead of hard-coded
    #
    # Vectorized: classify each token into a category id in {0,1,2,3} via
    # torch.bucketize over the per-category low ids. category_starts uses
    # tokenizer.<CAT>_IDS_START + 1 (i.e. the first real token of each
    # category, skipping the per-category mask token) so mask tokens land
    # outside their assigned [start, max] window and get treated like PAD --
    # passed through unchanged. Bound tables live on `batch.device` to avoid
    # host->device copies in the training hot path.
    category_starts = torch.tensor(
        [tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
         tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1],
        device=batch.device,
    )
    category_maxs = torch.tensor(
        [tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
         tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1],
        device=batch.device,
    )
    # right=True maps id x to the largest i with category_starts[i] <= x.
    # Tokens outside any window (PAD, mask ids, OOV) land in a neighbouring
    # bucket and are filtered out by `valid` below.
    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    # gather per-position bounds once; reused for both `valid` and the clamp.
    min_bounds = category_starts[cat_idx]  # shape: [batch_size, seq_len]
    max_bounds = category_maxs[cat_idx]    # shape: [batch_size, seq_len]
    # only tokens that are non-PAD AND inside their assigned [min, max] window
    # get corrupted. This automatically skips the 4 mask token ids (each sits
    # one below its category's `min`).
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds)  # shape: [batch_size, seq_len], dtype: bool

    # Build the per-(sample, category) std deviations described by the
    # `gaussian_standard_deviations` comment at the top of the function: one
    # uniform draw in [0, num_tokens_for_attribute) per (sample, category)
    # pair, where the per-category upper bound is just the size of the
    # corruptable id range, i.e. `category_maxs - category_starts`.
    # Note: torch.rand is uniform sampling
    gaussian_standard_deviations = (
        torch.rand(batch_size, category_starts.numel(), device=batch.device)
        * ((category_maxs - category_starts)/2).float()
    )  # shape: [batch_size, 4]

    # Sample from a gaussian at every position in the sequence, then we scale each 
    # sample by the std for the catagory of that position.
    # Later we will also discard mask and pad tokens by only applying where "valid"
    per_position_std = torch.gather(gaussian_standard_deviations, dim=1, index=cat_idx)  # shape: [batch_size, seq_len]
    samples = torch.randn(batch.shape, device=batch.device) * per_position_std

    # Round each gaussian sample to the nearest integer.
    rounded = torch.round(samples).long()
    # zero out samples on PAD / out-of-vocab / mask positions so they neither
    # shift tokens nor contribute to the per-category sums
    rounded = torch.where(valid, rounded, torch.zeros_like(rounded))

    # Add one of these gaussian samples to each mask index, thus increasing/decreasing the
    # token id by the gaussian sample's value. However, we also prevent the token from chaning
    # catagories via a min and max possible value for each token based on type (which can be infered
    # based on what mask is being used). The min value for each catagory is as follows:
    # pitch min = tokenizer.PITCH_IDS_START + 1 (we don't allow it to select the mask token, thus the +1)
    # Similarly for the other catagrories: [catagory] min = [catagory]_IDS_START + 1
    # The max values can be similarly infered, ie. max val for pitch = VELOCITY_IDS_START - 1
    # For time shift, the max value is simply the end of the vocabulary.
    #
    # Vectorized clamp: bounds were already gathered above (and used for
    # `valid`), so this is one fused clamp + where instead of a per-category
    # loop. Mask tokens are non-`valid`, so `corrupt_batch` keeps the original
    # value at those positions.
    shifted = torch.clamp(batch + rounded, min=min_bounds, max=max_bounds)
    corrupt_batch = torch.where(valid, shifted, batch)

    # For each catagory we track sum(|change actually applied|) per sample --
    # i.e. the post-clamp absolute delta, not the raw sampled noise. At a
    # category boundary the clamp can shrink the magnitude of the change (e.g.
    # noise of -10 on a token sitting 3 above its category min produces
    # |delta| = 3, not 10), so this reports the change the model actually
    # observes. PAD / mask / OOV positions contribute |delta| = 0 because
    # corrupt_batch == batch there. One fused scatter_add along the seq dim,
    # keyed by each token's category id.
    applied_abs_delta = (corrupt_batch - batch).abs()
    abs_delta_sums = torch.zeros(
        batch_size, category_starts.numel(), dtype=torch.long, device=batch.device,
    )
    abs_delta_sums.scatter_add_(dim=1, index=cat_idx, src=applied_abs_delta)  # shape: [batch_size, 4]

    # Normalize the std deviations to [0, 1) before returning. This way these can be used
    # as t values for feeding the model.
    normalized_gaussian_standard_deviations = (
        gaussian_standard_deviations / (category_maxs - category_starts).float()
    )

    # Finally, we return:
    #   - corrupt_batch:                the batch with rounded gaussian noise applied
    #   - abs_delta_sums:               sum of |change actually applied| per (sample, category)
    #   - gaussian_standard_deviations: per-(sample, category) std used for the noise,
    #                                   normalized to [0, 1) by dividing by category width
    return corrupt_batch, abs_delta_sums, normalized_gaussian_standard_deviations



def solve_std(t):
    """Solve for the Gaussian std σ that produces a target change fraction `t`.

    For X ~ N(0, σ²), round(X) is the nearest integer; round(X) = 0 iff
    X ∈ (-½, ½). Hence
        P(round(X) = 0) = erf(0.5 / (σ·√2))
        P(round(X) ≠ 0) = 1 − erf(0.5 / (σ·√2))
    Setting the latter equal to `t` and inverting:
        σ = 0.5 / (√2 · erfinv(1 − t))

    Used by PositionBasedDiscreteGaussianCorruption to make the per-(sample,
    category) noise level interpretable as "expected fraction of positions
    whose discretized value changes," matching the parameterization of
    UniformCorruption and MaskingCorruption.

    Edge cases:
      t = 0  → erfinv(1) = +∞ → σ = 0           (no noise applied; exact)
      t → 1  → erfinv(0) = 0 → σ → ∞            (clamped below 1 to keep
                                                  σ finite; the clamp's
                                                  upper bound is 1 − 1e−6)

    Args:
        t: target change fraction in [0, 1]. Scalar (Python float / int) or
           torch.Tensor of arbitrary shape.
    Returns:
        σ as a torch.Tensor with the same shape as the (broadcasted) input.
    """
    if not torch.is_tensor(t):
        t = torch.as_tensor(t, dtype=torch.float32)
    # Clamp away from 1 so erfinv(1 − t) stays > 0 and σ stays finite.
    # t == 0 is fine: erfinv(1) → +∞ → σ → 0, which is exactly the "no noise"
    # endpoint we want.
    t = t.clamp(min=0.0, max=1.0 - 1e-6)
    return 0.5 / (math.sqrt(2.0) * torch.special.erfinv(1.0 - t))


_UNIFORM_PRIORS_DEFAULT_PATH = "data/uniform_entropy_priors.npz"
_PRIORS_BY_DEVICE = {}
def load_uniform_entropy_priors(path=_UNIFORM_PRIORS_DEFAULT_PATH, device=None):
    """Load the precomputed empirical priors and H_uniform_exact(t) lookup
    table generated by `data/compute_uniform_entropy_priors.py`.

    The .npz holds per-category empirical token frequencies (`p_Y_0..p_Y_3`),
    `H_Y_per_cat`, `N_per_cat`, and a `(n_grid, 4)` `H_uniform_table` over
    `t_grid`. D4's uniform-match σ schedule indexes this table at runtime
    instead of recomputing the O(N) decomposition every step.

    Args:
        path: path to the .npz file.
        device: optional torch device for the returned tensors.

    Returns:
        dict with torch tensors:
            t_grid           (n_grid,)      float
            H_uniform_table  (n_grid, 4)    float, category order:
                                            pitch, velocity, duration, time_shift
            H_Y_per_cat      (4,)           float
            N_per_cat        (4,)           long
    """
    data = np.load(path, allow_pickle=True)
    to_tensor = lambda a, dtype: torch.as_tensor(a, dtype=dtype, device=device)
    return {
        "t_grid":          to_tensor(data["t_grid"],          torch.float32),
        "H_uniform_table": to_tensor(data["H_uniform_table"], torch.float32),
        "H_Y_per_cat":     to_tensor(data["H_Y_per_cat"],     torch.float32),
        "N_per_cat":       to_tensor(data["N_per_cat"],       torch.long),
    }


def _get_priors(device):
    """Lazy per-device cache of the loaded empirical priors. The .npz is read
    once per (process, device) on first use; subsequent calls return the
    cached tensors. Data is tiny (~1 KB) so this is just to avoid repeated
    file I/O and host→device copies on every forward pass."""
    key = torch.device(device) if device is not None else torch.device("cpu")
    if key not in _PRIORS_BY_DEVICE:
        _PRIORS_BY_DEVICE[key] = load_uniform_entropy_priors(device=key)
    return _PRIORS_BY_DEVICE[key]


def solve_std_info(t, match="mask"):
    """
    Args:
        t:     torch.Tensor of shape (..., 4). The trailing-4 axis is per
               category in the fixed order (pitch, velocity, duration,
               time_shift). Values in [0, 1].
        match: "mask" or "uniform".

    Returns:
        σ as a torch.Tensor with the same shape as t.
    """
    # Algebra: we want σ such that the continuous-Gaussian per-position
    # differential entropy equals the discrete reference H_target. Starting
    # from the standard Gaussian differential entropy formula:
    #     ½ · log(2πe · σ²) = H_target
    #     log(2πe · σ²)     = 2 · H_target
    #     log(2πe) + 2·log σ = 2 · H_target
    #     log σ             = H_target − ½ · log(2πe)
    #     σ                 = exp(H_target − ½ · log(2πe))
    # We precompute log_norm = ½ · log(2πe) once, so the final return is just
    #     σ = exp(H_target − log_norm).
    if not torch.is_tensor(t):
        t = torch.as_tensor(t, dtype=torch.float32)
    priors = _get_priors(t.device)
    log_norm = 0.5 * math.log(2.0 * math.pi * math.e)  # ½ · log(2πe), constant

    if match == "mask":
        # H_Y_per_cat shape (4,) broadcasts against t's trailing-4 axis.
        H_target = t * priors["H_Y_per_cat"]
    elif match == "uniform":
        # Linear interpolate H_uniform_exact along the uniformly-spaced t_grid.
        H_table = priors["H_uniform_table"]                  # (n_grid, 4)
        n_grid = H_table.shape[0]
        idx_float = t.clamp(0.0, 1.0) * (n_grid - 1) # Map the [0,1] values to indcies
        # convert to ints and clamp to leave room for high and low values
        idx_low = idx_float.long().clamp_(0, n_grid - 2) # Size: [4]
        frac = idx_float - idx_low.to(t.dtype) # distance of t from the index below our t value
        # Advanced indexing: cat_idx (4,) broadcasts against idx_low (..., 4),
        # selecting H_table[idx_low[..., c], c] per category.
        cat_idx = torch.arange(H_table.shape[1], device=t.device)
        H_low  = H_table[idx_low,     cat_idx]                # (..., 4)
        H_high = H_table[idx_low + 1, cat_idx]                # (..., 4)
        # average the entropy of the values below and above the t value weighted by distance to get
        # our interpolated target
        H_target = H_low * (1.0 - frac) + H_high * frac 
    else:
        raise ValueError(f"match must be 'mask' or 'uniform', got {match!r}")

    return torch.exp(H_target - log_norm)


def GaussianCorruptionDenseBase(batch, attention_masks, variant = "D1", match = None):
    batch_size = batch.shape[0]

    # hyperparameter: gaussian_standard_deviations
    # for each item in the batch, this holds a collection of 4 standard deviations
    # each value is randomly chosen from between 0 and [num_tokens_for_attribute].
    # Ie. for pitch, this would be between 0 and ((tokenizer.VELOCITY_IDS_START - 1) - (tokenizer.PITCH_IDS_START + 1))
    # These values will be used to parameterize each of the gaussians for each catagory
    # later on.
    # (constructed below, once `category_starts` / `category_maxs` exist, since
    # `num_tokens_for_attribute` is just `category_maxs - category_starts`.)

    # For each sequence in the batch, create 4 masks: 1 for each attribute
    # - mask 1: pitch (values between 1 and 129)
    # - mask 2: velocity (values between 130 and 258)
    # - mask 3: duration (values between 259 and 365)
    # - mask 4: time shift (values between 366 and 473)
    # (These values can be derived from tokenizer.[attribute]_IDS_START) instead of hard-coded
    #
    # Vectorized: classify each token into a category id in {0,1,2,3} via
    # torch.bucketize over the per-category low ids. category_starts uses
    # tokenizer.<CAT>_IDS_START + 1 (i.e. the first real token of each
    # category, skipping the per-category mask token) so mask tokens land
    # outside their assigned [start, max] window and get treated like PAD --
    # passed through unchanged. Bound tables live on `batch.device` to avoid
    # host->device copies in the training hot path.
    category_starts = torch.tensor(
        [tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
         tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1],
        device=batch.device,
    )
    category_maxs = torch.tensor(
        [tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
         tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1],
        device=batch.device,
    )
    # right=True maps id x to the largest i with category_starts[i] <= x.
    # Tokens outside any window (PAD, mask ids, OOV) land in a neighbouring
    # bucket and are filtered out by `valid` below.
    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    # gather per-position bounds once; reused for both `valid` and the clamp.
    min_bounds = category_starts[cat_idx]  # shape: [batch_size, seq_len]
    max_bounds = category_maxs[cat_idx]    # shape: [batch_size, seq_len]
    # only tokens that are non-PAD AND inside their assigned [min, max] window
    # get corrupted. This automatically skips the 4 mask token ids (each sits
    # one below its category's `min`).
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds)  # shape: [batch_size, seq_len], dtype: bool

    time_step = torch.rand(batch_size, category_starts.numel(), device=batch.device) # shape: [batch_size, 4]
    # Determine std based on which dense gaussian varint is being used:
    #   D1: generate uniform time-step, then get the associated gaussian such that the prob of a given token
    #   being corrupted matches the equvilent time step for uniform/masking corruption.
    #   D4: match std to yield a corrupted sequence with equivilent entropy to one generated by either
    #   masking or uniform corruption for the same t value (variant depends on match param)
    if variant == "D1":
        gaussian_standard_deviations = solve_std(time_step) # shape: [batch_size, 4]
    elif variant == "D4":
        gaussian_standard_deviations = solve_std_info(time_step, match=match)
    else:
        raise ValueError(f"gaussian variant not recognized.")

    # Sample from a gaussian at every position in the sequence, then we scale each 
    # sample by the std for the catagory of that position.
    # Later we will also discard mask and pad tokens by only applying where "valid"
    per_position_std = torch.gather(gaussian_standard_deviations, dim=1, index=cat_idx)  # shape: [batch_size, seq_len]
    samples = torch.randn(batch.shape, device=batch.device) * per_position_std

    # Round each gaussian sample to the nearest integer.
    rounded = torch.round(samples).long()
    # zero out samples on PAD / out-of-vocab / mask positions so they neither
    # shift tokens nor contribute to the per-category sums
    rounded = torch.where(valid, rounded, torch.zeros_like(rounded))

    # Add one of these gaussian samples to each mask index, thus increasing/decreasing the
    # token id by the gaussian sample's value. However, we also prevent the token from chaning
    # catagories via a min and max possible value for each token based on type (which can be infered
    # based on what mask is being used). The min value for each catagory is as follows:
    # pitch min = tokenizer.PITCH_IDS_START + 1 (we don't allow it to select the mask token, thus the +1)
    # Similarly for the other catagrories: [catagory] min = [catagory]_IDS_START + 1
    # The max values can be similarly infered, ie. max val for pitch = VELOCITY_IDS_START - 1
    # For time shift, the max value is simply the end of the vocabulary.
    #
    # Vectorized clamp: bounds were already gathered above (and used for
    # `valid`), so this is one fused clamp + where instead of a per-category
    # loop. Mask tokens are non-`valid`, so `corrupt_batch` keeps the original
    # value at those positions.
    shifted = torch.clamp(batch + rounded, min=min_bounds, max=max_bounds)
    corrupt_batch = torch.where(valid, shifted, batch)

    # For each catagory we track sum(|change actually applied|) per sample --
    # i.e. the post-clamp absolute delta, not the raw sampled noise. At a
    # category boundary the clamp can shrink the magnitude of the change (e.g.
    # noise of -10 on a token sitting 3 above its category min produces
    # |delta| = 3, not 10), so this reports the change the model actually
    # observes. PAD / mask / OOV positions contribute |delta| = 0 because
    # corrupt_batch == batch there. One fused scatter_add along the seq dim,
    # keyed by each token's category id.
    applied_abs_delta = (corrupt_batch - batch).abs()
    abs_delta_sums = torch.zeros(
        batch_size, category_starts.numel(), dtype=torch.long, device=batch.device,
    )
    abs_delta_sums.scatter_add_(dim=1, index=cat_idx, src=applied_abs_delta)  # shape: [batch_size, 4]

    # Finally, we return:
    #   - corrupt_batch:  the batch with rounded gaussian noise applied
    #   - abs_delta_sums: sum of |change actually applied| per (sample, category)
    #   - time_step:      per-(sample, category) rate sampled uniformly in [0, 1),
    #                     used to derive σ via solve_std; this is the t the model conditions on
    return corrupt_batch, abs_delta_sums, time_step









if __name__ == "__main__":
    """Smoke tests for D1 and D4 corruption.

    Run from the project root:
        python gaussian_corruptors.py

    Requires `data/uniform_entropy_priors.npz` (run
    `python data/compute_uniform_entropy_priors.py` first if missing).
    """
    import os
    import sys

    if not os.path.exists(_UNIFORM_PRIORS_DEFAULT_PATH):
        sys.exit(
            f"ERROR: {_UNIFORM_PRIORS_DEFAULT_PATH} not found. "
            f"Run python data/compute_uniform_entropy_priors.py first."
        )

    torch.manual_seed(0)
    B, L = 8, 64

    # Synthetic batch covering all 4 categories.
    batch = torch.randint(
        low=tokenizer.PITCH_IDS_START + 1,
        high=tokenizer.VOCAB_SIZE,
        size=(B, L),
    )
    attn = torch.ones((B, L))

    # Sprinkle PAD positions (id 0, attention 0) — must be preserved.
    for b, p in [(0, 10), (1, 20), (2, 30), (5, 5)]:
        batch[b, p] = tokenizer.PAD_ID
        attn[b, p] = 0.0

    # Place each of the four mask ids in batch[3, 0..3] — must be preserved.
    for i, m in enumerate(tokenizer.MASK_IDs):
        batch[3, i] = m

    CAT_STARTS = [tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
                  tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1]
    CAT_MAXS   = [tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
                  tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1]

    def _check_invariants(name, original, corrupt, deltas, ts, attn):
        """Common invariants every corruption method must satisfy."""
        assert corrupt.shape == original.shape, f"[{name}] corrupt shape mismatch"
        assert deltas.shape == (B, 4),          f"[{name}] deltas shape mismatch"
        assert ts.shape == (B, 4),              f"[{name}] time_step shape mismatch"
        assert (ts >= 0).all() and (ts <= 1).all(), f"[{name}] t out of [0, 1]"

        # PAD unchanged.
        pad = (original == tokenizer.PAD_ID)
        assert (corrupt[pad] == tokenizer.PAD_ID).all(), f"[{name}] PAD modified"
        # Mask ids unchanged.
        for m in tokenizer.MASK_IDs:
            mpos = (original == m)
            assert (corrupt[mpos] == m).all(), f"[{name}] mask id {m} modified"
        # attention=0 positions unchanged.
        off = (attn == 0)
        assert (corrupt[off] == original[off]).all(), f"[{name}] attn=0 modified"
        # Corrupted tokens never cross category boundaries.
        for c, (lo, hi) in enumerate(zip(CAT_STARTS, CAT_MAXS)):
            in_cat = (original >= lo) & (original <= hi)
            sub = corrupt[in_cat]
            assert (sub >= lo).all() and (sub <= hi).all(), \
                f"[{name}] cat {c} token escaped its [{lo}, {hi}] window"
        # abs_delta_sums equals per-category sum of |corrupt - original|.
        for c, (lo, hi) in enumerate(zip(CAT_STARTS, CAT_MAXS)):
            in_cat = (original >= lo) & (original <= hi)
            expected = ((corrupt - original).abs() * in_cat).sum(dim=1)
            assert torch.equal(deltas[:, c], expected), \
                f"[{name}] abs_delta_sums[c={c}] != reconstructed per-cat sum"
        print(f"  [{name}] all invariants pass")

    # ---------- D1 forward (GaussianCorruptionDenseBase variant="D1") ----------
    print("\n=== GaussianCorruptionDenseBase(variant=\"D1\") ===")
    c1, d1, t1 = GaussianCorruptionDenseBase(batch.clone(), attn.clone(), variant="D1")
    _check_invariants("D1", batch, c1, d1, t1, attn)

    # ---------- solve_std endpoints (D1's σ helper) ----------
    print("\n=== solve_std endpoints ===")
    s_t0  = solve_std(torch.tensor(0.0)).item()
    s_t99 = solve_std(torch.tensor(0.99)).item()
    print(f"  σ(t=0)    = {s_t0:.4f}   (expected ≈ 0)")
    print(f"  σ(t=0.99) = {s_t99:.4f}   (expected large)")
    assert s_t0 < 1e-3,  "σ at t=0 should be ≈ 0"
    assert s_t99 > 1.0,  "σ at t=0.99 should be large"

    # ---------- D4 forward, both match modes (variant="D4") ----------
    print("\n=== GaussianCorruptionDenseBase(variant=\"D4\") ===")
    for mode in ("mask", "uniform"):
        c4, d4, t4 = GaussianCorruptionDenseBase(
            batch.clone(), attn.clone(), variant="D4", match=mode,
        )
        _check_invariants(f"D4 ({mode})", batch, c4, d4, t4, attn)

    # ---------- solve_std_info endpoints (D4's σ helper) ----------
    print("\n=== solve_std_info endpoints ===")
    priors = load_uniform_entropy_priors()
    H_Y = priors["H_Y_per_cat"]
    sigma_t0_expected = 1.0 / math.sqrt(2 * math.pi * math.e)
    sigma_t1_expected = torch.exp(H_Y) / math.sqrt(2 * math.pi * math.e)
    t0 = torch.zeros(1, 4)
    t1 = torch.ones(1, 4)
    for mode in ("mask", "uniform"):
        s0 = solve_std_info(t0, match=mode).squeeze()
        s1 = solve_std_info(t1, match=mode).squeeze()
        print(f"  match={mode:<8} σ(t=0)={[f'{x:.4f}' for x in s0.tolist()]}")
        print(f"  match={mode:<8} σ(t=1)={[f'{x:.4f}' for x in s1.tolist()]}")
        assert torch.allclose(s0, torch.full((4,), sigma_t0_expected), atol=1e-4), \
            f"σ at t=0 should be 1/√(2πe) ≈ {sigma_t0_expected:.4f}"
        assert torch.allclose(s1, sigma_t1_expected, atol=1e-3), \
            "σ at t=1 should be exp(H_Y)/√(2πe)"

    # ---------- Unknown variant raises a real exception ----------
    print("\n=== Unknown variant rejected ===")
    try:
        GaussianCorruptionDenseBase(batch.clone(), attn.clone(), variant="D99")
    except ValueError as e:
        print(f"  caught expected ValueError: {e}")
    else:
        raise AssertionError("expected ValueError for unknown variant")

    # ---------- Statistical: D4-uniform destroys more per-position than D4-mask ----------
    print("\n=== Change-rate monotonicity (uniform > mask, D1 ≈ 0.5) ===")
    torch.manual_seed(42)
    big_batch = torch.randint(
        tokenizer.PITCH_IDS_START + 1, tokenizer.VOCAB_SIZE, (32, 256)
    )
    big_attn = torch.ones((32, 256))
    n_runs = 10
    rates = {"D1": 0.0, "D4 mask": 0.0, "D4 uniform": 0.0}
    for _ in range(n_runs):
        c, _, _ = GaussianCorruptionDenseBase(
            big_batch.clone(), big_attn.clone(), variant="D1",
        )
        rates["D1"] += (c != big_batch).float().mean().item() / n_runs
        c, _, _ = GaussianCorruptionDenseBase(
            big_batch.clone(), big_attn.clone(), variant="D4", match="mask",
        )
        rates["D4 mask"] += (c != big_batch).float().mean().item() / n_runs
        c, _, _ = GaussianCorruptionDenseBase(
            big_batch.clone(), big_attn.clone(), variant="D4", match="uniform",
        )
        rates["D4 uniform"] += (c != big_batch).float().mean().item() / n_runs
    for k, v in rates.items():
        print(f"  {k:<12} mean change rate over {n_runs} runs: {v:.3f}")
    assert 0.3 < rates["D1"] < 0.7, "D1 change rate should be ≈ E[t] = 0.5"
    assert rates["D4 uniform"] > rates["D4 mask"], \
        "D4 uniform-match should destroy more info per position than mask-match"

    print("\nAll smoke tests passed.")








