import math

import tokenizer
import dataloader

import numpy as np
import scipy.special
import torch
from torch.utils.data import DataLoader, Dataset


def OGDiscreteGaussianCorruption(batch, attention_masks, t_val=None):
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

    # time_step is the conditioning t the model sees, in [0, 1) -- the SAME
    # convention as the dense Gaussian / D3PM / uniform corruptors. Random per
    # (sample, category) for training; or the GIVEN per-category levels for the
    # reverse sampler (t_val: [4]/[1,4] broadcast over the batch, or a scalar).
    category_width = (category_maxs - category_starts).float()  # shape: [4]
    if t_val is not None:
        # [4]/[1,4] broadcast over the batch; scalar ok; [B, 4] = per-sample levels.
        time_step = torch.as_tensor(t_val, dtype=torch.float32, device=batch.device)
        if time_step.dim() == 2 and time_step.shape == (batch_size, category_starts.numel()):
            time_step = time_step.contiguous()
        else:
            time_step = time_step.reshape(1, -1).expand(batch_size, category_starts.numel()).contiguous()
    else:
        time_step = torch.rand(batch_size, category_starts.numel(), device=batch.device)  # shape: [batch_size, 4]
    # Map the conditioning level to a std: t in [0, 1) -> sigma in [0, category_width/2).
    # The upper bound is half the category width because at sigma = width/2 the
    # add-and-clamp gaussian already saturates onto the category edges, so larger
    # sigma adds no further information loss.
    gaussian_standard_deviations = time_step * (category_width / 2)  # shape: [batch_size, 4]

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

    # Finally, we return:
    #   - batch:          original_ids pass-through -- this corruptor does not alter
    #                     the training target, so the input is returned unchanged
    #   - corrupt_batch:  the batch with rounded gaussian noise applied
    #   - None:           prediction_mask slot -- this corruptor perturbs every
    #                     non-PAD position, so the model scores everything
    #   - time_step:      per-(sample, category) conditioning level in [0, 1) -- the t
    #                     the model conditions on (sigma = time_step * category_width/2).
    #                     Same [0, 1) convention as the dense / D3PM / uniform corruptors.
    return batch, corrupt_batch, None, time_step

# number of t_val dimensions this corruptor conditions on; read into
# ModelConfig.corrupt_dims by the train/test scripts
OGDiscreteGaussianCorruption.corruption_dimensions = (1, 0)   # (n_cat_groups, n_global)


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
    `t_grid`. D2's uniform-match σ schedule indexes this table at runtime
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


def GaussianCorruptionDenseBase(batch, attention_masks, variant = "D1", match = None, t_val=None):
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

    # time_step is the conditioning t the model sees. Random per (sample,
    # category) for training; or the GIVEN per-category levels for the reverse
    # sampler (t_val: [4]/[1,4] broadcast over the batch, or a scalar; [B, 4]
    # gives per-sample levels for test_with_resample.py).
    if t_val is not None:
        time_step = torch.as_tensor(t_val, dtype=torch.float32, device=batch.device)
        if time_step.dim() == 2 and time_step.shape == (batch_size, category_starts.numel()):
            time_step = time_step.contiguous()
        else:
            time_step = time_step.reshape(1, -1).expand(batch_size, category_starts.numel()).contiguous()
    else:
        time_step = torch.rand(batch_size, category_starts.numel(), device=batch.device) # shape: [batch_size, 4]
    # Determine std based on which dense gaussian varint is being used:
    #   D1: generate uniform time-step, then get the associated gaussian such that the prob of a given token
    #   being corrupted matches the equvilent time step for uniform/masking corruption.
    #   D2: match std to yield a corrupted sequence with equivilent entropy to one generated by either
    #   masking or uniform corruption for the same t value (variant depends on match param)
    if variant == "D1":
        gaussian_standard_deviations = solve_std(time_step) # shape: [batch_size, 4]
    elif variant == "D2":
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

    # Finally, we return:
    #   - batch:          original_ids pass-through -- this corruptor does not alter
    #                     the training target, so the input is returned unchanged
    #   - corrupt_batch:  the batch with rounded gaussian noise applied
    #   - None:           prediction_mask slot -- this corruptor perturbs every
    #                     non-PAD position, so the model scores everything
    #   - time_step:      per-(sample, category) rate sampled uniformly in [0, 1),
    #                     used to derive σ via solve_std; this is the t the model conditions on
    return batch, corrupt_batch, None, time_step

GaussianCorruptionDenseBase.corruption_dimensions = (1, 0)   # (n_cat_groups, n_global)


# ---------------------------------------------------------------------------
# D3PM discretized-Gaussian transition kernel
# ---------------------------------------------------------------------------
# Faithful port of the D3PM discretized-Gaussian kernel (Austin et al. 2021;
# google-research/d3pm/images/diffusion_categorical.py). The forward process is a
# discrete-time Markov chain whose per-step transition matrix Q_t has entries that
# decay with id-distance (ordinal locality), constructed (softmax-normalized
# symmetric band + diagonal compensation) to be DOUBLY STOCHASTIC, so it converges
# to a UNIFORM stationary distribution. q(x_t | x_0) is sampled from the cumulative
# kernel Qbar_t = Q_1 Q_2 ... Q_t. This gives a tractable uniform prior at t=T,
# which the add-and-clamp corruptors above lack.
#
# Differences from the upstream D3PM code, and ONLY these:
#   1. We split into 4 independent sub-problems, one per attribute category
#      (pitch / velocity / duration / time-shift), each with its own K (state
#      count). Distinct K values (128, 106) get their own cached cumulative kernel.
#   2. PAD / per-category MASK / out-of-category ids are never corrupted -- the
#      same `valid` gating as the other corruptors. Upstream D3PM has no such tokens.
#   3. We keep this repo's corruptor API: (batch, attention_masks) ->
#      (original_ids, corrupt_batch, prediction_mask-or-None, t_vals), with t_vals the timestep normalized
#      to [0, 1] (= t / (T-1)) so the model conditions on it like the other methods.
#      Upstream uses the integer timestep directly.
#   4. Upstream hardcodes the pixel value range [0, 255]; we use [0, K-1] so the
#      (K-1)-normalized distance generalizes to any category width. For an 8-bit
#      channel (K=256) this is identical to upstream.
#
# Schedule (the `match` argument):
#   match=None        -> upstream's LINEAR beta schedule, used as-is. t_val is the
#                        raw D3PM timestep / (T-1); NOT information-matched.
#   match="mask"/"uniform" -> H-matched schedule (parallels D2). We keep D3PM's exact
#                        kernel but REMAP which timestep each conditioning t_val uses,
#                        so the realized conditional entropy H(X0|Xt) follows the mask
#                        (t*H_data) or uniform-kernel reference H-curve. All curves are
#                        computed under the EMPIRICAL token prior (no uniform-data
#                        assumption) via the same data/uniform_entropy_priors.npz that
#                        D2 uses, so the three methods coincide at H_data at t=1 and
#                        there is no >logN exceedance to clamp. See _solve_d3pm_timestep.
#
# Low-end resolution note (applies only to the H-matched modes; NOT inherited from
# upstream D3PM, which conditions on the raw timestep and never matches a target H):
# the remap can only land on a precomputed cumulative kernel, so the smallest
# representable H is the entropy of the first step (timestep 0), which is set by
# BETA_START (not by T -- more timesteps cannot go below the first step's H). With the
# DDPM-standard beta_start=1e-4 the first step already jumps to H~=0.5 nats, leaving a
# gap that makes very small target-H (low t_val) snap to ~0.5. Fix: beta_start=1e-5
# makes timestep 0 effectively identity (H~=1e-9) and ramps H smoothly through the low
# range, cutting the worst-case low-t_val match error from ~0.5 to ~0.14 nats (and
# timestep 0 serves as the clean t_val~0 endpoint directly, so no identity step is
# needed). The residual ~0.1 nats at the lowest few t_val is pure timestep granularity;
# raising _D3PM_T (e.g. 2000/4000 -> ~0.09/0.06 nats) shrinks it further at linear cost.

_D3PM_T = 1000                 # number of diffusion timesteps (upstream uses 1000)
_D3PM_BETA_START = 1e-5        # linear beta start (see "low-end resolution" note above;
                               # 1e-4 is the DDPM/D3PM-standard, raise to it for exact
                               # upstream reproduction of the match=None schedule)
_D3PM_BETA_STOP = 0.02         # linear beta stop
_D3PM_TRANSITION_BANDS = None  # None -> full band (K-1); upstream default-when-unset
_D3PM_CACHE: dict = {}
_D3PM_EMP_CACHE: dict = {}     # cached empirical per-category priors (from the .npz)
_D3PM_SOLVE_CACHE: dict = {}   # cached t_val -> timestep lookups for H-matching


def _d3pm_category_bounds():
    starts = [tokenizer.PITCH_IDS_START + 1, tokenizer.VELOCITY_IDS_START + 1,
              tokenizer.DURATION_IDS_START + 1, tokenizer.TIME_SHIFT_IDS_START + 1]
    maxs = [tokenizer.VELOCITY_IDS_START - 1, tokenizer.DURATION_IDS_START - 1,
            tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1]
    return starts, maxs


def _d3pm_gaussian_transition_mat(K, beta_t, transition_bands):
    """One-step Gaussian transition matrix Q_t for K states.

    Verbatim port of D3PM's `_get_gaussian_transition_mat` (the only change is the
    value range, generalized from the upstream [0, 255] to [0, K-1]). The
    softmax-normalized symmetric band plus diagonal compensation make Q_t doubly
    stochastic (uniform stationary distribution).
    """
    bands = transition_bands if transition_bands else K - 1
    mat = np.zeros((K, K), dtype=np.float64) # initalize matrix
    values = np.linspace(0.0, K - 1.0, K, endpoint=True) # [K] K evenly spaced values from 0 to K-1 (the set of tokens for this catagory)
    values = values * 2.0 / (K - 1.0) # [K]
    values = values[:bands + 1] # [bands+1] For us this always gets all values, bands+1 = K
    values = -values * values / beta_t # [bands+1]
    values = np.concatenate([values[:0:-1], values], axis=0) # [2K-1] vector symbolizing (unnormalized) probability of transitioning to a given token distance (between 0 and K). So, values[len(values)//2+1] = prob of self-transition
    values = scipy.special.softmax(values, axis=0) # [2K-1] vector is now normaized transition probs based on distance
    values = values[bands:] # [bands+1], we now have transition probs per distance from 0 distance to K
    for k in range(1, bands + 1): #Fill in the transition matrix along the diagonals from distant to close
        off_diag = np.full((K - k,), values[k], dtype=np.float64) # Transition probs for values K-k distance away
        mat += np.diag(off_diag, k=k) # Add the values to token transitions at the indicated distance
        mat += np.diag(off_diag, k=-k) # Make it symetric (other set of tokens at that distance)
    diag = 1.0 - mat.sum(1) # Self-transition = prob of not transiitoning to any other token
    mat += np.diag(diag, k=0) 
    return mat


def _build_d3pm_cumulative(K, device):
    """Cumulative kernels Qbar_t = Q_1 Q_2 ... Q_t for all t -> tensor [T, K, K].

    Mirrors the upstream cumulative-product construction with a linear beta schedule.

    NOTE: Name can be confusing, this is creating the probability mass function (PMF).
    """
    betas = np.linspace(_D3PM_BETA_START, _D3PM_BETA_STOP, _D3PM_T)
    onestep = [_d3pm_gaussian_transition_mat(K, b, _D3PM_TRANSITION_BANDS) for b in betas]
    qmats = []
    q = onestep[0]
    qmats.append(q)
    for t in range(1, _D3PM_T):
        q = q @ onestep[t]          # Q_{1..t} = Q_{1..t-1} Q_t
        qmats.append(q)
    return torch.tensor(np.stack(qmats), dtype=torch.float32, device=device)


def _get_d3pm_cumulative(K, device):
    key = (str(device), int(K))
    if key not in _D3PM_CACHE:
        _D3PM_CACHE[key] = _build_d3pm_cumulative(K, device) # [T, K, K] -> [timestep t, original token i, prob of of transitioning to token j]
    return _D3PM_CACHE[key]


def _get_d3pm_cdf(K, device):
    """Row-wise CDF of the cumulative kernels, cached, for fast inverse-CDF sampling.

    Sampling x_t ~ q(x_t|x_0) via searchsorted on a precomputed CDF is ~200x faster
    than torch.multinomial per batch (the multinomial call dominated corruption time).
    """
    key = (str(device), int(K), "cdf")
    if key not in _D3PM_CACHE:
        _D3PM_CACHE[key] = _get_d3pm_cumulative(K, device).cumsum(dim=-1) # [T, K, K] matrix where each [t, k, j] element = prob that a token k has transitioned to any token <= j at timestep t 
    return _D3PM_CACHE[key]


def d3pm_entropy_curve(K, device="cpu", prior=None):
    """Exact per-position conditional entropy H(X0 | Xt) at every timestep.

    prior=None  -> UNIFORM prior. Because the kernel is symmetric + doubly
                   stochastic, the x0-posterior is a row of Qbar_t, so H(X0|Xt)
                   is just the mean row-entropy. Maxes at log K. Use this as the
                   kernel-mixing diagnostic (data-independent).
    prior=[K]   -> EMPIRICAL token-frequency prior. Computes H(X0|Xt) from the
                   joint p(i)*Qbar_t[i,j]. Maxes at H(prior) (= empirical entropy
                   H_data < log K). Use this for H-matching against the
                   mask/uniform reference curves, which are also computed under
                   the empirical prior (no uniform-data assumption).

    Returns:
        H: FloatTensor [T], monotone non-decreasing from ~0 to its max.
    """
    Qbar = _get_d3pm_cumulative(K, device)                 # [T, K, K]
    if prior is None:
        return -(Qbar * torch.log(Qbar.clamp_min(1e-12))).sum(dim=-1).mean(dim=-1)
    
    p = torch.as_tensor(prior, dtype=Qbar.dtype, device=device)        # [K]
    joint = p[None, :, None] * Qbar                        # [T, K, K] = p(x0)*q(xt|x0)
    p_xt = joint.sum(dim=1, keepdim=True)                  # [T, 1, K] = p(xt)
    H = -(joint * (torch.log(joint.clamp_min(1e-12))
                   - torch.log(p_xt.clamp_min(1e-12)))).sum(dim=(1, 2))
    return H


def _load_empirical_priors():
    """Per-category empirical token frequencies + reference H-curves from the .npz.

    Reuses the same file as D2's `solve_std_info` (built by
    data/compute_uniform_entropy_priors.py). Returns a dict with:
        p:               list of 4 numpy arrays (per-category token frequencies)
        H_Y_per_cat:     (4,) empirical per-category entropy  (mask target at t=1)
        t_grid:          (n_grid,) grid for H_uniform_table
        H_uniform_table: (n_grid, 4) empirical uniform-kernel H-curve per category
    """
    if not _D3PM_EMP_CACHE:
        d = np.load(_UNIFORM_PRIORS_DEFAULT_PATH, allow_pickle=True)
        _D3PM_EMP_CACHE["p"] = [d[f"p_Y_{c}"].astype(np.float64) for c in range(4)]
        _D3PM_EMP_CACHE["H_Y_per_cat"] = d["H_Y_per_cat"].astype(np.float64)
        _D3PM_EMP_CACHE["t_grid"] = d["t_grid"].astype(np.float64)
        _D3PM_EMP_CACHE["H_uniform_table"] = d["H_uniform_table"].astype(np.float64)
    return _D3PM_EMP_CACHE


def _solve_d3pm_timestep(match, cat, device, n_tval=1001):
    """H-matched schedule: map a uniform t_val in [0,1] to a D3PM timestep.

    Parallels D2's solve_std_info, but solves the *timestep* (the schedule)
    instead of sigma. Under the EMPIRICAL prior, finds the timestep whose D3PM
    H-curve equals the reference mask/uniform H-curve at each t_val. Returns a
    LongTensor [n_tval] of timesteps in {0..T-1}. (With beta_start ~ 1e-5,
    timestep 0 is already ~identity (H ~ 1e-9), so it serves as the clean low-t
    endpoint -- no separate identity step is needed.)
    """
    key = (match, int(cat), str(device), int(n_tval))
    if key in _D3PM_SOLVE_CACHE:
        return _D3PM_SOLVE_CACHE[key]

    emp = _load_empirical_priors()
    p = emp["p"][cat]
    K = len(p)

    # D3PM's own H-curve under the empirical prior, monotone ~0 -> H_data.
    H_d3pm = d3pm_entropy_curve(K, device, prior=p).cpu().numpy()       # [T]
    H_mono = np.maximum.accumulate(H_d3pm)                             # enforce monotone for interp

    # Reference target curve (also empirical): mask = t*H_data; uniform = table.
    tval = np.linspace(0.0, 1.0, n_tval)
    if match == "mask":
        H_target = tval * emp["H_Y_per_cat"][cat]
    elif match == "uniform":
        H_target = np.interp(tval, emp["t_grid"], emp["H_uniform_table"][:, cat])
    else:
        raise ValueError(f"match must be 'mask' or 'uniform', got {match!r}")

    # Invert the (monotone) D3PM H-curve to find the matching timestep per t_val.
    tsteps = np.round(np.interp(H_target, H_mono, np.arange(H_mono.shape[0]))).astype(np.int64) # We interpolate for style-points, this gets rounded off later to one of the discrete set of transition matracies available.
    step = torch.tensor(tsteps, dtype=torch.long, device=device)       # [n_tval] in {0..T-1}
    _D3PM_SOLVE_CACHE[key] = step
    return step


def D3PMGaussianCorruption(batch, attention_masks, match=None, t_val=None):
    """Corrupt by sampling from the D3PM discretized-Gaussian cumulative kernel.

    Per-category (4 independent sub-problems), PAD/mask/OOV-preserving. Returns
    (original_ids, corrupt_batch, None, t_vals) like the other corruptors;
    original_ids is the untouched input (this corruptor does not alter the
    training target) and the None fills the prediction_mask slot (every
    position is scored).

    match=None        -> D3PM's native LINEAR-beta schedule. t_val ~ U(0,1) maps to
                         the timestep round(t * (T-1)).
    match in {"mask",
              "uniform"} -> H-matched schedule. t_val ~ U(0,1) is the information
                         fraction the model conditions on; it is mapped (per
                         category, under the EMPIRICAL prior) to the D3PM timestep
                         whose conditional entropy H(X0|Xt) equals the reference
                         mask (t*H_data) or uniform-kernel H-curve at that t_val.
                         t_vals = the sampled t_val (parallels D2's t semantics).

    t_val=None        -> sample the conditioning level as above (training).
    t_val=[p,v,d,t]   -> corrupt at the GIVEN per-category levels (shape [4] or
                         [1, 4], broadcast over the batch; a scalar is also accepted
                         and broadcast to all 4 categories). Used by the reverse
                         sampler to re-noise an x0 prediction to specific levels.
                         (For match modes each category's level still maps to that
                         category's own timestep via its remap, as in training.)
    """
    B = batch.shape[0]
    starts, maxs = _d3pm_category_bounds()
    category_starts = torch.tensor(starts, device=batch.device)
    category_maxs = torch.tensor(maxs, device=batch.device)
    Ks = [m - s + 1 for s, m in zip(starts, maxs)]
    ncat = category_starts.numel()

    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    min_bounds = category_starts[cat_idx]
    max_bounds = category_maxs[cat_idx]
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds)

    # 1. Get the per-(sample, category) conditioning t_vals: provided levels, or
    #    sample t ~ U(0,1) when training. This is schedule-agnostic -- `match` only
    #    affects how t maps to a timestep in step 2.
    if t_val is not None:
        # per-category levels [4]/[1,4] (broadcast over the batch); scalar also
        # ok; [B, 4] gives per-sample levels (test_with_resample.py).
        t_vals = torch.as_tensor(t_val, dtype=torch.float32, device=batch.device)
        if t_vals.dim() == 2 and t_vals.shape == (B, ncat):
            t_vals = t_vals.contiguous()
        else:
            t_vals = t_vals.reshape(1, -1).expand(B, ncat).contiguous()
    else:
        t_vals = torch.rand(B, ncat, device=batch.device)

    # 2. Map t_vals -> diffusion timestep `step` per the schedule.
    if match is None:
        step = (t_vals * (_D3PM_T - 1)).round().long().clamp_(0, _D3PM_T - 1)
    else:
        step = torch.empty_like(t_vals, dtype=torch.long)
        for c in range(ncat):
            lut = _solve_d3pm_timestep(match, c, batch.device)        # [n_tval] timesteps in {0..T-1}
            n_tval = lut.numel()
            idx = (t_vals[:, c] * (n_tval - 1)).round().long().clamp_(0, n_tval - 1)
            step[:, c] = lut[idx]

    # 3. Apply the transition (sample x_t from the kernel rows; see loop below).
    corrupt_batch = batch.clone()
    # one sub-problem per attribute category (each has its own K / kernel)
    for c, (lo, K) in enumerate(zip(starts, Ks)):
        sel = valid & (cat_idx == c)
        if not sel.any():
            continue
        cdf = _get_d3pm_cdf(K, batch.device)                  # [T, K, K] row-wise CDF
        bsel, ssel = sel.nonzero(as_tuple=True)               # all n valid positions in this category
        st = step[bsel, c]                                     # [n] timestep per sequence for the current catagory type
        x0_local = batch[bsel, ssel] - lo                      # [n] get id of each token "normalized" within it's respective catagory range (0 - K-1)
        cdf_rows = cdf[st, x0_local]                           # [n, K] CDF of q(x_t | x_0)
        u = torch.rand(cdf_rows.shape[0], 1, device=batch.device)
        samp_local = torch.searchsorted(cdf_rows, u).squeeze(1).clamp_(max=K - 1)  # inverse-CDF (Get the index of the token with >= u cdf value)
        corrupt_batch[bsel, ssel] = lo + samp_local # add back lo to get tokens back in original full-vocab range.

    return batch, corrupt_batch, None, t_vals

D3PMGaussianCorruption.corruption_dimensions = (1, 0)   # (n_cat_groups, n_global)


def print_d3pm_transition_matrices(t_from, t_to, kind="raw", category=0,
                                   n=10, precision=4):
    """Inspection helper: print the D3PM transition matrices for a timestep range.

    Instead of dumping the full [K, K] matrix, each matrix is summarized as a
    handful of source-state rows (the first n//2 and last n//2 of the K states),
    and each row shows only its n largest transition probabilities, sorted
    descending and labeled with their target state -- so a line reads
    "row 3 | ->3:0.9861  ->2:0.0069  ->4:0.0069 ...": self-transition first,
    then the decaying neighbor band.

    Args:
        t_from, t_to: inclusive range of timesteps to print, 0-based indices
                      into the schedule (0 .. _D3PM_T-1). Timestep t corresponds
                      to conditioning t_val = t / (_D3PM_T - 1) under the linear
                      (match=None) schedule.
        kind:     "raw"        -> the one-step matrix Q_t built from beta_t
                  "cumulative" -> Qbar_t = Q_1 Q_2 ... Q_t (what sampling uses)
        category: 0=pitch, 1=velocity, 2=duration, 3=time_shift. Selects the
                  state count K (128 / 128 / 106 / 106).
        n:        truncation width: show the n largest probabilities per row,
                  and n rows total (first n//2 and last n//2). Rows/entries
                  beyond the truncation are summarized, not printed.
        precision: decimal places for printing. Entries that would print as
                  all zeros at this precision are dropped and counted instead.
    """
    starts, maxs = _d3pm_category_bounds()
    K = maxs[category] - starts[category] + 1
    cat_name = ["pitch", "velocity", "duration", "time_shift"][category]

    if not (0 <= t_from <= t_to <= _D3PM_T - 1):
        raise ValueError(f"need 0 <= t_from <= t_to <= {_D3PM_T - 1}, "
                         f"got ({t_from}, {t_to})")
    if kind not in ("raw", "cumulative"):
        raise ValueError(f"kind must be 'raw' or 'cumulative', got {kind!r}")

    eps = 0.5 * 10.0 ** (-precision)  # below this an entry prints as 0.000...

    def format_row(mat, i):
        row = mat[i]
        top = np.argsort(row)[::-1][:n]           # n largest, descending
        top = [j for j in top if row[j] >= eps]   # drop the print-as-zero tail
        cells = "  ".join(f"->{j:>3}:{row[j]:.{precision}f}" for j in top)
        n_hidden = K - len(top)
        if n_hidden:
            hidden_mass = 1.0 - sum(row[j] for j in top)
            tail = f"  (+{n_hidden} more, sum={max(hidden_mass, 0.0):.{precision}f})"
        else:
            tail = ""
        return f"  row {i:>3} | {cells}{tail}"

    # first n//2 and last n//2 source states (all of them if K <= n)
    if K <= n:
        row_ids = list(range(K))
    else:
        row_ids = list(range(n // 2)) + [None] + list(range(K - (n - n // 2), K))

    betas = np.linspace(_D3PM_BETA_START, _D3PM_BETA_STOP, _D3PM_T)
    if kind == "cumulative":
        qbar = _get_d3pm_cumulative(K, "cpu").numpy()          # [T, K, K]

    for t in range(t_from, t_to + 1):
        if kind == "raw":
            mat = _d3pm_gaussian_transition_mat(K, betas[t], _D3PM_TRANSITION_BANDS)
            label = f"Q_{t} (one-step)"
        else:
            mat = qbar[t]
            label = f"Qbar_{t} (cumulative Q_0..Q_{t})"
        print(f"\n=== {label}  category={cat_name} (K={K})  "
              f"beta_t={betas[t]:.2e}  t_val~{t / (_D3PM_T - 1):.4f} ===")
        print(f"    self-transition p[0,0]={mat[0, 0]:.6f}  "
              f"row-sum check={mat.sum(axis=1).mean():.6f}")
        for i in row_ids:
            if i is None:
                print(f"  ... ({K - len(row_ids) + 1} rows omitted) ...")
            else:
                print(format_row(mat, i))



if __name__ == "__main__":
    """Smoke tests for D1 and D2 corruption.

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

    def _check_invariants(name, original, corrupt, ts, attn):
        """Common invariants every corruption method must satisfy."""
        assert corrupt.shape == original.shape, f"[{name}] corrupt shape mismatch"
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
        print(f"  [{name}] all invariants pass")

    # ---------- D1 forward (GaussianCorruptionDenseBase variant="D1") ----------
    print("\n=== GaussianCorruptionDenseBase(variant=\"D1\") ===")
    o1, c1, m1, t1 = GaussianCorruptionDenseBase(batch.clone(), attn.clone(), variant="D1")
    assert torch.equal(o1, batch), "[D1] original_ids pass-through must return the input unchanged"
    assert m1 is None, "[D1] non-masking corruptors must return None in the prediction_mask slot"
    _check_invariants("D1", batch, c1, t1, attn)

    # ---------- solve_std endpoints (D1's σ helper) ----------
    print("\n=== solve_std endpoints ===")
    s_t0  = solve_std(torch.tensor(0.0)).item()
    s_t99 = solve_std(torch.tensor(0.99)).item()
    print(f"  σ(t=0)    = {s_t0:.4f}   (expected ≈ 0)")
    print(f"  σ(t=0.99) = {s_t99:.4f}   (expected large)")
    assert s_t0 < 1e-3,  "σ at t=0 should be ≈ 0"
    assert s_t99 > 1.0,  "σ at t=0.99 should be large"

    # ---------- D2 forward, both match modes (variant="D2") ----------
    print("\n=== GaussianCorruptionDenseBase(variant=\"D2\") ===")
    for mode in ("mask", "uniform"):
        o2, c2, m2, t2 = GaussianCorruptionDenseBase(
            batch.clone(), attn.clone(), variant="D2", match=mode,
        )
        assert torch.equal(o2, batch), f"[D2 ({mode})] original_ids pass-through must return the input unchanged"
        assert m2 is None, f"[D2 ({mode})] non-masking corruptors must return None in the prediction_mask slot"
        _check_invariants(f"D2 ({mode})", batch, c2, t2, attn)

    # ---------- solve_std_info endpoints (D2's σ helper) ----------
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

    # ---------- Statistical: D2-uniform destroys more per-position than D2-mask ----------
    print("\n=== Change-rate monotonicity (uniform > mask, D1 ≈ 0.5) ===")
    torch.manual_seed(42)
    big_batch = torch.randint(
        tokenizer.PITCH_IDS_START + 1, tokenizer.VOCAB_SIZE, (32, 256)
    )
    big_attn = torch.ones((32, 256))
    n_runs = 10
    rates = {"D1": 0.0, "D2 mask": 0.0, "D2 uniform": 0.0}
    for _ in range(n_runs):
        _, c, _, _ = GaussianCorruptionDenseBase(
            big_batch.clone(), big_attn.clone(), variant="D1",
        )
        rates["D1"] += (c != big_batch).float().mean().item() / n_runs
        _, c, _, _ = GaussianCorruptionDenseBase(
            big_batch.clone(), big_attn.clone(), variant="D2", match="mask",
        )
        rates["D2 mask"] += (c != big_batch).float().mean().item() / n_runs
        _, c, _, _ = GaussianCorruptionDenseBase(
            big_batch.clone(), big_attn.clone(), variant="D2", match="uniform",
        )
        rates["D2 uniform"] += (c != big_batch).float().mean().item() / n_runs
    for k, v in rates.items():
        print(f"  {k:<12} mean change rate over {n_runs} runs: {v:.3f}")
    assert 0.3 < rates["D1"] < 0.7, "D1 change rate should be ≈ E[t] = 0.5"
    assert rates["D2 uniform"] > rates["D2 mask"], \
        "D2 uniform-match should destroy more info per position than mask-match"

    print("\nAll smoke tests passed.")

    print_d3pm_transition_matrices(0, 4)
    print()
    print_d3pm_transition_matrices(0, 4, kind="cumulative")








