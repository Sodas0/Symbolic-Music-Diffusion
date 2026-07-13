import math

import tokenizer
import dataloader

import numpy as np
import scipy.special
import torch
from torch.utils.data import DataLoader, Dataset

# NOTES:
# - note insertions should modify the prediciton mask so the model is forced to copy-through velocity and duration info.
#   this is to prevent losses from propogating through duration/velcoity of error notes, where no ground-truth exists for
#   those values.



_UNIFORM_PRIORS_DEFAULT_PATH = "data/uniform_entropy_priors.npz"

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


def MistakeSimCorruptionV1(batch, attention_masks, match=None, t_val=None):
    """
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
        # per-category levels [4]/[1,4] (broadcast over the batch); scalar also ok.
        t_vals = torch.as_tensor(t_val, dtype=torch.float32, device=batch.device)
        t_vals = t_vals.reshape(1, -1).expand(B, ncat).contiguous()
    else:
        t_vals = torch.rand(B, ncat, device=batch.device)
    
    # 1.5. get the proportion of pitch corruption that will come from each of 
    # insertions, deletions, and substitutions for each item in the batch
    method_values= torch.rand(B, 3, device=batch.device) # 3 = inserts, deletes, subs
    method_proportions = torch.softmax(method_values, 1)

    # 1.6. At infrence we want to give the model the 'option' to add notes, but we don't
    # want to force it to do so. Therefore, sometimes, we want null to be represented
    # in the data but not indicate a removed token.
    portion_of_excess_nulls = torch.rand(B, 1, device=batch.device) * 0.5 # 0.5 means at most 50% of notes will have a null token added afterward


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

    corrupt_batch = batch.clone()

    # 3. Apply insertions and deletions
    # Insertions
    # TODO CONSIDER: if we don't invalidate inserted positions, then some will get deleted
    # this results in a note which appears as null and has correct value null and the
    # proportion of these would scale with the t-value... So maybe we don't need to
    # add additional nulls?
    sel = valid & (cat_idx == 0) # insertions are pitch mistakes (kinda)
    insert_rng = torch.rand(B, batch.shape[1], device=batch.device)
    insert_thresh = (t_vals[:, 0] * method_proportions[:, 0]).unsqueeze(1)  # [B, 1]; col 1 = inserts
    insert_positions = sel & (insert_rng < insert_thresh)
    # TODO: time-shift logic is complicated here. How do we preserve overall time as closely as possible
    # when making an insertion?

    # Deletions
    sel = valid & (cat_idx == 0) # applys only to the pitch catagory
    # u ~ U(0,1) at every position; AND-ing with `sel` below means only valid pitch
    # positions can ever qualify for deletion. P(delete) = pitch t_val * delete share.
    delete_rng = torch.rand(B, batch.shape[1], device=batch.device)
    delete_thresh = (t_vals[:, 0] * method_proportions[:, 1]).unsqueeze(1)  # [B, 1]; col 1 = deletes
    delete_positions = sel & (delete_rng < delete_thresh)
    b_del_pos, s_del_pos = delete_positions.nonzero(as_tuple=True)
    corrupt_batch[b_del_pos, s_del_pos] = tokenizer.MISTAKE_ID
    valid = valid & ~delete_positions # We don't want to substitute deleted notes

    # 4. Apply the subsitutions (sample x_t from the kernel rows; see loop below).
    # one sub-problem per attribute category (each has its own K / kernel)
    for c, (lo, K) in enumerate(zip(starts, Ks)):
        sel = valid & (cat_idx == c)
        if not sel.any():
            continue
        cdf = _get_d3pm_cdf(K, batch.device)                  # [T, K, K] row-wise CDF
        bsel, ssel = sel.nonzero(as_tuple=True)               # all n valid positions in this category, bsel = batch indices, ssel = sequence indices
        st = step[bsel, c]                                     # [n] timestep per sequence for the current catagory type
        x0_local = batch[bsel, ssel] - lo                      # [n] get id of each token "normalized" within it's respective catagory range (0 - K-1)
        cdf_rows = cdf[st, x0_local]                           # [n, K] CDF of q(x_t | x_0)
        u = torch.rand(cdf_rows.shape[0], 1, device=batch.device)
        samp_local = torch.searchsorted(cdf_rows, u).squeeze(1).clamp_(max=K - 1)  # inverse-CDF (Get the index of the token with >= u cdf value)
        corrupt_batch[bsel, ssel] = lo + samp_local # add back lo to get tokens back in original full-vocab range.

    return batch, corrupt_batch, None, t_vals

