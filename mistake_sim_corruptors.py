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

# Effective insertion rate = INSERTION_RATE_CAP * t_ins: caps how many mistake
# notes can be added (t_ins = 1.0 -> INSERTION_RATE_CAP insertions per real
# note). Without a cap, high-t sequences are majority-NUL-target, which
# dominates the pitch loss and teaches the model to flood NUL (100% insertion
# would be low-entropy). Effective deletion rate = DELETION_RATE_CAP * t_del,
# analogously.
#
# The values are set so that the mistake-sim pitch task's expected per-position
# entropy E[H(X0|Xt)] (substitutions + insertion-identity + deleted-pitch
# uncertainty, position-level/context-free accounting under the empirical
# pitch prior) equals the substitution-only baseline E_t~U[H_sub(t)] for the
# NATIVE (match=None) linear-beta pitch kernel -- i.e. adding ins/del does not
# make the pitch problem harder in expectation than uniform-t substitutions
# alone. Insertions DILUTE per-slot substitution entropy (an inserted slot's
# target is NUL, carrying only the identity bit), which is what pays for the
# entropy the two channels add. Solved by MutualInformation/solve_mistake_rate_caps.py
# (re-run it after changing kernels, schedule, or the skew slope): shared-cap
# parity solution for the native kernel at slope 0 is c = 0.1087 (~5.1% of
# slots inserted, ~5.4% of pitches deleted in expectation). Caveats from the
# solver: the native baseline sits at 96.5% of the pitch prior entropy, so the
# parity equation mostly pins the INSERTION cap (identity entropy vs dilution);
# the deletion cap is cheap/ill-conditioned there. For the H-matched
# substitution variants no small-cap parity solution exists at all -- run
# solve_mistake_rate_caps.py (in MutualInformaiton folder) to print the per-variant numbers.
INSERTION_RATE_CAP = 0.5
DELETION_RATE_CAP = 0.5

# Training distribution of the insertion/deletion t values (dims 4-5): linear
# density f(t) = (1 - s/2) + s*t on [0, 1]; s = 0 is uniform, s < 0 skews
# toward low rates (s = -1: density 1.5 at t=0 down to 0.5 at t=1; s = -2 is
# the steepest valid ramp). Applies whenever the corruptor samples its own t
# (training and test-set eval); explicitly passed t_val bypasses it, so the
# ancestral sampler / re-noise paths are unaffected. See MistakeSimCorruptionV1.
DISTRIBUTION_SLOPE = -1.0


def hyperparam_suffix():
    """Filename suffix recording the mistake-sim corruption hyper-parameters,
    appended to checkpoint names by train.py (e.g. '_icap=0.5_dcap=0.5_slope=-1')
    so a model's corruption settings are visible from its filename and checkable
    at eval time (see check_hyperparams_match)."""
    return (f"_icap={INSERTION_RATE_CAP:g}"
            f"_dcap={DELETION_RATE_CAP:g}"
            f"_slope={DISTRIBUTION_SLOPE:g}")


def check_hyperparams_match(checkpoint_name):
    """Warn if the icap/dcap/slope values embedded in a checkpoint filename
    (see hyperparam_suffix) differ from this module's current constants --
    i.e. the eval-time corruption would not match the corruption the model was
    trained on. Filenames without embedded values (checkpoints from before the
    suffix existed) are skipped silently. Returns True when nothing mismatched."""
    import re
    current = {"icap": INSERTION_RATE_CAP, "dcap": DELETION_RATE_CAP,
               "slope": DISTRIBUTION_SLOPE}
    ok = True
    for key, cur in current.items():
        m = re.search(rf"{key}=(-?\d+(?:\.\d+)?)", checkpoint_name)
        if m is None:
            continue
        saved = float(m.group(1))
        if abs(saved - cur) > 1e-9:
            print(f">> WARNING: checkpoint was trained with {key}={saved:g} but "
                  f"mistake_sim_corruptors.py currently sets {key}={cur:g} -- the "
                  f"eval corruption will NOT match the training corruption.")
            ok = False
    return ok

_D3PM_T = 1000                 # number of diffusion timesteps (upstream uses 1000)
_D3PM_BETA_START = 1e-5        # linear beta start (see "low-end resolution" note above;
                               # 1e-4 is the DDPM/D3PM-standard, raise to it for exact
                               # upstream reproduction of the match=None schedule)
_D3PM_BETA_STOP = 0.001         # linear beta stop (D3PM original is 0.02)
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
    
    if match == "linear_transition": # match transition probabilities to t vals
         # Reparametrize t -> timestep by inverting the P(transition) curve rather
        # than an H curve. Stays entirely on `device`: P_trans is a pure kernel
        # property (no empirical prior needed), so there is no numpy / CPU round
        # trip. Like the mask/uniform branches, this solve is one-time and cached.
        
        starts, maxs = _d3pm_category_bounds() 
        K = maxs[cat] - starts[cat] + 1 # re-derive K

        Qbar = _get_d3pm_cumulative(K, device)                              # [T, K, K]
        P_trans = torch.cummax(1.0 - torch.einsum('tii->t', Qbar) / K, dim=0).values # [T] for each t the avg probability of transition = 1 -  avg prob of self transition, which is found via the diagonal.
        tval = torch.linspace(0.0, 1.0, n_tval, device=device)             # [n_tval] set of cached t-vals to retrieve from later. 
        step = torch.searchsorted(P_trans, tval).clamp_(0, _D3PM_T - 1)      # [n_tval] for each of our targets 't' get the smallest index where 't' > P_trans. That index = the transition matrix we want for that t, so then we cache it.
        _D3PM_SOLVE_CACHE[key] = step
    else:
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


_TIMESHIFT_SEC_CACHE: dict = {}  # cached per-device bin-value lookup tables (seconds)


def timeshift_token_to_sec(token):
    """Time-shift token id(s) -> the delay in seconds the token represents.

    Accepts a python int or a LongTensor of full-vocab time-shift content ids
    (TIME_SHIFT_IDS_START+1 .. VOCAB_SIZE-1) and returns the bin value in
    seconds (float for an int input, FloatTensor of the same shape for a tensor
    input). This is just TIME_BINS[token - TIME_SHIFT_IDS_START - 1].

    NOTE: ids outside the time-shift content range (pad/mask/other categories)
    are the caller's responsibility to filter out first -- they would index a
    wrong bin (or wrap around, for tensor inputs) rather than raise.
    """
    if isinstance(token, torch.Tensor):
        key = str(token.device)
        if key not in _TIMESHIFT_SEC_CACHE:
            _TIMESHIFT_SEC_CACHE[key] = torch.tensor(
                tokenizer.TIME_BINS, dtype=torch.float32, device=token.device)
        return _TIMESHIFT_SEC_CACHE[key][token - (tokenizer.TIME_SHIFT_IDS_START + 1)]
    return float(tokenizer.TIME_BINS[int(token) - (tokenizer.TIME_SHIFT_IDS_START + 1)])


def sec_to_timeshift_token(sec):
    """Delay in seconds -> nearest time-shift token id (inverse of
    timeshift_token_to_sec, up to quantization).

    Accepts a python number or a FloatTensor and returns an int / LongTensor of
    full-vocab time-shift content ids. The TIME_BINS grid is non-uniform
    (20ms / 100ms / 1s regions), so "nearest" is found by bucketizing against
    the midpoints between consecutive bins. Values outside [0, 20] sec clamp
    to the first / last bin.
    """
    if isinstance(sec, torch.Tensor):
        key = (str(sec.device), "mid")
        if key not in _TIMESHIFT_SEC_CACHE:
            bins = tokenizer.TIME_BINS
            _TIMESHIFT_SEC_CACHE[key] = torch.tensor(
                (bins[1:] + bins[:-1]) / 2.0, dtype=torch.float32, device=sec.device)
        idx = torch.bucketize(sec.float(), _TIMESHIFT_SEC_CACHE[key])
        return tokenizer.TIME_SHIFT_IDS_START + 1 + idx
    idx = int(np.abs(tokenizer.TIME_BINS - float(sec)).argmin())
    return tokenizer.TIME_SHIFT_IDS_START + 1 + idx


def clean_insertions(seq, preserve_timing=True):
    """Remove inserted (NUL-pitch) notes from note-aligned sequences.

    seq: LongTensor [B, S] (S divisible by 4) of [pitch, vel, dur, shift]
    4-token note tuples with any PAD confined to the tail. NUL-pitch notes are
    the model's "this note should not exist" markers (insertion detections);
    this strips them so the sequence is clean real-note tuples + PAD again --
    the mistake corruptor's input contract, and the desired output format.

    preserve_timing=True:  each removed note's time-shift (in seconds) is
        accumulated into the closest previous real note's shift, so the total
        timing of the sequence is preserved up to bin re-quantization (the
        combined shift snaps to the nearest TIME_BINS value; totals above the
        20 s top bin clamp to it). Leading NUL notes have no previous real
        note to donate to, so their shift is dropped -- consistent with how
        insertion created it (a leading mistake's shift is fabricated noise,
        not borrowed from a real note).
    preserve_timing=False: removed notes' shifts are simply dropped
        (the legacy _compact_nul_notes behavior; total timing shrinks).

    Slots whose shift token is not a real time-shift id (PAD / mask / OOV)
    contribute 0 seconds. Kept notes are left-shifted and the freed tail is
    PAD-filled. Returns a new [B, S] LongTensor.
    """
    B, S = seq.shape
    dev = seq.device
    n_slots = S // 4
    pitch = seq[:, 0::4]                                          # [B, n_slots]
    shift_tok = seq[:, 3::4]                                      # [B, n_slots]
    lo_s, hi_s = tokenizer.TIME_SHIFT_IDS_START + 1, tokenizer.VOCAB_SIZE - 1

    nul = pitch == tokenizer.MISTAKE_ID
    # keep everything that is neither a NUL note nor a PAD slot (mirrors the
    # legacy compaction; malformed pitch tokens are kept rather than silently
    # dropped, and can still absorb donated time below).
    keep = ~nul & (pitch != tokenizer.PAD_ID)

    new_shift_tok = shift_tok
    if preserve_timing:
        # seconds represented by each slot's shift token (0 for invalid tokens)
        valid_shift = (shift_tok >= lo_s) & (shift_tok <= hi_s)
        secs = torch.zeros(B, n_slots, dtype=torch.float32, device=dev)
        if valid_shift.any():
            secs[valid_shift] = timeshift_token_to_sec(shift_tok[valid_shift])

        # index of the closest kept slot at-or-before each slot; -1 = none yet
        slot_ids = torch.arange(n_slots, device=dev)
        prev_keep = torch.cummax(torch.where(keep, slot_ids, -1), dim=1).values  # [B, n_slots]

        # every non-leading NUL donates its seconds to its previous kept note
        donor = nul & (prev_keep >= 0)
        add = torch.zeros(B, n_slots, dtype=torch.float32, device=dev)
        add.scatter_add_(1, prev_keep.clamp(min=0), secs * donor)  # non-donors add 0

        upd = keep & (add > 0)
        if upd.any():
            new_shift_tok = shift_tok.clone()
            new_shift_tok[upd] = sec_to_timeshift_token(secs[upd] + add[upd])

    # compact: kept note j of row b moves to slot dest[b, j]
    dest = keep.long().cumsum(1) - 1
    out = torch.full_like(seq, tokenizer.PAD_ID)
    b_idx, s_idx = keep.nonzero(as_tuple=True)
    d = dest[b_idx, s_idx]
    for off in range(3):
        out[b_idx, 4 * d + off] = seq[b_idx, 4 * s_idx + off]
    out[b_idx, 4 * d + 3] = new_shift_tok[b_idx, s_idx]
    return out


def _apply_insertion_mistakes(batch, valid, cat_idx, t_ins, timeshift_mode="0"):
    """Insert whole mistake notes at random note slots, rebuilding the batch.

    Assumes each sequence is contiguous [pitch, vel, dur, shift] tuples starting
    at position 0, followed only by PAD (so `valid.sum(1)` is divisible by 4 and
    position % 4 identifies the category).

    Returns (batch, corrupt_batch, valid, cat_idx, corruption_mask), all [B, S]
    and re-aligned to the rebuilt sequences:
        batch:           new TARGET -- real notes keep ALL original values;
                         inserted notes are [NUL, rand vel, rand dur, NUL]
                         (NUL shift = ground truth "this note takes no time")
        corrupt_batch:   what the model sees -- like batch, but inserted notes
                         get a random real pitch and a share of the preceding
                         real note's shift (that note's own shift shrinks so
                         the group total is preserved); leading mistakes get a
                         uniform random shift
        valid:           recomputed over CORRUPT_BATCH: flags positions the
                         later corruption stages may act on. 1 at all real
                         content including inserted pitch/shift (fair game for
                         further deletion/substitution); 0 at PAD and at
                         inserted vel/dur (already uniform random, and they
                         must stay identical to the target for the masked loss)
        cat_idx:         structural (position % 4; rows are note-aligned)
        corruption_mask: 1 everywhere except inserted vel/dur slots (= the
                         prediction_mask: no ground truth exists there)
    """
    B, S = batch.shape
    dev = batch.device
    starts, maxs = _d3pm_category_bounds()

    # 1. Determine how many insertions each sequence gets: one coin flip per
    #    valid pitch token, at P = the insertion-rate `t_ins` (a [B] per-sequence
    #    rate the caller slices from its own layout), so the count scales with the
    #    valid (non-buffer) sequence length.
    sel = valid & (cat_idx == 0)
    insert_rng = torch.rand(B, S, device=dev)
    insert_thresh = t_ins.reshape(-1, 1)          # [B, 1] per-sequence insertion rate
    n_ins = (INSERTION_RATE_CAP
             * (sel & (insert_rng < insert_thresh)).sum(1)).round().long()   # [B] insertions per sequence

    # 2. Reserve space for originals + insertions, EXCLUDING the buffer/PAD
    #    region (we never insert mistakes into it). Work at note granularity:
    #    each row has n_notes original notes + n_ins mistakes = total_slots
    #    4-token slots. The working width is the widest row's token count.
    n_notes = valid.sum(1) // 4                                              # [B] original notes per row
    total_slots = n_notes + n_ins                                            # [B] note slots after insertion
    max_slots = int(total_slots.max())
    W = 4 * max_slots

    # 3. Pick WHICH slots hold mistakes: n_ins[b] unique, uniformly random
    #    slots among row b's total_slots[b]. Rank a uniform sample per slot
    #    (out-of-range slots forced to +inf so they are never picked); the
    #    n_ins smallest ranks win -- equivalent to sampling without replacement.
    slot_id = torch.arange(max_slots, device=dev)                            # [max_slots]
    slot_in_range = slot_id < total_slots[:, None]                           # [B, max_slots] this just 0s pad/EOS slots
    r = torch.rand(B, max_slots, device=dev).masked_fill(~slot_in_range, float("inf"))
    order = r.argsort(1)                     # [B, max_slots] slot indices, smallest draw first
    # order[b, :n_ins[b]] are the winning slots; flag them directly:
    # is_mistake_slot[b, order[b, k]] = (k < n_ins[b])
    is_mistake_slot = torch.zeros(B, max_slots, dtype=torch.bool, device=dev)
    is_mistake_slot.scatter_(dim=1, index=order, src=(slot_id < n_ins[:, None]))             # [B, max_slots] puts 1 at each randomly selected position

    # 4. Fill the slots with the original notes in order: the j-th
    #    non-mistake slot of row b receives original note j (running count via
    #    cumsum). Original PAD is dropped automatically -- no slot was reserved
    #    for it. Expand slot-level indices to token level with pos = 4*slot+off
    #    and gather.
    keep_slot = slot_in_range & ~is_mistake_slot                             # slot that should hold original notes
    src_note = keep_slot.long().cumsum(1) - 1                                # [B, max_slots] which original note should fill each slot (note, if the first note is a NUL then the first value is -1, we will fix this later)
    slot_of_tok = torch.arange(W, device=dev) // 4                           # [W] assigns each set of 4 tokens to the same note index
    off_of_tok = torch.arange(W, device=dev) % 4                             # [W] 0=pitch 1=vel 2=dur 3=shift to select the right type of token to put in each slot
    src_pos = (4 * src_note[:, slot_of_tok] + off_of_tok).clamp_(0, S - 1)   # [B, W] convert from note-level granularity to token-level granularity. Clamp keeps us from getting negative indecies or indecies that don't exist.
    keep_tok = keep_slot[:, slot_of_tok]           # [B, W] slot-level keep mask -> token level (each slot's flag repeated 4x) so 4 1s for every note being keept.
    copied = batch.gather(1, src_pos)              # [B, W] copied[b, t] = batch[b, src_pos[b, t]]. Has garbage extra note copies where keep_tok is False. We will fix this momentarily.
    pad = torch.full_like(copied, tokenizer.PAD_ID)
    long_seq = torch.where(keep_tok, copied, pad)  # [B, W] originals in kept slots, PAD elsewhere (many 'original' copies may still occupy mistake slots)
    long_seq[is_mistake_slot[:, slot_of_tok]] = tokenizer.MISTAKE_ID         # mistakes = [NUL, NUL, NUL, NUL] (finally we have a sequence with originals and mistakes places appropriately.)

    # 5. Pad/slice back to the fixed length S: rows shorter than S keep their
    #    PAD tail; tokens pushed past S-1 fall off the right.
    if W < S: # Just in case num_pads > num_inserts across the whole batch
        long_seq = torch.cat([long_seq, torch.full((B, S - W), tokenizer.PAD_ID,
                                                   dtype=long_seq.dtype, device=dev)], dim=1)
    batch = long_seq[:, :S].contiguous() # Assign new sequence (with insertions) to the batch

    # 6. Masks, computed while inserted notes are still all-NUL (that is what
    #    identifies them): the vel/dur slots of inserted notes have no ground
    #    truth, so they are excluded from the loss (corruption_mask = 0) and
    #    from downstream deletion/substitution (valid = 0, applied at the end).
    off = torch.arange(S, device=dev) % 4
    is_null = batch == tokenizer.MISTAKE_ID
    ins_veldur = is_null & ((off == 1) | (off == 2))
    corruption_mask = torch.ones(B, S, dtype=torch.long, device=dev)
    corruption_mask[ins_veldur] = 0

    # 7. Give inserted notes plausible vel/dur values (uniform over each
    #    category's tokens). These land in the TARGET too: with the loss masked
    #    out, the model is forced to copy them through, and target==input keeps
    #    that copy consistent.
    for c in (1, 2):
        m = is_null & (off == c)
        batch[m] = torch.randint(starts[c], maxs[c] + 1, (int(m.sum()),), device=dev)

    # 7.5. Create the corrupted copy NOW: it shares the rebuilt structure and
    #    the inserted vel/dur (copy-through slots). Everything from here on is
    #    written to ONE of the two copies -- shifts (step 8) and pitches
    #    (step 9) go to corrupt_batch only; the target keeps NUL there.
    corrupt_batch = batch.clone()

    if timeshift_mode == "0": # Make mistakes have a target time-shift value of 0 (note: the corrupted time-shifts are distributed different to avoid hinting to the model about which notes are insertions based on time-shift = 0)
        m = is_null & (off == 3)
        batch[m] = starts[3]

    # 8. Inserted time-shifts, at note-slot granularity (slot s = tokens
    #    4s..4s+3, so slot pitch = batch[:, 0::4], slot shift = batch[:, 3::4]).
    #    Two cases:
    #      (a) LEADING mistakes (no real note anywhere before them in the row):
    #          there is no timing to borrow, so their shift token is sampled
    #          uniformly, like vel/dur were.
    #      (b) all other mistakes: the closest real note BEFORE a run of
    #          mistakes has its shift D split randomly among itself + that run
    #          (normalized Exp(1) draws = uniform over the simplex), so the
    #          group's total time stays D up to bin quantization.
    #    Written into corrupt_batch ONLY. The target keeps the original shift
    #    on real notes and NUL on inserted notes, so the ground truth reads
    #    "restore the real note's full shift, and this note takes no time".
    n_slots = S // 4
    slot_ids = torch.arange(n_slots, device=dev)                     # [n_slots]
    slot_pitch = batch[:, 0::4]                                      # [B, n_slots] each slot's pitch token
    shifts = batch[:, 3::4]                                          # [B, n_slots] TARGET shift tokens (read-only here: the source of original D values)
    c_shifts = corrupt_batch[:, 3::4]                                # [B, n_slots] CORRUPT shift tokens (view -- writes hit corrupt_batch)
    mistake_slot = slot_pitch == tokenizer.MISTAKE_ID                # [B, n_slots]
    real_slot = (slot_pitch >= starts[0]) & (slot_pitch <= maxs[0])  # [B, n_slots] real notes (PAD slots are neither)
    # index of the closest real slot at-or-before each slot; -1 = none yet.
    # cummax carries the latest real slot's index rightward.
    prev_real = torch.cummax(torch.where(real_slot, slot_ids, -1), dim=1).values  # [B, n_slots] puts the slot index (id) of the last real-note slot in each non-insert position. -1 at insert positions which get over-written by the cummax except at the very start.

    # (a) leading mistakes: uniform random shift token (corrupt only)
    lead = mistake_slot & (prev_real < 0)                            # [B, n_slots] True at leading mistake slots
    c_shifts[lead] = torch.randint(starts[3], maxs[3] + 1, (int(lead.sum()),), device=dev) # insert random time-shift tokens

    # (b) each remaining mistake belongs to the group of its preceding real
    #     slot; the real slot belongs to its own group. Split each group's D
    #     proportionally to per-slot Exp(1) draws -- a group-wise softmax:
    #     positive weight per slot, normalized by the group's weight total
    #     (groups with no mistakes get share = D, and the shift round-trips to
    #     the same token unchanged).

    # which slots take part in a split: real notes + non-leading mistakes
    member = (real_slot | mistake_slot) & (prev_real >= 0)           # [B, n_slots] bool
    # each slot's group key = the slot index of its group's real note
    group = prev_real.clamp(min=0)                                   # [B, n_slots] (clamp: give inital mistakes a legal dummy key)

    # -- each group's time budget D, broadcast to all its members --
    # read from `shifts` (the TARGET view): real notes still hold their
    # original, un-split shift tokens there.
    safe_shifts = torch.where(real_slot, shifts, starts[3])          # [B, n_slots] shift tokens, with a legal dummy token (0 secs) at non-real slots (value never used)
    slot_secs = timeshift_token_to_sec(safe_shifts)                  # [B, n_slots] secs: meaningful at real slots only 
    D = slot_secs.gather(1, group)                                   # [B, n_slots] secs: every slot now holds ITS GROUP's real-note total

    # -- random partition weights, normalized within each group --
    u = torch.rand(B, n_slots, device=dev).clamp_min(1e-12)          # [B, n_slots] uniform draws (clamp: -log(0) = inf)
    e = -torch.log(u)                                                # [B, n_slots] Exp(1) draws = unnormalized partition weights. This prevents any bias twoard equal timeshift splits between notes
    e = e * member                                                   # [B, n_slots] zero out non-members so they add nothing to any group
    group_sum = torch.zeros(B, n_slots, device=dev)                  # [B, n_slots] accumulator
    group_sum.scatter_add_(1, group, e)                              # group_sum[b, group[b,s]] += e[b,s]: each group's weight total, stored at its key slot. Non-key/non-first positions of the group get the value 0
    denom = group_sum.gather(1, group)                               # [B, n_slots] each slot's group total, broadcast back to the members. So now the total value of the group is recorded at each group member position.
    frac = e / denom.clamp_min(1e-12)                                # [B, n_slots] this slot's fraction of its group (sums to 1 within a group)

    # -- assign each member its share of the group's time --
    # Quantizing each share independently lets rounding errors accumulate (a
    # group of tiny shares can collectively round its whole D away). Instead,
    # snap the group's CUMULATIVE boundaries to the grid and give each member
    # the difference of consecutive snapped boundaries. The errors telescope:
    # the diffs sum to the last boundary, which is exactly D. Caveat: the grid
    # is non-uniform (20ms/100ms/1s regions), so a diff whose two boundaries
    # straddle a region border may itself be off-grid and re-quantize with up
    # to half the coarser bin of error; boundaries within one region (e.g. any
    # group with D <= 0.98s) are exact.
    share = frac * D                                                 # [B, n_slots] secs (exact, pre-quantization)
    cum_sum = share.cumsum(1)                                            # [B, n_slots] running total along the whole row
    cum_sum_at_key = cum_sum.gather(1, group)                                # [B, n_slots] running total at each member's group key
    share_at_key = share.gather(1, group)                            # [B, n_slots] the key slot's own share
    boundary = cum_sum - (cum_sum_at_key - share_at_key)                     # [B, n_slots] cumulative share WITHIN the group (first member = own share, last member = D). We subtract everything except the position's own value from the cum_sum at each position.
    bq = timeshift_token_to_sec(sec_to_timeshift_token(boundary))    # [B, n_slots] boundary snapped to the token grid (monotone, so diffs stay >= 0)
    prev_bq = torch.cat([torch.zeros(B, 1, device=dev), bq[:, :-1]], dim=1)  # [B, n_slots] the previous member's snapped boundary...
    prev_bq = torch.where(real_slot, 0.0, prev_bq)                   # ...except a group's FIRST member (its real note) starts from boundary 0
    c_shifts[member] = sec_to_timeshift_token((bq - prev_bq)[member])  # member's share = diff of snapped boundaries -> token, into CORRUPT (leading mistakes & PAD untouched)

    # 9. Inserted pitches: in the corrupted copy they become random real
    #    pitches (what the erroneous note sounds like). The target keeps NUL
    #    there -- that IS the ground truth ("remove this note").
    b_p, s_p = (is_null & (off == 0)).nonzero(as_tuple=True) # get all inserted pitches
    corrupt_batch[b_p, s_p] = torch.randint(starts[0], maxs[0] + 1, (b_p.numel(),), device=dev) # set them to random uniform values

    # 10. Recompute bookkeeping for the rebuilt sequences. `valid` flags the
    #     positions of CORRUPT_BATCH that the later corruption stages may act
    #     on: all real content -- including inserted pitches and time-shifts,
    #     which are fair game for further deletion/substitution -- except
    #     inserted vel/dur. Those are excluded only because they are already
    #     uniform random (more noise adds nothing) and must stay identical
    #     between input and target so the masked loss has nothing to propagate.
    #     cat_idx is structural now (position % 4): the rebuilt rows are
    #     note-aligned, and a value-based lookup would misfile the target's
    #     NUL tokens. The bounds check runs on corrupt_batch (real tokens at
    #     inserted positions; PAD tail fails it and drops out).
    cat_idx = off.expand(B, S)
    category_starts = torch.tensor(starts, device=dev)
    category_maxs = torch.tensor(maxs, device=dev)
    valid = ((corrupt_batch >= category_starts[cat_idx]) & (corrupt_batch <= category_maxs[cat_idx])
             & corruption_mask.bool())

    return batch, corrupt_batch, valid, cat_idx, corruption_mask


# ██    ██ ███████ ██████  ███████ ██  ██████  ███    ██      ██ 
# ██    ██ ██      ██   ██ ██      ██ ██    ██ ████   ██     ███ 
# ██    ██ █████   ██████  ███████ ██ ██    ██ ██ ██  ██      ██ 
#  ██  ██  ██      ██   ██      ██ ██ ██    ██ ██  ██ ██      ██ 
#   ████   ███████ ██   ██ ███████ ██  ██████  ██   ████      ██ 
                                                               
                                                               

def MistakeSimCorruptionV1(batch, attention_masks, match=None, t_val=None,
                           distribution_slope=None):
    """
    distribution_slope: shapes the TRAINING distribution of the insertion- and
        deletion-rate t values (dims 4-5) when t_val is None. They are drawn
        from the linear density f(t) = (1 - s/2) + s*t on [0, 1] instead of
        uniform; s = 0 is exactly uniform, s < 0 skews toward low rates
        (s = -1: density 1.5 at t=0 down to 0.5 at t=1; s = -2 is the
        steepest valid ramp, 2(1-t)). Valid range [-2, 2]. None (default)
        uses the module hyper-parameter DISTRIBUTION_SLOPE, so training and
        test-set eval pick up the file-level setting automatically. The four
        substitution dims always stay uniform -- they are part of the
        matched-H cross-kernel protocol, which assumes every kernel trains on
        the same t distribution. Explicitly passed t_val bypasses sampling, so
        the slope never affects the ancestral sampler / re-noise paths.
    """
    if distribution_slope is None:
        distribution_slope = DISTRIBUTION_SLOPE
    if not -2.0 <= distribution_slope <= 2.0:
        raise ValueError(f"distribution_slope must be in [-2, 2], got {distribution_slope}")
    B = batch.shape[0]
    starts, maxs = _d3pm_category_bounds()
    category_starts = torch.tensor(starts, device=batch.device)
    category_maxs = torch.tensor(maxs, device=batch.device)
    Ks = [m - s + 1 for s, m in zip(starts, maxs)]
    ncat = category_starts.numel() + 2 # +2 for insertions and deletions

    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    min_bounds = category_starts[cat_idx]
    max_bounds = category_maxs[cat_idx]
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds) # Note: we assume here that no mistakes (null pitches) have been introduced prior to this

    # 1. Get the per-(sample, category) conditioning t_vals: provided levels, or
    #    sample t ~ U(0,1) when training. This is schedule-agnostic -- `match` only
    #    affects how t maps to a timestep in step 2.
    if t_val is not None:
        # per-dimension levels [6]/[1,6]: [pitch-sub, vel, dur, shift, insert, delete]
        # (broadcast over the batch); scalar also ok. A [B, 6] tensor gives
        # per-SAMPLE levels (used by test_with_resample.py, where each sample
        # anneals from its own starting t).
        t_vals = torch.as_tensor(t_val, dtype=torch.float32, device=batch.device)
        if t_vals.dim() == 2 and t_vals.shape[0] == B and t_vals.shape[1] == ncat:
            t_vals = t_vals.contiguous()
        else:
            t_vals = t_vals.reshape(1, -1).expand(B, ncat).contiguous()
    else:
        t_vals = torch.rand(B, ncat, device=batch.device)
        if distribution_slope != 0.0:
            # Inverse-CDF sampling of the linear density f(t) = a + s*t
            # (a = 1 - s/2), in the rationalized form that is exact and
            # stable across the whole slope range (s -> 0 reduces to t = u).
            # Applied to the insertion/deletion dims only (see docstring).
            s = distribution_slope
            a = 1.0 - 0.5 * s
            u = t_vals[:, 4:6]
            t_vals[:, 4:6] = 2.0 * u / (a + torch.sqrt(a * a + 2.0 * s * u))

    # 2. Map t_vals -> diffusion timestep `step` per the schedule.
    if match is None:
        step = (t_vals * (_D3PM_T - 1)).round().long().clamp_(0, _D3PM_T - 1)
    else:
        step = torch.zeros_like(t_vals, dtype=torch.long)  # cols 4-5 (insert/delete rates) have no kernel timestep; they stay 0 and are never read
        for c in range(ncat-2): # -2 because we can't entropy match the insertions and deletions
            lut = _solve_d3pm_timestep(match, c, batch.device)        # [n_tval] timesteps in {0..T-1}
            n_tval = lut.numel()
            idx = (t_vals[:, c] * (n_tval - 1)).round().long().clamp_(0, n_tval - 1)
            step[:, c] = lut[idx]


    # 3. Apply insertions and deletions
    # Insertions: rebuild the sequences with mistake notes at random note slots
    # (see _apply_insertion_mistakes for the step-by-step). Everything the
    # sections below index against comes back re-aligned.
    batch, corrupt_batch, valid, cat_idx, corruption_mask = _apply_insertion_mistakes(
        batch, valid, cat_idx, t_vals[:, 4])            # col 4 = insertion rate

    # Deletions
    sel = valid & (cat_idx == 0) # applys only to the pitch catagory
    # u ~ U(0,1) at every position; AND-ing with `sel` below means only valid pitch
    # positions can ever qualify for deletion. P(delete) = the deletion-rate t_val.
    delete_rng = torch.rand(B, batch.shape[1], device=batch.device)
    delete_thresh = (DELETION_RATE_CAP * t_vals[:, 5]).unsqueeze(1)  # [B, 1]; col 5 = deletion rate (effective = cap * t)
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
        # x0 is read from CORRUPT_BATCH, not the target: they are identical at
        # every position untouched by insertion, but at inserted pitch/shift
        # positions the target holds NUL (outside every kernel's range) while
        # corrupt holds the real token the extra noise should be applied to 
        # (should at least for time-shift, no cost for others so we don't bother to exclude them).
        x0_local = corrupt_batch[bsel, ssel] - lo              # [n] get id of each token "normalized" within it's respective catagory range (0 - K-1)
        cdf_rows = cdf[st, x0_local]                           # [n, K] CDF of q(x_t | x_0)
        u = torch.rand(cdf_rows.shape[0], 1, device=batch.device)
        samp_local = torch.searchsorted(cdf_rows, u).squeeze(1).clamp_(max=K - 1)  # inverse-CDF (Get the index of the token with >= u cdf value)
        corrupt_batch[bsel, ssel] = lo + samp_local # add back lo to get tokens back in original full-vocab range.

    return batch, corrupt_batch, corruption_mask, t_vals

# number of t_val dimensions this corruptor conditions on: the 4 per-category
# substitution levels + the insertion rate (col 4) + the deletion rate (col 5).
# Read into ModelConfig.corrupt_dims by the train/test scripts.
MistakeSimCorruptionV1.corruption_dimensions = (1, 2)   # (n_cat_groups, n_global): 1 sub level/category + insert, delete

             
# ██    ██ ███████ ██████  ███████ ██  ██████  ███    ██     ██████  
# ██    ██ ██      ██   ██ ██      ██ ██    ██ ████   ██          ██ 
# ██    ██ █████   ██████  ███████ ██ ██    ██ ██ ██  ██      █████  
#  ██  ██  ██      ██   ██      ██ ██ ██    ██ ██  ██ ██     ██      
#   ████   ███████ ██   ██ ███████ ██  ██████  ██   ████     ███████ 
                                                                   
                                                                       

def MistakeSimCorruptionV2(batch, attention_masks, t_val=None):
        
    B = batch.shape[0]
    starts, maxs = _d3pm_category_bounds()
    category_starts = torch.tensor(starts, device=batch.device)
    category_maxs = torch.tensor(maxs, device=batch.device)
    Ks = [m - s + 1 for s, m in zip(starts, maxs)]
    ncat = category_starts.numel()*2 + 2 # *2 for sample width catagories +2 for insertions and deletions (ncat = noise catagories)

    cat_idx = (torch.bucketize(batch, category_starts, right=True) - 1).clamp_(min=0)
    min_bounds = category_starts[cat_idx]
    max_bounds = category_maxs[cat_idx]
    valid = attention_masks.bool() & (batch >= min_bounds) & (batch <= max_bounds) # Note: we assume here that no mistakes (null pitches) have been introduced prior to this

    # 1. Per-(sample, dim) conditioning t_vals. Layout (10 dims):
    #    [p_pitch, p_vel, p_dur, p_shift, std_pitch, std_vel, std_dur, std_shift,
    #     insert, delete] -- per-category values first (4 substitution
    #    PROBABILITIES at 0-3, then 4 substitution STDs at 4-7, so the std for
    #    category c sits at 4+c), then the GLOBAL fields insert/delete at 8-9.
    #    Keeping the two globals at the tail lets model.py split conditioning into
    #    per-category groups + a global tail from corrupt_dims alone (n_groups =
    #    dims // n_cat, n_global = dims % n_cat). When t_val is None (training)
    #    every dim is sampled U(0,1); the gated-Gaussian mixture makes the
    #    substitution rate linear in p, so no schedule/match reparametrization is
    #    needed (unlike V1).
    if t_val is None:
        t_vals = torch.rand(B, ncat, device=batch.device)
    else:
        t_vals = torch.as_tensor(t_val, dtype=torch.float32, device=batch.device)
        if t_vals.dim() == 2 and t_vals.shape[0] == B and t_vals.shape[1] == ncat:
            t_vals = t_vals.contiguous()
        else:
            t_vals = t_vals.reshape(1, -1).expand(B, ncat).contiguous()
    
    # 2. Apply insertions and deletions (the global fields, at the tail 8-9)
    # Insertions: rebuild the sequences with mistake notes at random note slots
    # (see _apply_insertion_mistakes for the step-by-step). Everything the
    # sections below index against comes back re-aligned.
    batch, corrupt_batch, valid, cat_idx, corruption_mask = _apply_insertion_mistakes(
        batch, valid, cat_idx, t_vals[:, 8])            # col 8 = insertion rate

    # Deletions
    sel = valid & (cat_idx == 0) # applys only to the pitch catagory
    # u ~ U(0,1) at every position; AND-ing with `sel` below means only valid pitch
    # positions can ever qualify for deletion. P(delete) = the deletion-rate t_val.
    delete_rng = torch.rand(B, batch.shape[1], device=batch.device)
    delete_thresh = (DELETION_RATE_CAP * t_vals[:, 9]).unsqueeze(1)  # [B, 1]; col 9 = deletion rate (effective = cap * t)
    delete_positions = sel & (delete_rng < delete_thresh)
    b_del_pos, s_del_pos = delete_positions.nonzero(as_tuple=True)
    corrupt_batch[b_del_pos, s_del_pos] = tokenizer.MISTAKE_ID
    valid = valid & ~delete_positions # We don't want to substitute deleted notes

    # 3. Substitutions: for each valid position an independent Bernoulli(p_c)
    #    gate (p_c = t_vals[:, c]) decides whether a Gaussian jump is APPLIED;
    #    applied positions move by std = t_vals[:, 4+c] * Ks[c] tokens, rounded to
    #    the nearest token and REFLECTED back into the category at its boundaries.
    #    `p` = how often a substitution is attempted, `std` = how far it moves
    #    (independent knobs, no cumulative kernel / schedule). std=0 is a true
    #    no-op, so P(actual change) = p only once std is wide enough that jumps
    #    rarely round to 0, and -> 0 as std -> 0 -- the same "operation
    #    probability" reading as the insert/delete rates. Written to corrupt_batch
    #    only; target keeps GT.
    #
    #    Boundary handling is a REFLECTION (triangle-wave fold), not a hard clamp.
    #    A clamp dumps the entire out-of-range Gaussian tail onto the two edge
    #    tokens -- for wide std that is a huge fraction of the mass (e.g. ~60% at
    #    sigma=K for a mid-range note), producing big spikes at the category
    #    edges. Folding instead bounces excursions back inside, so a wide jump
    #    spreads toward UNIFORM (matching D3PM's wide-noise limit, whose kernel is
    #    doubly-stochastic with a uniform stationary) with no edge pile-up, and
    #    std still increases spread monotonically up to that uniform ceiling.
    S = batch.shape[1]
    for c, K in enumerate(Ks):
        p_c   = t_vals[:, c].unsqueeze(1)              # [B, 1] P(substitute) for category c
        std_c = (t_vals[:, 4 + c] * K).unsqueeze(1)    # [B, 1] jump std (index 4+c), in tokens
        sel   = valid & (cat_idx == c)
        gate  = sel & (torch.rand(B, S, device=batch.device) < p_c)   # [B, S] per-position Bernoulli
        bi, si = gate.nonzero(as_tuple=True) # get indcies of values to be changed
        if bi.numel() == 0: # if there are no positions to corrupt
            continue
        x0    = corrupt_batch[bi, si]
        delta = torch.randn(bi.numel(), device=batch.device) * std_c[bi, 0]   # sample from Gaussian N(0, std_c) for each selected position (note: low std means few or no actual change)
        # Reflect the proposed landing y into [lo, hi] via a triangle-wave fold:
        # fold y-lo into [0, 2W) (W = hi-lo), then mirror the upper half back down
        # so z lands in [0, W]; iterating this way keeps arbitrarily large jumps
        # in range (a single sign-flip would not). lo+z is in [lo, hi] by
        # construction, so rounding stays in-range with no clamp needed.
        lo, hi = int(starts[c]), int(maxs[c])
        W = hi - lo                                                     # category width in tokens (>=1)
        y = x0.float() + delta                                         # proposed landing (pre-round)
        z = torch.remainder(y - lo, 2 * W)                            # Reflects < lo values, > hi values get stored in the reflection and handled next. VERY large or VERY small values also work out, but why is too long to explain in a comment.
        z = torch.where(z > W, 2 * W - z, z)                          # reflect upper half -> [0, W]
        new = torch.round(lo + z).long()                             # back to token ids, guaranteed in-range
        corrupt_batch[bi, si] = new

    return batch, corrupt_batch, corruption_mask, t_vals
    




MistakeSimCorruptionV2.corruption_dimensions = (2, 2)   # (n_cat_groups, n_global): prob+std/category + insert, delete









