"""
Evaluation script for the Symbolic Music Diffusion model.

Loads a trained DIT checkpoint, runs it on the held-out test set, and
reports a semantic reconstruction quality metric that is aware of each
token attribute's numeric meaning:

  pitch / velocity  →  direct integer distance  (semitones / velocity units)
  duration / time_shift  →  distance in seconds  (via TIME_BINS lookup)

Alongside reconstruction quality it reports the FALSE-POSITIVE CHANGE RATE per
attribute -- how often the model rewrites a token the corruption left already
correct (over-correction), the substitution-side twin of the insertion FP-NUL
rate. Every table is printed ONCE, aggregated over all --runs runs; per-run
numbers go to disk (and wandb) rather than to the console.
"""

import argparse
import csv
import dataclasses
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# This script lives in eval_scripts/ but the model / tokenizer / corruptor
# modules it evaluates live in the repo root, so the root goes on sys.path
# before they are imported. Data and output defaults below are anchored to the
# same root, so the script behaves identically from any working directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import model as model_lib
import tokenizer
import dataloader
import corruptors
import gaussian_corruptors as gc
import mistake_sim_corruptors

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

WANDB_PROJECT = "symbolic-music-diffusion"
WANDB_ENTITY  = "symbolic-music-diffusion"

# Registry for the optional manual `--corruptor` override. Mirrors train.py's
# _CORRUPTORS so the same names work end-to-end. The default path does NOT use
# this -- it auto-detects from the checkpoint directory via _detect_corruptor.
_CORRUPTORS = {
    'GaussianCorruptionDenseBase':  gc.GaussianCorruptionDenseBase,
    'OGDiscreteGaussianCorruption': gc.OGDiscreteGaussianCorruption,
    'D3PMGaussianCorruption':       gc.D3PMGaussianCorruption,
    'MaskingCorruption':            corruptors.MaskingCorruption,
    'UniformCorruption':            corruptors.UniformCorruption,
    'MistakeSimCorruptionV1':       mistake_sim_corruptors.MistakeSimCorruptionV1,
    'MistakeSimCorruptionV2':       mistake_sim_corruptors.MistakeSimCorruptionV2,
}


def _detect_corruptor(corruption_label: str):
    """Map a checkpoint's corruption-dir name to (corruptor, variant, sub_variant).

    Checkpoints live at saved_models/<size>/<corruption_label>/<name>.pt, where
    <corruption_label> is built by train.py's _corruptor_run_label as
    '_'.join([corruptor.__name__, variant?, sub_variant?]). This inverts that so
    test.py corrupts the test set with the SAME forward process the model was
    trained on -- the eval-side analogue of generate.py's _detect_kernel (which
    builds the ancestral re-noise kernel). `variant` is forwarded to the
    dataloader as variant=, `sub_variant` as match=.

    Returns (corruptor, variant, sub_variant), or None if the label isn't a
    recognized corruptor (caller then asks for an explicit --corruptor).

    No t_val is involved: the dataloader samples a random per-category corruption
    level for every sequence, so across the whole test set the levels average out
    in expectation -- exactly what we want for a denoising-quality eval.
    """
    # D3PM: optional sub-variant (mask/uniform) H-match; never a variant.
    if corruption_label.startswith("D3PMGaussianCorruption"):
        sub = (corruption_label[len("D3PMGaussianCorruption_"):]
               if corruption_label.startswith("D3PMGaussianCorruption_") else None)
        return (gc.D3PMGaussianCorruption, None, sub)
    # Dense base: variant D1, or D2 with an optional sub-variant (mask/uniform).
    if corruption_label == "GaussianCorruptionDenseBase_D1":
        return (gc.GaussianCorruptionDenseBase, "D1", None)
    if corruption_label.startswith("GaussianCorruptionDenseBase_D2"):
        sub = (corruption_label[len("GaussianCorruptionDenseBase_D2_"):]
               if corruption_label.startswith("GaussianCorruptionDenseBase_D2_") else None)
        return (gc.GaussianCorruptionDenseBase, "D2", sub)
    # OG add-and-clamp gaussian. "DiscreteGaussianCorruption" is the legacy dir
    # name from before the rename to OGDiscreteGaussianCorruption (see generate.py).
    if corruption_label in ("OGDiscreteGaussianCorruption", "DiscreteGaussianCorruption"):
        return (gc.OGDiscreteGaussianCorruption, None, None)
    if corruption_label == "MaskingCorruption":
        return (corruptors.MaskingCorruption, None, None)
    if corruption_label == "UniformCorruption":
        return (corruptors.UniformCorruption, None, None)
    # Mistake-sim V2: gated-Gaussian mixture, no sub-variant.
    if corruption_label.startswith("MistakeSimCorruptionV2"):
        return (mistake_sim_corruptors.MistakeSimCorruptionV2, None, None)
    # Mistake-sim V1: optional sub-variant (mask/uniform) H-matches the four
    # substitution kernels (dims 0-3); insertion/deletion rates are unaffected.
    if corruption_label.startswith("MistakeSimCorruptionV1"):
        sub = (corruption_label[len("MistakeSimCorruptionV1_"):]
               if corruption_label.startswith("MistakeSimCorruptionV1_") else None)
        return (mistake_sim_corruptors.MistakeSimCorruptionV1, None, sub)
    return None


# Map the augmentation-tag characters (train.py's _augment_tag) to the
# augment_batch kwargs they toggle.
_AUG_TAG_CHARS = {'p': 'pitch_shift', 'v': 'velocity_shift', 't': 'time_dilation'}


def _detect_augment(checkpoint_name: str):
    """Parse the `augs=...` tag train.py appends to checkpoint filenames into an
    augment_batch toggle dict, so eval can re-apply the SAME training-time data
    augmentation (per-sequence pitch/velocity/time transforms). Running the eval
    through the same augmentation makes its distribution -- and especially the
    confusion matrices -- span the full usable note range the model was trained
    on, rather than only the narrower range that literally occurs in the raw test
    set (e.g. transposition fills in pitches the un-augmented set never visits).

    'augs=pvt' -> all three on; 'augs=pv' -> pitch+velocity; 'augs=none' -> all
    off. The per-augmentation RANGES are not encoded in the tag (training uses
    augment_batch's defaults), so eval uses those same defaults. Returns
    (augment_on: bool, augment_opts: dict), or None if the filename carries no
    augs tag (the caller then leaves augmentation off)."""
    m = re.search(r'augs=([a-z]+)', checkpoint_name)
    if m is None:
        return None
    tag  = m.group(1)
    opts = {kw: False for kw in _AUG_TAG_CHARS.values()}
    if tag != 'none':
        for ch in tag:
            if ch in _AUG_TAG_CHARS:
                opts[_AUG_TAG_CHARS[ch]] = True
    return (any(opts.values()), opts)


# ---------------------------------------------------------------------------
# Semantic value helpers
# ---------------------------------------------------------------------------

_time_bins_cache: dict = {}

def _time_bins(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _time_bins_cache:
        _time_bins_cache[key] = torch.tensor(
            tokenizer.TIME_BINS, dtype=torch.float32, device=device
        )
    return _time_bins_cache[key]


def ids_to_values(ids: torch.Tensor, categories: torch.Tensor) -> torch.Tensor:
    """Convert token IDs to continuous semantic values.

    pitch / velocity  →  raw integer value (0-127)
    duration / time_shift  →  seconds from TIME_BINS
    PAD / MASK  →  0.0  (callers should mask these positions out)

    ids:        LongTensor  [B, S]
    categories: LongTensor  [B, S]  (0=PAD, 1=pitch, 2=vel, 3=dur, 4=ts)
    returns:    FloatTensor [B, S]
    """
    tb = _time_bins(ids.device)
    values = torch.zeros(ids.shape, dtype=torch.float32, device=ids.device)

    p  = categories == 1
    v  = categories == 2
    d  = categories == 3
    ts = categories == 4

    if p.any():
        values[p]  = (ids[p]  - tokenizer.PITCH_IDS_START      - 1).float()
    if v.any():
        values[v]  = (ids[v]  - tokenizer.VELOCITY_IDS_START   - 1).float()
    if d.any():
        dur_bin    = (ids[d]  - tokenizer.DURATION_IDS_START   - 1).clamp(0, len(tokenizer.TIME_BINS) - 1)
        values[d]  = tb[dur_bin]
    if ts.any():
        ts_bin     = (ids[ts] - tokenizer.TIME_SHIFT_IDS_START - 1).clamp(0, len(tokenizer.TIME_BINS) - 1)
        values[ts] = tb[ts_bin]

    return values


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

# human-readable names and units for each attribute category id
_ATTR = {
    1: ('pitch',      'semitones'),
    2: ('velocity',   'vel units'),
    3: ('duration',   'seconds'),
    4: ('time_shift', 'seconds'),
}

_T_EDGES = [0.0, 0.25, 0.50, 0.75, 1.01]  # corruption-level bin edges

# Size (number of discrete values) and first valid token ID for each attribute.
# Used to convert token IDs → 0-based offsets for confusion matrix indexing.
_CAT_SIZES  = {1: 128, 2: 128, 3: len(tokenizer.TIME_BINS), 4: len(tokenizer.TIME_BINS)}
_CAT_STARTS = {
    1: tokenizer.PITCH_IDS_START      + 1,
    2: tokenizer.VELOCITY_IDS_START   + 1,
    3: tokenizer.DURATION_IDS_START   + 1,
    4: tokenizer.TIME_SHIFT_IDS_START + 1,
}

# <NUL> mistake marker (insertion targets / deletion inputs; see the mistake
# corruptor). It carries the pitch category, so the PITCH confusion matrix gets
# one extra LEADING row/col for it: index 0 = NUL, real pitch p at index 1 + p.
# Keeping the NUL row/col first (and visually separated when rendered) makes
# insertion/deletion errors readable at a glance, distinct from substitutions.
_NUL_ID = tokenizer.MISTAKE_ID
_CONF_SIZES = {cat_id: _CAT_SIZES[cat_id] + (1 if cat_id == 1 else 0)
               for cat_id in _ATTR}


def _conf_offsets(ids: torch.Tensor, cat_id: int) -> torch.Tensor:
    """Token ids → 0-based confusion-matrix indices for `cat_id`.

    Pitch (cat 1): index 0 is reserved for <NUL>; real pitches map to
    1 + (id - first_pitch_id). Other categories map to (id - first_id).
    Out-of-range ids clamp into the real-token band (only occurs for
    malformed predictions, e.g. a MASK token)."""
    start, sz = _CAT_STARTS[cat_id], _CAT_SIZES[cat_id]
    off = (ids - start).clamp(0, sz - 1)
    if cat_id == 1:
        off = torch.where(ids == _NUL_ID, ids.new_tensor(-1), off) + 1
    return off


@torch.no_grad()
def evaluate(
    model:       model_lib.DIT,
    test_dir:    str,
    device:      torch.device,
    batch_size:  int = 32,
    num_workers: int = 2,
    corruptor       = gc.D3PMGaussianCorruption,
    corruptor_variant     = None,
    corruptor_sub_variant = None,
    augment         = False,
    augment_opts    = None,
) -> dict:
    """Run the model on the test set; return (results, conf_matrices).

    For each attribute the returned dict contains:
        mean_dist  -  mean semantic distance over evaluated tokens. Positions
                      whose PREDICTION is <NUL> are excluded from the distance
                      average (no value distance is defined against NUL) but
                      still count as wrong in `accuracy`.
        accuracy   -  fraction of tokens predicted exactly right
        n_tokens   -  total tokens evaluated
        by_t       -  list of dicts (one per t-bin) with mean_dist and n

    Metrics are computed separately for:
        'all'        -  every real (non-PAD) token
        'changed'    -  only positions the corruptor actually modified
        'unchanged'  -  only positions the corruptor left ALREADY CORRECT
                        (corrupted input == target). Here 1 - accuracy is the
                        FALSE-POSITIVE CHANGE RATE: the fraction of correct
                        tokens the model rewrote anyway (over-correction /
                        collateral damage), stored as 'fp_rate' at every level
                        (headline, by_t and the V2 prob×std grid). mean_dist on
                        this subset is the magnitude of that damage (0 at every
                        token left untouched). This is the substitution-side
                        analogue of the insertion FP-NUL rate below.
                        CAVEAT (MaskingCorruption): every unchanged position is
                        an unmasked, architecturally forced copy, so its
                        fp_rate is 0 by construction and carries no signal.

    Note on masking corruption: the batch's prediction_mask is forwarded to the
    model, so unmasked positions are copied through (matching both training and
    the ancestral sampler). Their accuracy is therefore 100% by construction,
    and 'all' = mask_rate * changed_acc + (1 - mask_rate) * 1.0 -- the
    'changed' subset is the informative one for masking.

    Mistake-sim specifics:
      * Positions involved in insertions/deletions are EXCLUDED from the
        per-attribute substitution metrics (they get their own metrics under
        results['ins_del']): the pitch slot of a deleted note (input <NUL>)
        and ALL four slots of an inserted note (pitch target is <NUL>; vel/dur
        are loss-abstained forced copies; the shift slot's 0-sec target is
        scored by the timing metrics instead).
      * The 'all' subset additionally drops prediction_mask == 0 positions:
        for this corruptor the mask marks ABSTENTION (no ground truth exists
        at inserted vel/dur), and the forced copies there would otherwise
        count as oracle freebies (see the CAVEAT comment below). For
        MaskingCorruption, prediction_mask == 0 marks genuinely-visible
        tokens, so there the forced copies stay in 'all'.
      * results['ins_del'] holds:
          insertion: n_inserted, accuracy = P(pred <NUL> | target <NUL>),
                     by_t binned on the insertion-rate t (dim 4)
          deletion:  n_deleted, accuracy (exact target restored -- for an
                     inserted-then-deleted note, an intentional corruptor
                     feature, the target itself is <NUL>), mean_dist
                     (semitones, over non-NUL predictions), wrongly_nul_rate
                     (model wrongly confirms the deletion), by_t binned on
                     the deletion-rate t (dim 5)
          timing:    phantom time = predicted shift seconds on inserted notes
                     the model failed to flag (time wrongly KEPT); lost time =
                     target shift seconds on real notes the model wrongly
                     flagged <NUL> (time wrongly REMOVED, deleted-slot
                     confirmations included); and the per-sequence net
                     (phantom - lost; positive = output runs long).

    Confusion matrices: conf_matrices[subset][cat_id] counts (true, pred)
    pairs; the pitch matrix is [1 + 128]² with the leading row/col = <NUL>
    (see _conf_offsets). Alongside 'all'/'changed' there are matching
    'all_corrupted'/'changed_corrupted' matrices counting (true, CORRUPTED
    INPUT) pairs over the SAME positions -- the "before" picture of the
    corruption itself, directly comparable with the model's "after" matrix.
    (Caveat: for MaskingCorruption the corrupted input is a MASK token at
    every changed position, and MASK ids clamp into the first content column,
    so the before-matrices are only informative for the substitution kernels
    and mistake-sim, where corrupted inputs are real tokens or <NUL>.)
    """
    model.eval()
    # Mistake-sim covers BOTH V1 and V2: they share the insert/delete/substitute
    # forward process and the note-aligned (4-slot) layout, so the ins/del metrics
    # and the abstention/exclusion handling below apply to each. They differ only
    # in the t_val layout -- V1 packs [4 sub levels, insert, delete] (insert/delete
    # at dims 4/5), V2 packs [4 probs, 4 stds, insert, delete] (insert/delete at
    # dims 8/9) -- so the insertion/deletion rate columns are picked per version.
    is_mistake_sim_v1 = corruptor is mistake_sim_corruptors.MistakeSimCorruptionV1
    is_mistake_sim_v2 = corruptor is mistake_sim_corruptors.MistakeSimCorruptionV2
    is_mistake_sim    = is_mistake_sim_v1 or is_mistake_sim_v2
    ins_col, del_col  = (8, 9) if is_mistake_sim_v2 else (4, 5)

    dataset = dataloader.SymbolicMusicDataset(test_dir)
    loader  = dataloader.SymbolicMusicDataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=(device.type == 'cuda'),
        corruptor=corruptor,
        corruptor_variant=corruptor_variant,
        corruptor_sub_variant=corruptor_sub_variant,
        augment=augment,             # by default re-apply the SAME augmentation as
        augment_opts=augment_opts,   # training (see _detect_augment) -- applied to
                                     # the clean batch BEFORE corruption, so metrics
                                     # + confusion matrices span the trained range
        device=device,   # augment + corrupt on the GPU, not CPU
    )

    # category table – maps vocab id → category id
    id_categories = model_lib.build_category_table(tokenizer.VOCAB_SIZE).to(device)

    n_files = len(dataset)
    n_tbins = len(_T_EDGES) - 1
    print(f">> Dataset: {n_files} sequences  |  batch_size={batch_size}  |  batches={-(-n_files // batch_size)}")

    def _empty_acc():
        return {
            'sum_dist':  [0.0] * n_tbins,
            'n_dist':    [0]   * n_tbins,  # distance denominator (excludes NUL predictions)
            'sum_exact': [0]   * n_tbins,
            'n':         [0]   * n_tbins,  # accuracy denominator
        }

    def _empty_cell():
        # scalar accumulator for one (prob-bin, std-bin) cell of the V2 grid
        return {'sum_dist': 0.0, 'n_dist': 0, 'sum_exact': 0, 'n': 0}

    # accumulators keyed by (subset, cat_id)
    # subset ∈ {'all', 'changed', 'unchanged'}
    acc = {
        subset: {cat_id: _empty_acc() for cat_id in _ATTR}
        for subset in ('all', 'changed', 'unchanged')
    }
    # Parallel accumulator scoring the CORRUPTED INPUT against the truth over
    # the identical positions -- the "before" baseline the model improves on.
    # Only the 'all' subset is tracked: on 'changed' the corrupted token never
    # equals the truth (accuracy is 0 by construction), so it carries no signal.
    # Same NUL handling as the model's metrics: a corrupted <NUL> (deleted note)
    # has no defined value distance, so it is excluded from the distance
    # denominator but counts as wrong in accuracy.
    acc_corr = {'all': {cat_id: _empty_acc() for cat_id in _ATTR}}

    # confusion matrices: for each (subset, cat_id), a 2D array where
    # conf[true_offset, pred_offset] counts how many times that pair occurred.
    # Pitch is [1 + 128]² -- its leading row/col is the <NUL> marker.
    # The '<subset>_corrupted' twins hold (true_offset, corrupted_input_offset)
    # pairs over the same positions: the "before restoration" picture.
    conf_matrices = {
        subset: {
            cat_id: np.zeros((_CONF_SIZES[cat_id], _CONF_SIZES[cat_id]), dtype=np.int64)
            for cat_id in _ATTR
        }
        for subset in ('all', 'changed', 'all_corrupted', 'changed_corrupted')
    }

    # mistake-sim insertion/deletion accumulators (unused for other corruptors)
    md = {
        'ins_n': [0] * n_tbins, 'ins_correct': [0] * n_tbins,
        # false-positive NUL: real, NON-deleted notes (target real, input real --
        # notes the model was shown as genuine) that it nonetheless predicted
        # <NUL>. fp_n is the denominator (all such real kept notes), fp_nul the
        # numerator. Binned by INSERTION rate (same axis as the insertion recall
        # above), to see whether a high insertion load makes the model over-NUL
        # real notes. Deletion slots (input <NUL>) are excluded -- a NUL there is
        # the deletion-restoration miss, tracked under DELETIONS, not a false alarm.
        'fp_n': [0] * n_tbins, 'fp_nul': [0] * n_tbins,
        'del_n': [0] * n_tbins, 'del_exact': [0] * n_tbins, 'del_nul': [0] * n_tbins,
        'del_real_n': [0] * n_tbins,   # count of REAL deletions (target is a real pitch)
        'del_dist_sum': [0.0] * n_tbins, 'del_dist_n': [0] * n_tbins,
        'phantom_sec': 0.0, 'phantom_n': 0,   # predicted shift secs on KEPT inserted notes
        'lost_sec': 0.0, 'lost_n': 0,         # target shift secs on false-NUL real notes
        'n_seqs': 0,
        # Per-sequence timing binned for the TIMING breakdown tables. Each bin
        # holds summed phantom/lost seconds + a sequence count (net = phantom -
        # lost). The 1D insertion/deletion-rate breakdowns exist for V1 and V2;
        # the prob×std grids over the TIME-SHIFT and DURATION corruption knobs are
        # V2-only (V1 has no separate std dimension).
        'timing_ins': [{'phantom': 0.0, 'lost': 0.0, 'n': 0} for _ in range(n_tbins)],
        'timing_del': [{'phantom': 0.0, 'lost': 0.0, 'n': 0} for _ in range(n_tbins)],
        'timing_shift_grid': ([[{'phantom': 0.0, 'lost': 0.0, 'n': 0}
                                for _ in range(n_tbins)] for _ in range(n_tbins)]
                              if is_mistake_sim_v2 else None),
        'timing_dur_grid':   ([[{'phantom': 0.0, 'lost': 0.0, 'n': 0}
                                for _ in range(n_tbins)] for _ in range(n_tbins)]
                              if is_mistake_sim_v2 else None),
        # PITCH and VELOCITY prob×std grids are a SANITY CHECK: pitch/velocity
        # corruption changes note *identities*, not any note's duration or
        # time-shift, so it cannot move insertion/deletion timing -- these grids
        # should read ~flat (all cells ≈ the global net). A gradient here would
        # flag a leak in the binning or the timing accounting.
        'timing_pitch_grid': ([[{'phantom': 0.0, 'lost': 0.0, 'n': 0}
                                for _ in range(n_tbins)] for _ in range(n_tbins)]
                              if is_mistake_sim_v2 else None),
        'timing_vel_grid':   ([[{'phantom': 0.0, 'lost': 0.0, 'n': 0}
                                for _ in range(n_tbins)] for _ in range(n_tbins)]
                              if is_mistake_sim_v2 else None),
    }

    # V2 only: 2D (transition-prob x jump-std) accumulator per (subset, cat_id).
    # For each category the prob bin comes from the substitution probability
    # (t_val dim cat-1) and the std bin from the jump width (t_val dim 4+(cat-1)),
    # both cut on the same _T_EDGES as the 1D by-t breakdown -- so the report can
    # show reconstruction quality as a function of BOTH decoupled V2 knobs at once.
    acc_ps = ({subset: {cat_id: [[_empty_cell() for _ in range(n_tbins)]
                                 for _ in range(n_tbins)]
                        for cat_id in _ATTR}
               for subset in ('all', 'changed', 'unchanged')}
              if is_mistake_sim_v2 else None)
    # Corrupted-input twin of the grid ('all' positions only, same as acc_corr):
    # lets the CORRUPTED and CHANGE (model - corrupted) sections render the same
    # prob x std grid instead of the std-collapsing 1D by-t list.
    acc_ps_corr = ({cat_id: [[_empty_cell() for _ in range(n_tbins)]
                             for _ in range(n_tbins)]
                    for cat_id in _ATTR}
                   if is_mistake_sim_v2 else None)

    n_seqs_seen = 0
    for batch in loader:
        x0          = batch['original_ids'].to(device) # [B, S] ground truth = corruptor-defined target
        corrupt_ids = batch['corrupt_ids'].to(device)  # [B, S]
        attn_mask   = batch['attention_mask'].to(device).bool()  # [B, S]
        t_vals      = batch['t_vals'].to(device)       # [B, 4]

        # prediction_mask: the corruptor's third return, forwarded by the
        # dataloader (MaskingCorruption's corruption mask; None for the
        # substitution corruptors). Passing it through makes the model copy
        # visible tokens at unmasked positions (exactly what the ancestral
        # sampler does at inference -- unmasked tokens are carried over, never
        # re-predicted). Without it, the 'all' subset would score the model's
        # raw logits at positions it was never trained to predict (training has
        # zero loss/gradient there thanks to the same copy-through), which
        # badly understates all-token accuracy.
        #
        # CAVEAT (mistake corruptor / abstention masks): any position with
        # prediction_mask == 0 is architecturally forced to copy its input, so
        # it scores as automatically "correct" in the 'all' subset. For
        # MaskingCorruption those positions are genuinely uncorrupted, so this
        # is the intended behavior. But for corruptors that use the mask to
        # ABSTAIN at positions with no ground truth (the mistake corruptor
        # zeroes the velocity/duration slots of inserted notes), these forced
        # copies are oracle-assisted freebies: they inflate 'all'-subset
        # accuracy and shrink its mean distance. For honest reporting, exclude
        # prediction_mask == 0 positions from the reported metrics whenever the
        # mask marks abstention rather than "visibly uncorrupted" (the
        # 'changed' subset is immune: forced copies have input == target and
        # never enter it).
        pred_mask = batch['prediction_mask']
        if pred_mask is not None:
            pred_mask = pred_mask.to(device)

        logits = model(
            indices=corrupt_ids,
            sigma=t_vals,
            attention_mask=batch['attention_mask'].to(device),
            prediction_mask=pred_mask,
        )
        preds = logits.argmax(dim=-1)  # [B, S]

        categories = id_categories[x0]              # [B, S]
        pred_vals  = ids_to_values(preds, categories)
        true_vals  = ids_to_values(x0,   categories)
        dist       = (pred_vals - true_vals).abs()  # [B, S]
        exact      = (preds == x0)                  # [B, S]
        # same, for the corrupted INPUT (the pre-restoration baseline)
        corr_vals  = ids_to_values(corrupt_ids, categories)
        corr_dist  = (corr_vals - true_vals).abs()  # [B, S]
        corr_exact = (corrupt_ids == x0)            # [B, S]

        n_seqs_seen += x0.shape[0]
        print(f"\r>> Progress: {n_seqs_seen}/{n_files} sequences", end="", flush=True)

        # masks for the two evaluation subsets. For mistake-sim, drop the
        # abstention positions (prediction_mask == 0: inserted vel/dur) from
        # 'all' -- they are forced copies with no ground truth (see CAVEAT
        # above). MaskingCorruption keeps them: there they are genuinely
        # visible tokens.
        changed = (corrupt_ids != x0) & attn_mask
        if is_mistake_sim and pred_mask is not None:
            all_mask = attn_mask & pred_mask.bool()
        else:
            all_mask = attn_mask
        # 'unchanged' = the complement of 'changed' inside 'all': positions the
        # corruptor left ALREADY CORRECT. The model should copy these through,
        # so 1 - accuracy here is the false-positive change rate. It is carved
        # out of all_mask (not attn_mask) so the abstention positions dropped
        # from 'all' stay dropped -- those are forced copies with no ground
        # truth and would otherwise dilute the rate with guaranteed non-changes.
        unchanged = all_mask & (corrupt_ids == x0)
        subsets = {'all': all_mask, 'changed': changed, 'unchanged': unchanged}

        # positions excluded from the per-attribute substitution metrics
        # (scored by the ins/del metrics instead): every slot of an inserted
        # note (pitch target <NUL>) plus deleted pitch slots (input <NUL>).
        # The mistake corruptor's rows are note-aligned, so slot k's pitch is
        # position 4k.
        if is_mistake_sim:
            ins_note = (x0[:, 0::4] == _NUL_ID).repeat_interleave(4, dim=1)
            excl = ins_note | (corrupt_ids == _NUL_ID)
        else:
            excl = torch.zeros_like(attn_mask)
        pred_not_nul = preds != _NUL_ID
        corr_not_nul = corrupt_ids != _NUL_ID

        for subset, base_mask in subsets.items():
            for cat_id in _ATTR:
                # per-attribute corruption level (0-indexed: cat 1→col 0, etc.)
                cat_t = t_vals[:, cat_id - 1]  # [B]

                # confusion matrix: accumulate (true_offset, pred_offset) pairs
                # across all t-bins for this subset+attribute. NUL-involved
                # positions stay IN the matrix (its NUL row/col is the point);
                # only the scalar metrics below exclude them.
                pos_cat = base_mask & (categories == cat_id)
                # ('unchanged' has no confusion matrix: its corrupted twin is
                # the diagonal by definition, and its model matrix is the 'all'
                # matrix minus 'changed'.)
                if pos_cat.any() and subset in conf_matrices:
                    true_off = _conf_offsets(x0[pos_cat],    cat_id).cpu().numpy()
                    pred_off = _conf_offsets(preds[pos_cat], cat_id).cpu().numpy()
                    np.add.at(conf_matrices[subset][cat_id], (true_off, pred_off), 1)
                    # "before" twin: the corrupted input against the same truth,
                    # over the same positions (compare to see what the model fixed)
                    corr_off = _conf_offsets(corrupt_ids[pos_cat], cat_id).cpu().numpy()
                    np.add.at(conf_matrices[f'{subset}_corrupted'][cat_id],
                              (true_off, corr_off), 1)

                pos_metric = pos_cat & ~excl
                for bi in range(n_tbins):
                    lo, hi   = _T_EDGES[bi], _T_EDGES[bi + 1]
                    in_t_bin = (cat_t >= lo) & (cat_t < hi)              # [B]
                    pos      = pos_metric & in_t_bin.unsqueeze(1)

                    if not pos.any():
                        continue

                    # NUL predictions count as wrong in accuracy but carry no
                    # defined value distance, so the distance sum/denominator
                    # exclude them.
                    pos_d = pos & pred_not_nul
                    a = acc[subset][cat_id]
                    a['sum_dist'][bi]  += dist[pos_d].sum().item()
                    a['n_dist'][bi]    += pos_d.sum().item()
                    a['sum_exact'][bi] += exact[pos].sum().item()
                    a['n'][bi]         += pos.sum().item()

                    # corrupted-input baseline over the SAME positions ('all' only)
                    if subset == 'all':
                        pos_cd = pos & corr_not_nul
                        ac = acc_corr['all'][cat_id]
                        ac['sum_dist'][bi]  += corr_dist[pos_cd].sum().item()
                        ac['n_dist'][bi]    += pos_cd.sum().item()
                        ac['sum_exact'][bi] += corr_exact[pos].sum().item()
                        ac['n'][bi]         += pos.sum().item()

                # V2 grid: bin this attribute's tokens jointly by (prob, std). The
                # prob axis reuses cat_t (dim cat-1); the std axis reads dim
                # 4+(cat-1). Same NUL handling as the 1D metrics: NUL predictions
                # count as wrong (accuracy) but are excluded from the distance sum.
                if acc_ps is not None:
                    std_t = t_vals[:, 4 + (cat_id - 1)]                       # [B]
                    for pi in range(n_tbins):
                        in_p = (cat_t >= _T_EDGES[pi]) & (cat_t < _T_EDGES[pi + 1])
                        if not in_p.any():
                            continue
                        for si in range(n_tbins):
                            in_s = (std_t >= _T_EDGES[si]) & (std_t < _T_EDGES[si + 1])
                            pos  = pos_metric & (in_p & in_s).unsqueeze(1)
                            if not pos.any():
                                continue
                            pos_d = pos & pred_not_nul
                            cell  = acc_ps[subset][cat_id][pi][si]
                            cell['sum_dist']  += dist[pos_d].sum().item()
                            cell['n_dist']    += pos_d.sum().item()
                            cell['sum_exact'] += exact[pos].sum().item()
                            cell['n']         += pos.sum().item()

                            # corrupted-input twin over the SAME cell ('all' only)
                            if subset == 'all':
                                pos_cd = pos & corr_not_nul
                                cc = acc_ps_corr[cat_id][pi][si]
                                cc['sum_dist']  += corr_dist[pos_cd].sum().item()
                                cc['n_dist']    += pos_cd.sum().item()
                                cc['sum_exact'] += corr_exact[pos].sum().item()
                                cc['n']         += pos.sum().item()

        # ---- mistake-sim insertion/deletion metrics --------------------------
        if is_mistake_sim:
            S = x0.shape[1]
            pitch_slot = ((torch.arange(S, device=device) % 4) == 0).unsqueeze(0) & attn_mask
            # NOTE: an inserted note can itself be deleted by the corruptor
            # (inserted pitches stay valid deletion targets) -- that is
            # intentional. Such positions have input == target == <NUL> and are
            # counted in BOTH metrics: in `inserted` (target is NUL) and in
            # `deleted` (input is NUL), where a NUL prediction scores as exact.
            inserted  = pitch_slot & (x0 == _NUL_ID)           # target: remove this note
            deleted   = pitch_slot & (corrupt_ids == _NUL_ID)  # input: restore this note
            # A deleted slot whose TARGET is also NUL is an inserted-then-deleted
            # note (an intentional overlap): the note should genuinely not exist,
            # so predicting NUL there is CORRECT, not a wrongful deletion. The
            # "wrongly confirms deletion" (del_nul) and restoration-distance
            # (del_dist) accounting must therefore look only at REAL deletions
            # (target is a real pitch); a correct NUL on an inserted-then-deleted
            # note counts as restored, not nulled. n_deleted and exact accuracy
            # still span all deletions (a correct NUL scores as exact there).
            del_real  = deleted & (x0 != _NUL_ID)              # real note to bring back
            kept_ins  = inserted & (preds != _NUL_ID)          # insertion the model failed to flag
            false_nul = pitch_slot & (x0 != _NUL_ID) & (preds == _NUL_ID)  # real note wrongly flagged
            # false-positive NUL population: real notes presented AS real (target
            # real AND input real -- not inserted, not deleted). These are the
            # notes the model should always keep; NUL'ing one is a pure false
            # alarm (a hallucinated deletion), distinct from failing to restore a
            # genuinely deleted note. real_kept is the denominator, fp_nul_mask
            # the notes it got wrong.
            real_kept    = pitch_slot & (x0 != _NUL_ID) & (corrupt_ids != _NUL_ID)
            fp_nul_mask  = real_kept & (preds == _NUL_ID)

            t_ins, t_del = t_vals[:, ins_col], t_vals[:, del_col]
            for bi in range(n_tbins):
                lo, hi = _T_EDGES[bi], _T_EDGES[bi + 1]
                in_ins_bin = ((t_ins >= lo) & (t_ins < hi)).unsqueeze(1)
                ins_b = inserted & in_ins_bin
                md['ins_n'][bi]       += ins_b.sum().item()
                md['ins_correct'][bi] += (ins_b & ~pred_not_nul).sum().item()
                # false-positive NUL over real kept notes, same insertion-rate bin
                md['fp_n'][bi]   += (real_kept   & in_ins_bin).sum().item()
                md['fp_nul'][bi] += (fp_nul_mask & in_ins_bin).sum().item()

                in_del_bin = ((t_del >= lo) & (t_del < hi)).unsqueeze(1)
                del_b  = deleted  & in_del_bin
                del_rb = del_real & in_del_bin
                md['del_n'][bi]     += del_b.sum().item()
                md['del_exact'][bi] += (del_b & exact).sum().item()
                # wrongly-nulled and restoration-distance: REAL deletions only
                md['del_real_n'][bi] += del_rb.sum().item()
                md['del_nul'][bi]   += (del_rb & ~pred_not_nul).sum().item()
                del_d = del_rb & pred_not_nul
                md['del_dist_sum'][bi] += dist[del_d].sum().item()
                md['del_dist_n'][bi]   += del_d.sum().item()

            # timing: each note's shift slot sits 3 after its pitch slot.
            # phantom = predicted shift secs on kept insertions (time wrongly
            # kept); lost = TARGET shift secs on false-NUL notes (time that
            # cleaning the flagged note would wrongly remove). Non-shift
            # tokens (e.g. a MASK prediction) contribute 0 seconds.
            def _shift_secs_vec(tok):
                # per-position seconds (0 at non-time-shift tokens), same shape as tok
                secs = torch.zeros(tok.shape, dtype=torch.float32, device=device)
                ok = (tok > tokenizer.TIME_SHIFT_IDS_START) & (tok < tokenizer.VOCAB_SIZE)
                if ok.any():
                    secs[ok] = mistake_sim_corruptors.timeshift_token_to_sec(tok[ok])
                return secs

            # Per-SEQUENCE phantom / lost seconds: scatter each offending note's
            # seconds back to its row, so the totals can be binned by that
            # sequence's own corruption levels below (the global sums are just the
            # row totals summed, identical to before).
            B_ = x0.shape[0]
            phantom_ps = torch.zeros(B_, device=device)
            lost_ps    = torch.zeros(B_, device=device)
            b_k, s_k = kept_ins.nonzero(as_tuple=True)
            if b_k.numel():
                phantom_ps.scatter_add_(0, b_k, _shift_secs_vec(preds[b_k, s_k + 3]))
            b_f, s_f = false_nul.nonzero(as_tuple=True)
            if b_f.numel():
                lost_ps.scatter_add_(0, b_f, _shift_secs_vec(x0[b_f, s_f + 3]))
            md['phantom_sec'] += phantom_ps.sum().item()
            md['phantom_n']   += b_k.numel()
            md['lost_sec']    += lost_ps.sum().item()
            md['lost_n']      += b_f.numel()
            md['n_seqs']      += B_

            # Bin each sequence's phantom/lost by its own corruption knobs. Same
            # t-bin edges as the rest of the report; bucketize with right=True so a
            # value on an edge lands in the higher bin (matching the >= lo & < hi
            # convention used elsewhere). t_ins / t_del were sliced above.
            inner = torch.tensor(_T_EDGES[1:-1], device=device)
            def _tbin(v):
                return torch.bucketize(v, inner, right=True)
            ph_l, lo_l = phantom_ps.tolist(), lost_ps.tolist()
            ins_b, del_b = _tbin(t_ins).tolist(), _tbin(t_del).tolist()
            if is_mistake_sim_v2:
                psh_b, ssh_b = _tbin(t_vals[:, 3]).tolist(), _tbin(t_vals[:, 7]).tolist()  # time-shift prob, std
                pdu_b, sdu_b = _tbin(t_vals[:, 2]).tolist(), _tbin(t_vals[:, 6]).tolist()  # duration   prob, std
                ppi_b, spi_b = _tbin(t_vals[:, 0]).tolist(), _tbin(t_vals[:, 4]).tolist()  # pitch      prob, std
                pve_b, sve_b = _tbin(t_vals[:, 1]).tolist(), _tbin(t_vals[:, 5]).tolist()  # velocity   prob, std
            for bi in range(B_):
                for cell in (md['timing_ins'][ins_b[bi]], md['timing_del'][del_b[bi]]):
                    cell['phantom'] += ph_l[bi]; cell['lost'] += lo_l[bi]; cell['n'] += 1
                if is_mistake_sim_v2:
                    cs = md['timing_shift_grid'][psh_b[bi]][ssh_b[bi]]
                    cs['phantom'] += ph_l[bi]; cs['lost'] += lo_l[bi]; cs['n'] += 1
                    cd = md['timing_dur_grid'][pdu_b[bi]][sdu_b[bi]]
                    cd['phantom'] += ph_l[bi]; cd['lost'] += lo_l[bi]; cd['n'] += 1
                    cp = md['timing_pitch_grid'][ppi_b[bi]][spi_b[bi]]
                    cp['phantom'] += ph_l[bi]; cp['lost'] += lo_l[bi]; cp['n'] += 1
                    cv = md['timing_vel_grid'][pve_b[bi]][sve_b[bi]]
                    cv['phantom'] += ph_l[bi]; cv['lost'] += lo_l[bi]; cv['n'] += 1

    print(f"\r>> Done. Evaluated {n_seqs_seen}/{n_files} sequences.          ")

    # Aggregate accumulators into clean result dicts
    def _aggregate(acc_src):
        """Turn a {subset: {cat_id: accumulator}} into a {subset: {attr: metrics}}
        result dict (the same shape used for the model's predictions). Iterates
        whatever subsets the accumulator holds (predicted has all/changed; the
        corrupted-input accumulator holds 'all' only)."""
        out = {}
        for subset in acc_src:
            out[subset] = {}
            for cat_id, (attr_name, _) in _ATTR.items():
                a        = acc_src[subset][cat_id]
                n_total  = sum(a['n'])
                nd_total = sum(a['n_dist'])
                by_t = []
                for bi in range(n_tbins):
                    n, nd = a['n'][bi], a['n_dist'][bi]
                    by_t.append({
                        't_range':  (_T_EDGES[bi], _T_EDGES[bi + 1]),
                        'mean_dist': a['sum_dist'][bi] / nd if nd > 0 else float('nan'),
                        'accuracy':  a['sum_exact'][bi] / n if n > 0 else float('nan'),
                        'n':         n,
                    })
                out[subset][attr_name] = {
                    'mean_dist': sum(a['sum_dist']) / nd_total if nd_total > 0 else float('nan'),
                    'accuracy':  sum(a['sum_exact']) / n_total if n_total > 0 else float('nan'),
                    'n_tokens':  n_total,
                    'by_t':      by_t,
                }
        return out

    results = _aggregate(acc)
    # corrupted-input baseline ('all' only), stored under 'all_corrupted' (same
    # shape); the aggregate reporting diffs it against the predicted 'all'.
    results['all_corrupted'] = _aggregate(acc_corr)['all']

    # V2: attach the 2D (prob x std) grid, row-major [prob_bin][std_bin]. The
    # predicted 'all'/'changed' subsets AND the corrupted-input 'all_corrupted'
    # baseline all get one, so the reconstruction, corrupted and change sections
    # each render a grid (the change section diffs the predicted vs corrupted
    # grids per cell). The presence of the 'by_prob_std' key is what makes the
    # report render a grid for that attr instead of the std-collapsing 1D list.
    if is_mistake_sim_v2:
        def _grid_from(cells):
            grid = []
            for pi in range(n_tbins):
                row = []
                for si in range(n_tbins):
                    cell  = cells[pi][si]
                    n, nd = cell['n'], cell['n_dist']
                    row.append({
                        'p_range':   (_T_EDGES[pi], _T_EDGES[pi + 1]),
                        's_range':   (_T_EDGES[si], _T_EDGES[si + 1]),
                        'mean_dist': cell['sum_dist']  / nd if nd > 0 else float('nan'),
                        'accuracy':  cell['sum_exact'] / n  if n  > 0 else float('nan'),
                        'n':         n,
                    })
                grid.append(row)
            return grid
        for cat_id, (attr_name, _) in _ATTR.items():
            for subset in ('all', 'changed', 'unchanged'):
                results[subset][attr_name]['by_prob_std'] = _grid_from(acc_ps[subset][cat_id])
            results['all_corrupted'][attr_name]['by_prob_std'] = _grid_from(acc_ps_corr[cat_id])

    # False-positive change rate. On the 'unchanged' subset the corrupted input
    # already equals the target, so exact accuracy is the "left it alone" rate
    # and 1 - accuracy is the fraction of already-correct tokens the model
    # rewrote. Materialize it as its own field at every level (headline, by_t,
    # and -- for V2 -- each prob×std cell) so the report, the CSVs and wandb all
    # read the same number instead of each re-deriving it. n == 0 keeps NaN.
    for _, (attr_name, _) in _ATTR.items():
        u = results['unchanged'][attr_name]
        u['fp_rate'] = 1.0 - u['accuracy']
        for bt in u['by_t']:
            bt['fp_rate'] = 1.0 - bt['accuracy']
        for row in u.get('by_prob_std', []):
            for cell in row:
                cell['fp_rate'] = 1.0 - cell['accuracy']

    if is_mistake_sim:
        n_ins, n_del = sum(md['ins_n']), sum(md['del_n'])
        n_del_dist   = sum(md['del_dist_n'])
        n_del_real   = sum(md['del_real_n'])
        n_fp         = sum(md['fp_n'])

        ins_by_t, del_by_t = [], []
        for bi in range(n_tbins):
            t_range = (_T_EDGES[bi], _T_EDGES[bi + 1])
            n = md['ins_n'][bi]
            nfp = md['fp_n'][bi]
            ins_by_t.append({
                't_range':  t_range,
                'accuracy': md['ins_correct'][bi] / n if n > 0 else float('nan'),
                # false-positive NUL rate: real kept notes wrongly <NUL>'d, over
                # all real kept notes in this insertion-rate bin.
                'fp_nul_rate': md['fp_nul'][bi] / nfp if nfp > 0 else float('nan'),
                'fp_n':     nfp,
                'n':        n,
            })
            n, nd, nr = md['del_n'][bi], md['del_dist_n'][bi], md['del_real_n'][bi]
            del_by_t.append({
                't_range':       t_range,
                'accuracy':      md['del_exact'][bi] / n if n > 0 else float('nan'),
                'mean_dist':     md['del_dist_sum'][bi] / nd if nd > 0 else float('nan'),
                'wrongly_nul_rate':  md['del_nul'][bi] / n  if n  > 0 else float('nan'),
                'real_del_nul_rate': md['del_nul'][bi] / nr if nr > 0 else float('nan'),
                'n':             n,
            })

        n_seqs = md['n_seqs']
        results['ins_del'] = {
            'insertion': {
                'n_inserted': n_ins,
                'accuracy':   sum(md['ins_correct']) / n_ins if n_ins > 0 else float('nan'),
                # false-positive NUL: of all real, non-deleted notes the model was
                # shown (n_real_kept), the fraction it wrongly predicted <NUL>.
                'n_real_kept':  n_fp,
                'fp_nul_rate':  sum(md['fp_nul']) / n_fp if n_fp > 0 else float('nan'),
                'by_t':       ins_by_t,
            },
            'deletion': {
                'n_deleted':     n_del,
                'accuracy':      sum(md['del_exact']) / n_del if n_del > 0 else float('nan'),
                'mean_dist':     sum(md['del_dist_sum']) / n_del_dist if n_del_dist > 0 else float('nan'),
                # wrongly_nul_rate: fraction of ALL deletions that were REAL notes
                # the model wrongly left deleted (predicted NUL when a real pitch
                # should have been restored). Inserted-then-deleted notes (target
                # NUL) are NOT counted here -- predicting NUL for them is correct.
                'wrongly_nul_rate': sum(md['del_nul']) / n_del if n_del > 0 else float('nan'),
                # restored_rate = 1 - wrongly_nul_rate: fraction of deletions the
                # model did NOT wrongly confirm -- real notes brought back to a
                # pitch PLUS inserted-then-deleted notes correctly kept gone.
                'restored_rate': (n_del - sum(md['del_nul'])) / n_del if n_del > 0 else float('nan'),
                # real_del_nul_rate: of the REAL notes that were deleted (target
                # is a real pitch), the fraction the model left as NUL. Same
                # numerator as wrongly_nul_rate, but the denominator is only the
                # real deletions (not all deletions), so this is the "failed to
                # restore a genuinely-deleted note" rate conditioned on real
                # deletions. real_del_nul_rate >= wrongly_nul_rate always.
                'n_real_deleted':    n_del_real,
                'real_del_nul_rate': sum(md['del_nul']) / n_del_real if n_del_real > 0 else float('nan'),
                'by_t':          del_by_t,
            },
            'timing': {
                'n_kept_insertions':              md['phantom_n'],
                'phantom_sec_per_kept_insertion': md['phantom_sec'] / md['phantom_n'] if md['phantom_n'] > 0 else float('nan'),
                'n_false_nuls':                   md['lost_n'],
                'lost_sec_per_false_nul':         md['lost_sec'] / md['lost_n'] if md['lost_n'] > 0 else float('nan'),
                'phantom_sec_per_seq':            md['phantom_sec'] / n_seqs if n_seqs > 0 else float('nan'),
                'lost_sec_per_seq':               md['lost_sec'] / n_seqs if n_seqs > 0 else float('nan'),
                'net_sec_per_seq':                (md['phantom_sec'] - md['lost_sec']) / n_seqs if n_seqs > 0 else float('nan'),
            },
        }

        # TIMING breakdown tables: per-sequence net seconds (= phantom - lost)
        # binned by the corruption knobs. 1D by insertion/deletion rate always;
        # prob×std grids over the time-shift and duration knobs for V2.
        def _tim_bin(cell):
            n = cell['n']
            return {
                'net_per_seq':     (cell['phantom'] - cell['lost']) / n if n > 0 else float('nan'),
                'phantom_per_seq': cell['phantom'] / n if n > 0 else float('nan'),
                'lost_per_seq':    cell['lost'] / n if n > 0 else float('nan'),
                'n':               n,
            }
        tim = results['ins_del']['timing']
        tim['by_insert_t'] = [{'t_range': (_T_EDGES[bi], _T_EDGES[bi + 1]),
                               **_tim_bin(md['timing_ins'][bi])} for bi in range(n_tbins)]
        tim['by_delete_t'] = [{'t_range': (_T_EDGES[bi], _T_EDGES[bi + 1]),
                               **_tim_bin(md['timing_del'][bi])} for bi in range(n_tbins)]
        if is_mistake_sim_v2:
            def _tim_grid(src):
                return [[{'p_range': (_T_EDGES[pi], _T_EDGES[pi + 1]),
                          's_range': (_T_EDGES[si], _T_EDGES[si + 1]),
                          **_tim_bin(src[pi][si])}
                         for si in range(n_tbins)] for pi in range(n_tbins)]
            tim['by_shift_prob_std'] = _tim_grid(md['timing_shift_grid'])
            tim['by_dur_prob_std']   = _tim_grid(md['timing_dur_grid'])
            tim['by_pitch_prob_std'] = _tim_grid(md['timing_pitch_grid'])
            tim['by_vel_prob_std']   = _tim_grid(md['timing_vel_grid'])

    return results, conf_matrices


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

# The printing functions below take a LIST of per-run result dicts and are used
# for BOTH the per-run output (list of length 1 -> plain values) and the
# aggregate output (length N -> mean ± std). There is one master function per
# section, so a metric added here shows up in both places. _ms / _pm switch
# between "value" and "mean ± std" based on the number of runs.

def _pm(m, s, n, prec=4, plus=False):
    """Format a precomputed (mean, std) pair: 'mean' for a single run,
    'mean±std' for several (compact, no surrounding spaces -- for by-t rows).
    The caller applies any scaling (e.g. *100) to m and s first."""
    sign = '+' if plus else ''
    return f"{m:{sign}.{prec}f}" if n <= 1 else f"{m:{sign}.{prec}f}±{s:.{prec}f}"


def _ms(vals, prec=4, scale=1.0, plus=False):
    """Format per-run scalar values: 'mean' for a single run, 'mean ± std' for
    several (spaced form, for headline metrics). scale multiplies (e.g. 100 for
    percentages); plus forces a leading sign. NaN in any run propagates (matches
    the historical top-level aggregate behavior)."""
    arr = np.asarray(vals, dtype=float) * scale
    m, s = float(np.mean(arr)), float(np.std(arr))
    sign = '+' if plus else ''
    return f"{m:{sign}.{prec}f}" if arr.size <= 1 else f"{m:{sign}.{prec}f} ± {s:.{prec}f}"


def _print_prob_std_grid(all_results, subset, attr_name):
    """V2 reconstruction breakdown: a grid of mean_dist / exact-accuracy binned
    jointly by transition-prob (rows) and jump-std (columns), the two decoupled
    V2 knobs. Each cell shows the across-run MEAN -- a single-run list shows that
    run's own value, so the same call serves per-run and aggregate output, in
    keeping with the other print_* helpers. '-' marks an empty cell."""
    grids = [r[subset][attr_name]['by_prob_std'] for r in all_results]
    n_p, n_s = len(grids[0]), len(grids[0][0])
    LABEL_W, COL_W = 16, 15
    print(f"    By prob (rows) × std (cols)   cell = mean_dist / acc%")
    header = " " * LABEL_W + "".join(
        f"std[{_T_EDGES[si]:.2f},{min(_T_EDGES[si + 1], 1.0):.2f})".rjust(COL_W)
        for si in range(n_s))
    print("    " + header)
    for pi in range(n_p):
        plo, phi = _T_EDGES[pi], min(_T_EDGES[pi + 1], 1.0)
        cells = []
        for si in range(n_s):
            ntot  = sum(g[pi][si]['n'] for g in grids)
            dists = np.array([g[pi][si]['mean_dist'] for g in grids], dtype=float)
            accs  = np.array([g[pi][si]['accuracy']  for g in grids], dtype=float)
            if ntot == 0 or np.all(np.isnan(dists)):
                cells.append("-".rjust(COL_W))
            else:
                md = float(np.nanmean(dists))
                ac = float(np.nanmean(accs)) * 100
                cells.append(f"{md:.3g}/{ac:.0f}%".rjust(COL_W))
        print("    " + f"p[{plo:.2f},{phi:.2f})".ljust(LABEL_W) + "".join(cells))


def _print_prob_std_grid_change(all_results, attr_name):
    """V2 change grid: per (prob row, std col) cell, the model's change over the
    corrupted input = (predicted - corrupted), as Δmean_dist / Δacc%. Distance:
    negative = better (error reduced); accuracy: positive = better. Across-run
    mean (single run shows its own value), mirroring _print_prob_std_grid. Needs
    the by_prob_std grid on both the predicted 'all' and the 'all_corrupted'
    baseline (attached together in evaluate)."""
    pred = [r['all'][attr_name]['by_prob_std']           for r in all_results]
    corr = [r['all_corrupted'][attr_name]['by_prob_std'] for r in all_results]
    n_p, n_s = len(pred[0]), len(pred[0][0])
    LABEL_W, COL_W = 16, 16
    print(f"    By prob (rows) × std (cols)   cell = Δmean_dist / Δacc%   (− dist / + acc = better)")
    header = " " * LABEL_W + "".join(
        f"std[{_T_EDGES[si]:.2f},{min(_T_EDGES[si + 1], 1.0):.2f})".rjust(COL_W)
        for si in range(n_s))
    print("    " + header)
    for pi in range(n_p):
        plo, phi = _T_EDGES[pi], min(_T_EDGES[pi + 1], 1.0)
        cells = []
        for si in range(n_s):
            ntot = sum(g[pi][si]['n'] for g in pred)
            d_imp = np.array([p[pi][si]['mean_dist'] - c[pi][si]['mean_dist']
                              for p, c in zip(pred, corr)], dtype=float)
            a_imp = np.array([p[pi][si]['accuracy'] - c[pi][si]['accuracy']
                              for p, c in zip(pred, corr)], dtype=float)
            if ntot == 0 or np.all(np.isnan(d_imp)):
                cells.append("-".rjust(COL_W))
            else:
                md = float(np.nanmean(d_imp))
                ac = float(np.nanmean(a_imp)) * 100
                cells.append(f"{md:+.3g}/{ac:+.0f}%".rjust(COL_W))
        print("    " + f"p[{plo:.2f},{phi:.2f})".ljust(LABEL_W) + "".join(cells))


def _print_prob_std_grid_fp(all_results, attr_name):
    """V2 false-positive grid: per (prob row, std col) cell, the rate at which
    the model rewrote tokens the corruptor had left already correct, alongside
    the mean distance of that damage. Across-run mean (a single-run list shows
    that run's own value), mirroring _print_prob_std_grid. Note the binning is
    still by the sequence's corruption knobs -- a cell says "when this attribute
    was corrupted THIS hard, this is how much collateral damage the model did to
    the parts of it that were still correct"."""
    grids = [r['unchanged'][attr_name]['by_prob_std'] for r in all_results]
    n_p, n_s = len(grids[0]), len(grids[0][0])
    LABEL_W, COL_W = 16, 15
    print(f"    By prob (rows) × std (cols)   cell = fp% / mean_dist   (lower = less over-correction)")
    header = " " * LABEL_W + "".join(
        f"std[{_T_EDGES[si]:.2f},{min(_T_EDGES[si + 1], 1.0):.2f})".rjust(COL_W)
        for si in range(n_s))
    print("    " + header)
    for pi in range(n_p):
        plo, phi = _T_EDGES[pi], min(_T_EDGES[pi + 1], 1.0)
        cells = []
        for si in range(n_s):
            ntot = sum(g[pi][si]['n'] for g in grids)
            fps  = np.array([g[pi][si]['fp_rate']  for g in grids], dtype=float)
            dsts = np.array([g[pi][si]['mean_dist'] for g in grids], dtype=float)
            if ntot == 0 or np.all(np.isnan(fps)):
                cells.append("-".rjust(COL_W))
            else:
                fp = float(np.nanmean(fps)) * 100
                md = float(np.nanmean(dsts))
                cells.append(f"{fp:.2f}%/{md:.3g}".rjust(COL_W))
        print("    " + f"p[{plo:.2f},{phi:.2f})".ljust(LABEL_W) + "".join(cells))


def _print_timing_grid(all_results, grid_key):
    """Net timing (seconds/sequence, + = output runs long) as a prob×std grid,
    mirroring _print_prob_std_grid: rows = substitution prob, cols = jump std,
    each cell the across-run mean net seconds/sequence for sequences whose
    corruption fell in that (prob, std) cell. '-' marks an empty cell."""
    grids = [r['ins_del']['timing'][grid_key] for r in all_results]
    n_p, n_s = len(grids[0]), len(grids[0][0])
    LABEL_W, COL_W = 16, 15
    header = " " * LABEL_W + "".join(
        f"std[{_T_EDGES[si]:.2f},{min(_T_EDGES[si + 1], 1.0):.2f})".rjust(COL_W)
        for si in range(n_s))
    print("    " + header)
    for pi in range(n_p):
        plo, phi = _T_EDGES[pi], min(_T_EDGES[pi + 1], 1.0)
        cells = []
        for si in range(n_s):
            ntot = sum(g[pi][si]['n'] for g in grids)
            nets = np.array([g[pi][si]['net_per_seq'] for g in grids], dtype=float)
            if ntot == 0 or np.all(np.isnan(nets)):
                cells.append("-".rjust(COL_W))
            else:
                cells.append(f"{float(np.nanmean(nets)):+.3g}".rjust(COL_W))
        print("    " + f"p[{plo:.2f},{phi:.2f})".ljust(LABEL_W) + "".join(cells))


def _print_timing_byt(all_results, key, comp_field, comp_label):
    """1D net-timing breakdown by a single rate (insertion or deletion), showing
    the dominant component alongside (phantom for insertions, lost for deletions);
    both in seconds/sequence, averaged over runs."""
    n = len(all_results)
    for bt in _aggregate_by_t(all_results, lambda r, k=key: r['ins_del']['timing'][k]):
        lo, hi = bt['t_range']
        if bt['n'] == 0:
            continue
        print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
              f"net={_pm(bt['net_per_seq_mean'], bt['net_per_seq_std'], n, plus=True)}  "
              f"{comp_label}={_pm(bt[f'{comp_field}_mean'], bt[f'{comp_field}_std'], n, plus=True)}  "
              f"s/seq  n={bt['n']:,}")


def _print_timing_breakdown(all_results):
    """The TIMING breakdown: net seconds/sequence as a function of the time-shift
    and duration corruption grids (prob×std, V2 only) and of the insertion /
    deletion rates. Shared by the reconstruction and change TIMING sections."""
    tim0 = all_results[0]['ins_del']['timing']
    if 'by_shift_prob_std' in tim0:
        print(f"\n    Net timing (s/seq, + = runs long) by TIME-SHIFT corruption "
              f"[prob rows × std cols]:")
        _print_timing_grid(all_results, 'by_shift_prob_std')
        print(f"\n    Net timing (s/seq, + = runs long) by DURATION corruption "
              f"[prob rows × std cols]:")
        _print_timing_grid(all_results, 'by_dur_prob_std')
        # Sanity checks: pitch/velocity corruption shouldn't move timing at all,
        # so these grids should read ~flat (≈ the global net in every cell).
        print(f"\n    Net timing (s/seq) by PITCH corruption "
              f"[prob rows × std cols]  (sanity: should be ~flat):")
        _print_timing_grid(all_results, 'by_pitch_prob_std')
        print(f"\n    Net timing (s/seq) by VELOCITY corruption "
              f"[prob rows × std cols]  (sanity: should be ~flat):")
        _print_timing_grid(all_results, 'by_vel_prob_std')
    if 'by_insert_t' in tim0:
        print(f"\n    Net timing (s/seq) by INSERTION rate (phantom = kept-insertion time):")
        _print_timing_byt(all_results, 'by_insert_t', 'phantom_per_seq', 'phantom')
        print(f"    Net timing (s/seq) by DELETION rate (lost = false-NUL time removed):")
        _print_timing_byt(all_results, 'by_delete_t', 'lost_per_seq', 'lost')


def _print_attr_block(all_results, subset, attr_name, units):
    """Per-attribute absolute-metrics block (tokens, mean distance, exact
    accuracy, and the by-corruption-level breakdown) for one subset. Shared by
    the reconstruction ('all'/'changed') and corrupted-input ('all_corrupted')
    sections so their layout stays identical. For V2 predicted subsets the 1D
    by-t table is replaced by the 2D prob×std grid (it subsumes the prob axis and
    adds the std axis); every other case keeps the 1D by-corruption-level table."""
    n = len(all_results)
    n_tok = sum(r[subset][attr_name]['n_tokens'] for r in all_results)
    dists = [r[subset][attr_name]['mean_dist'] for r in all_results]
    accs  = [r[subset][attr_name]['accuracy']  for r in all_results]
    print(f"\n  {attr_name.upper()}")
    print(f"    Tokens evaluated : {n_tok:>12,}")
    print(f"    Mean distance    : {_ms(dists)}  {units}")
    print(f"    Exact accuracy   : {_ms(accs, prec=2, scale=100)}%")
    if all('by_prob_std' in r[subset][attr_name] for r in all_results):
        _print_prob_std_grid(all_results, subset, attr_name)
        return
    print(f"    By corruption level (t):")
    for bt in _aggregate_by_t(all_results, lambda r, s=subset, a=attr_name: r[s][a]['by_t']):
        lo, hi = bt['t_range']
        if bt['n'] == 0:
            continue
        print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
              f"mean_dist={_pm(bt['mean_dist_mean'], bt['mean_dist_std'], n)}  "
              f"acc={_pm(bt['accuracy_mean']*100, bt['accuracy_std']*100, n, prec=1)}%  n={bt['n']:,}")


def print_reconstruction(all_results, label='') -> None:
    """Semantic-reconstruction section (model prediction vs. truth) for one run
    (list length 1: plain values) or an aggregate over runs (length N: mean ±
    std). Union of the former print_results + print_aggregated."""
    n = len(all_results)
    header = f"  SEMANTIC RECONSTRUCTION QUALITY{f'  [{label}]' if label else ''}"
    for subset in ('all', 'changed'):
        sub_label = 'ALL real tokens' if subset == 'all' else 'CHANGED tokens only'
        print(f"\n{'=' * 64}")
        print(f"{header}  —  {sub_label}")
        print(f"{'=' * 64}")
        for cat_id, (attr_name, units) in _ATTR.items():
            _print_attr_block(all_results, subset, attr_name, units)

    if all('ins_del' in r for r in all_results):
        print(f"\n{'=' * 64}")
        print(f"{header}  —  INSERTIONS / DELETIONS")
        print(f"{'=' * 64}")
        # insertions
        n_ins   = sum(r['ins_del']['insertion']['n_inserted'] for r in all_results)
        ins_acc = [r['ins_del']['insertion']['accuracy'] for r in all_results]
        fp_rate = [r['ins_del']['insertion']['fp_nul_rate'] for r in all_results]
        n_kept  = sum(r['ins_del']['insertion']['n_real_kept'] for r in all_results)
        print(f"\n  INSERTIONS (target <NUL>: note should be removed)")
        print(f"    Inserted notes   : {n_ins:>12,}")
        print(f"    NUL accuracy     : {_ms(ins_acc, prec=2, scale=100)}%")
        print(f"    FP-NUL rate      : {_ms(fp_rate, prec=2, scale=100)}%  (real kept notes wrongly <NUL>'d; n={n_kept:,})")
        print(f"    By insertion-rate (t):")
        for bt in _aggregate_by_t(all_results, lambda r: r['ins_del']['insertion']['by_t']):
            lo, hi = bt['t_range']
            if bt['n'] == 0:
                continue
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                  f"NUL acc={_pm(bt['accuracy_mean']*100, bt['accuracy_std']*100, n, prec=1)}%  "
                  f"fp_nul={_pm(bt['fp_nul_rate_mean']*100, bt['fp_nul_rate_std']*100, n, prec=2)}%  n={bt['n']:,}")
        # deletions
        n_del  = sum(r['ins_del']['deletion']['n_deleted'] for r in all_results)
        n_real = sum(r['ins_del']['deletion']['n_real_deleted'] for r in all_results)
        del_acc  = [r['ins_del']['deletion']['accuracy']          for r in all_results]
        del_dist = [r['ins_del']['deletion']['mean_dist']         for r in all_results]
        del_wnul = [r['ins_del']['deletion']['wrongly_nul_rate']  for r in all_results]
        del_rnul = [r['ins_del']['deletion']['real_del_nul_rate'] for r in all_results]
        print(f"\n  DELETIONS (input <NUL>: note must be restored)")
        print(f"    Deleted notes    : {n_del:>12,}")
        print(f"    Exact accuracy   : {_ms(del_acc, prec=2, scale=100)}%")
        print(f"    Mean distance    : {_ms(del_dist)}  semitones (non-NUL preds)")
        print(f"    Wrongly-NUL rate : {_ms(del_wnul, prec=2, scale=100)}%  (real note left deleted, over ALL deletions)")
        print(f"    Real-del NUL rate: {_ms(del_rnul, prec=2, scale=100)}%  (of REAL deleted notes, fraction left NUL; n_real={n_real:,})")
        print(f"    By deletion-rate (t):")
        for bt in _aggregate_by_t(all_results, lambda r: r['ins_del']['deletion']['by_t']): 
            lo, hi = bt['t_range']
            if bt['n'] == 0:
                continue
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                  f"acc={_pm(bt['accuracy_mean']*100, bt['accuracy_std']*100, n, prec=1)}%  "
                  f"mean_dist={_pm(bt['mean_dist_mean'], bt['mean_dist_std'], n)}  "
                  f"wrongly_nul={_pm(bt['wrongly_nul_rate_mean']*100, bt['wrongly_nul_rate_std']*100, n, prec=1)}%  "
                  f"real_del_nul={_pm(bt['real_del_nul_rate_mean']*100, bt['real_del_nul_rate_std']*100, n, prec=1)}%  n={bt['n']:,}")
        # timing
        phantom_rate = [r['ins_del']['timing']['phantom_sec_per_kept_insertion'] for r in all_results]
        lost_rate    = [r['ins_del']['timing']['lost_sec_per_false_nul']         for r in all_results]
        net_seq      = [r['ins_del']['timing']['net_sec_per_seq']                for r in all_results]
        phantom_seq  = [r['ins_del']['timing']['phantom_sec_per_seq']            for r in all_results]
        lost_seq     = [r['ins_del']['timing']['lost_sec_per_seq']               for r in all_results]
        n_kept  = sum(r['ins_del']['timing']['n_kept_insertions'] for r in all_results)
        n_false = sum(r['ins_del']['timing']['n_false_nuls']      for r in all_results)
        print(f"\n  TIMING (net effect of insertion/deletion errors)")
        print(f"    Phantom time     : {_ms(phantom_rate)}  s/kept-insertion  (n={n_kept:,})")
        print(f"    Lost time        : {_ms(lost_rate)}  s/false-NUL  (n={n_false:,})")
        print(f"    Net per sequence : {_ms(net_seq, plus=True)}  s  "
              f"(phantom {_ms(phantom_seq)} - lost {_ms(lost_seq)}; + = runs long)")
        _print_timing_breakdown(all_results)
    print(f"\n{'=' * 64}\n")


def _improvement_bins(pred_by_t, corr_by_t):
    """Per-t-bin CHANGE of the model over the corrupted input, for one run:
    both metrics are (predicted - corrupted). For distance a NEGATIVE change is
    the improvement (error reduced); for accuracy a POSITIVE change is the
    improvement (accuracy gained). n is the shared accuracy denominator
    (identical for the two subsets over the same positions). Feed the resulting
    list to _aggregate_by_t to average over runs."""
    return [{'t_range': p['t_range'], 'n': p['n'],
             'dist_imp': p['mean_dist'] - c['mean_dist'],
             'acc_imp':  p['accuracy'] - c['accuracy']}
            for p, c in zip(pred_by_t, corr_by_t)]


def _aggregate_by_t(all_results, get_bins):
    """get_bins(r) -> a run's list of per-t-bin dicts. Returns one aggregated
    dict per bin: every numeric field becomes <field>_mean / <field>_std across
    runs (NaN bins ignored via nanmean/nanstd), plus t_range and summed n."""
    per_run = [get_bins(r) for r in all_results]
    out = []
    for bi in range(len(per_run[0])):
        bins_bi = [pr[bi] for pr in per_run]
        agg = {'t_range': bins_bi[0]['t_range'],
               'n': sum(b['n'] for b in bins_bi)}
        for key in bins_bi[0]:
            if key in ('t_range', 'n'):
                continue
            vals = np.array([b[key] for b in bins_bi], dtype=float)
            if np.all(np.isnan(vals)):
                agg[f'{key}_mean'] = agg[f'{key}_std'] = float('nan')
            else:
                agg[f'{key}_mean'] = float(np.nanmean(vals))
                agg[f'{key}_std']  = float(np.nanstd(vals))
        out.append(agg)
    return out


def print_corrupted(all_results, label='') -> None:
    """Corrupted-input-vs-truth section (the pre-restoration baseline) for one
    run (list length 1) or an aggregate over runs (length N: mean ± std).
    Reported for the 'all' subset only -- on 'changed' the corrupted token never
    equals the truth, so its accuracy is 0 by construction and carries no
    signal. Shares _print_attr_block with the reconstruction section."""
    header = f"  CORRUPTED INPUT vs TRUTH{f'  [{label}]' if label else ''}"
    print(f"\n{'=' * 64}")
    print(header)
    print(f"  metrics of the corrupted sequence BEFORE the model (restoration baseline)")
    print(f"{'=' * 64}  —  ALL real tokens")
    for cat_id, (attr_name, units) in _ATTR.items():
        _print_attr_block(all_results, 'all_corrupted', attr_name, units)
    print(f"\n{'=' * 64}\n")


def print_improvement(all_results, label='') -> None:
    """Change (model prediction vs. corrupted input) section for one run
    (list length 1) or an aggregate over runs (length N: mean ± std), for the
    'all' subset. Both metrics are reported as (predicted - corrupted):
      Δ mean distance  -- NEGATIVE is the improvement (error reduced)
      Δ exact accuracy -- POSITIVE is the improvement (accuracy gained)

    For mistake-sim an INSERTIONS / DELETIONS block follows: insertion NUL
    accuracy and timing net (the model's ins/del quality), plus -- for
    completeness -- the deletion restoration rate (fraction NOT wrongly nulled;
    the corrupted input is all-NUL there), exact accuracy, mean distance, and
    the real-deletion NUL rate. Deletions/insertions have no substitution-style
    corrupted baseline to diff against, so these are the model's own metrics."""
    n = len(all_results)
    header = f"  CHANGE (model prediction - corrupted input){f'  [{label}]' if label else ''}"
    print(f"\n{'=' * 64}")
    print(header)
    print(f"  distance: - = better (error reduced)    accuracy: + = better (more accurate)")
    print(f"{'=' * 64}  —  ALL real tokens")
    for cat_id, (attr_name, units) in _ATTR.items():
        d_imp = [r['all'][attr_name]['mean_dist'] - r['all_corrupted'][attr_name]['mean_dist']
                 for r in all_results]
        a_imp = [r['all'][attr_name]['accuracy'] - r['all_corrupted'][attr_name]['accuracy']
                 for r in all_results]
        print(f"\n  {attr_name.upper()}")
        print(f"    Δ mean distance  : {_ms(d_imp, plus=True)}  {units}")
        print(f"    Δ exact accuracy : {_ms(a_imp, prec=2, scale=100, plus=True)}%")
        if all('by_prob_std' in r['all'][attr_name]
               and 'by_prob_std' in r['all_corrupted'][attr_name] for r in all_results):
            _print_prob_std_grid_change(all_results, attr_name)
            continue
        print(f"    By corruption level (t):")
        for bt in _aggregate_by_t(all_results, lambda r, a=attr_name: _improvement_bins(
                r['all'][a]['by_t'], r['all_corrupted'][a]['by_t'])):
            lo, hi = bt['t_range']
            if bt['n'] == 0:
                continue
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                  f"Δmean_dist={_pm(bt['dist_imp_mean'], bt['dist_imp_std'], n, plus=True)}  "
                  f"Δacc={_pm(bt['acc_imp_mean']*100, bt['acc_imp_std']*100, n, prec=1, plus=True)}%  n={bt['n']:,}")

    if all('ins_del' in r for r in all_results):
        n_ins   = sum(r['ins_del']['insertion']['n_inserted'] for r in all_results)
        n_del   = sum(r['ins_del']['deletion']['n_deleted'] for r in all_results)
        n_real  = sum(r['ins_del']['deletion']['n_real_deleted'] for r in all_results)
        ins_acc      = [r['ins_del']['insertion']['accuracy']       for r in all_results]
        fp_rate      = [r['ins_del']['insertion']['fp_nul_rate']    for r in all_results]
        n_kept       = sum(r['ins_del']['insertion']['n_real_kept'] for r in all_results)
        del_restored = [r['ins_del']['deletion']['restored_rate']   for r in all_results]
        del_acc      = [r['ins_del']['deletion']['accuracy']        for r in all_results]
        del_dist     = [r['ins_del']['deletion']['mean_dist']       for r in all_results]
        del_rnul     = [r['ins_del']['deletion']['real_del_nul_rate'] for r in all_results]
        net_seq      = [r['ins_del']['timing']['net_sec_per_seq']   for r in all_results]
        print(f"\n{'=' * 64}  —  INSERTIONS / DELETIONS")
        print(f"  (model ins/del quality; deletions start from all-NUL, so no diff baseline)")
        print(f"\n  INSERTIONS (target <NUL>: note should be removed)")
        print(f"    Inserted notes   : {n_ins:>12,}")
        print(f"    NUL accuracy     : {_ms(ins_acc, prec=2, scale=100)}%")
        print(f"    FP-NUL rate      : {_ms(fp_rate, prec=2, scale=100)}%  (real kept notes wrongly <NUL>'d; n={n_kept:,})")
        print(f"    By insertion-rate (t):")
        for bt in _aggregate_by_t(all_results, lambda r: r['ins_del']['insertion']['by_t']):
            lo, hi = bt['t_range']
            if bt['n'] == 0:
                continue
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                  f"NUL acc={_pm(bt['accuracy_mean']*100, bt['accuracy_std']*100, n, prec=1)}%  "
                  f"fp_nul={_pm(bt['fp_nul_rate_mean']*100, bt['fp_nul_rate_std']*100, n, prec=2)}%  n={bt['n']:,}")
        print(f"\n  DELETIONS (input <NUL>: note must be restored)")
        print(f"    Deleted notes    : {n_del:>12,}")
        print(f"    Restored         : {_ms(del_restored, prec=2, scale=100)}%  (not wrongly nulled)")
        print(f"    Exact accuracy   : {_ms(del_acc, prec=2, scale=100)}%")
        print(f"    Mean distance    : {_ms(del_dist)}  semitones (non-NUL preds)")
        print(f"    Real-del NUL rate: {_ms(del_rnul, prec=2, scale=100)}%  (of REAL deleted notes, left NUL; n_real={n_real:,})")
        print(f"    By deletion-rate (t):")
        for bt in _aggregate_by_t(all_results, lambda r: r['ins_del']['deletion']['by_t']):
            lo, hi = bt['t_range']
            if bt['n'] == 0:
                continue
            # restored = 1 - wrongly_nul (deterministic per run, so same std)
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                  f"restored={_pm((1-bt['wrongly_nul_rate_mean'])*100, bt['wrongly_nul_rate_std']*100, n, prec=1)}%  "
                  f"acc={_pm(bt['accuracy_mean']*100, bt['accuracy_std']*100, n, prec=1)}%  "
                  f"mean_dist={_pm(bt['mean_dist_mean'], bt['mean_dist_std'], n)}  "
                  f"real_del_nul={_pm(bt['real_del_nul_rate_mean']*100, bt['real_del_nul_rate_std']*100, n, prec=1)}%  n={bt['n']:,}")
        print(f"\n  TIMING")
        print(f"    Net per sequence : {_ms(net_seq, plus=True)}  s  (+ = runs long)")
        _print_timing_breakdown(all_results)
    print(f"\n{'=' * 64}\n")


def print_false_positive(all_results, label='') -> None:
    """FALSE-POSITIVE CHANGE RATE section (over-correction / collateral damage)
    for one run (list length 1) or an aggregate over runs (length N: mean ± std).

    Scored on the 'unchanged' subset -- the tokens the corruptor left ALREADY
    CORRECT (corrupted input == target). The model should copy those through, so

        fp change rate = fraction of already-correct tokens it rewrote anyway

    is the collateral damage the headline Δ metrics net away invisibly: a model
    can post a good Δ while quietly wrecking notes that needed no repair. Mean
    distance is the SIZE of that damage: every already-correct token whose
    prediction is not <NUL> contributes, and the untouched ones contribute 0
    (same NUL handling as the reconstruction section, whose mean distance it is
    directly comparable with -- same positions' units, disjoint subset).

    Broken down by corruption level exactly like the reconstruction section: the
    prob×std grid for V2, the 1D by-t table otherwise. The insertion/deletion
    analogue (FP-NUL: real, kept notes the model wrongly flagged <NUL>) already
    exists in the ins/del metrics and is restated here so all of the model's
    false-positive behavior reads in one place.

    Note for MaskingCorruption: unchanged positions there are unmasked, forced
    copies, so the rate is 0 by construction."""
    n = len(all_results)
    header = f"  FALSE-POSITIVE CHANGE RATE{f'  [{label}]' if label else ''}"
    print(f"\n{'=' * 64}")
    print(header)
    print(f"  how often the model REWRITES a token the corruption left already correct")
    print(f"{'=' * 64}  —  ALREADY-CORRECT tokens")
    for cat_id, (attr_name, units) in _ATTR.items():
        u     = [r['unchanged'][attr_name] for r in all_results]
        n_tok = sum(x['n_tokens'] for x in u)
        fps   = [x['fp_rate']   for x in u]
        dists = [x['mean_dist'] for x in u]
        print(f"\n  {attr_name.upper()}")
        print(f"    Already-correct  : {n_tok:>12,}  tokens")
        print(f"    FP change rate   : {_ms(fps, prec=2, scale=100)}%")
        print(f"    Mean distance    : {_ms(dists)}  {units}  (damage size; 0 = left untouched)")
        if all('by_prob_std' in x for x in u):
            _print_prob_std_grid_fp(all_results, attr_name)
            continue
        print(f"    By corruption level (t):")
        for bt in _aggregate_by_t(all_results, lambda r, a=attr_name: r['unchanged'][a]['by_t']):
            lo, hi = bt['t_range']
            if bt['n'] == 0:
                continue
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                  f"fp={_pm(bt['fp_rate_mean']*100, bt['fp_rate_std']*100, n, prec=2)}%  "
                  f"mean_dist={_pm(bt['mean_dist_mean'], bt['mean_dist_std'], n)}  n={bt['n']:,}")

    if all('ins_del' in r for r in all_results):
        # The ins/del-side false positive: a real note, shown to the model as
        # genuine (not inserted, not deleted), that it nonetheless flagged <NUL>
        # -- i.e. a hallucinated deletion. Same accounting as in the ins/del
        # section; repeated here so every false-positive rate reads together.
        fp_rate = [r['ins_del']['insertion']['fp_nul_rate']    for r in all_results]
        n_kept  = sum(r['ins_del']['insertion']['n_real_kept'] for r in all_results)
        print(f"\n{'=' * 64}  —  INSERTIONS / DELETIONS")
        print(f"\n  FP-NUL (real kept notes the model wrongly flagged <NUL>)")
        print(f"    Real kept notes  : {n_kept:>12,}")
        print(f"    FP-NUL rate      : {_ms(fp_rate, prec=2, scale=100)}%")
        print(f"    By insertion-rate (t):")
        # The bin denominator here is fp_n (real kept notes), NOT the by_t 'n'
        # (inserted notes): a bin with an insertion rate near 0 holds no
        # insertions but plenty of real kept notes -- and that is exactly the
        # bin where a false alarm is most damning -- so skipping on 'n' would
        # hide it. fp_n is summed across runs directly; _aggregate_by_t only
        # exposes per-run means/stds.
        ins_bins = [r['ins_del']['insertion']['by_t'] for r in all_results]
        for bi, bt in enumerate(_aggregate_by_t(all_results,
                                                lambda r: r['ins_del']['insertion']['by_t'])):
            lo, hi = bt['t_range']
            fp_tot = sum(b[bi]['fp_n'] for b in ins_bins)
            if fp_tot == 0:
                continue
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                  f"fp_nul={_pm(bt['fp_nul_rate_mean']*100, bt['fp_nul_rate_std']*100, n, prec=2)}%  "
                  f"n={fp_tot:,}")
    print(f"\n{'=' * 64}\n")


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def _nan_to_none(obj):
    """Recursively replace float NaN with None so the dict is valid JSON."""
    if isinstance(obj, float) and obj != obj:
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    return obj


def save_results(results: dict, output_dir: Path) -> None:
    """Save one run's results to output_dir.

    Writes:
        results.json               — full nested metrics dict (incl. ins_del)
        summary.csv                — flat table (one row per subset × attribute)
        by_t_summary.csv           — same metrics broken down by t-band
        false_positive_summary.csv — false-positive change rate (already-correct
                                     tokens the model rewrote), headline + by-t
                                     (+ the prob×std grid for V2)
        ins_del_summary.csv        — insertion/deletion/timing metrics (mistake-sim only)

    Confusion matrices are NOT saved per run anymore -- a single run-averaged
    matrix is saved at the end by save_confusion_average().
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(_nan_to_none(results), f, indent=2)

    # subsets present in this result dict (predicted + corrupted-input twins)
    subsets = [s for s in ('all', 'changed', 'unchanged',
                           'all_corrupted', 'changed_corrupted')
               if s in results]

    with open(output_dir / 'summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute', 'mean_dist', 'accuracy', 'n_tokens'])
        for subset in subsets:
            for _, (attr_name, _) in _ATTR.items():
                s = results[subset][attr_name]
                writer.writerow([subset, attr_name,
                                  s['mean_dist'], s['accuracy'], s['n_tokens']])

    with open(output_dir / 'by_t_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute', 't_lo', 't_hi', 'mean_dist', 'accuracy', 'n'])
        for subset in subsets:
            for _, (attr_name, _) in _ATTR.items():
                for bt in results[subset][attr_name]['by_t']:
                    lo, hi = bt['t_range']
                    writer.writerow([subset, attr_name, lo, hi,
                                     bt['mean_dist'], bt['accuracy'], bt['n']])

    # False-positive change rate (the 'unchanged' subset: already-correct tokens
    # the model rewrote). Written as its own file, with fp_rate materialized,
    # rather than as extra columns on summary.csv/by_t_summary.csv -- those
    # schemas stay as they were.
    with open(output_dir / 'false_positive_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['attribute', 'breakdown', 'p_lo', 'p_hi', 's_lo', 's_hi',
                         'fp_rate', 'mean_dist', 'n'])
        for _, (attr_name, _) in _ATTR.items():
            u = results['unchanged'][attr_name]
            writer.writerow([attr_name, 'total', '', '', '', '',
                             u['fp_rate'], u['mean_dist'], u['n_tokens']])
            for bt in u['by_t']:
                lo, hi = bt['t_range']
                writer.writerow([attr_name, 't', lo, hi, '', '',
                                 bt['fp_rate'], bt['mean_dist'], bt['n']])
            for row in u.get('by_prob_std', []):
                for cell in row:
                    writer.writerow([attr_name, 'prob_std', *cell['p_range'], *cell['s_range'],
                                     cell['fp_rate'], cell['mean_dist'], cell['n']])
        if 'ins_del' in results:
            ins = results['ins_del']['insertion']
            writer.writerow(['ins_del_nul', 'total', '', '', '', '',
                             ins['fp_nul_rate'], '', ins['n_real_kept']])
            for bt in ins['by_t']:
                lo, hi = bt['t_range']
                writer.writerow(['ins_del_nul', 't', lo, hi, '', '',
                                 bt['fp_nul_rate'], '', bt['fp_n']])

    # V2 only: the 2D prob×std grid (predicted 'all'/'changed'/'unchanged' +
    # corrupted 'all_corrupted').
    if 'by_prob_std' in results.get('all', {}).get('pitch', {}):
        with open(output_dir / 'by_prob_std_summary.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['subset', 'attribute', 'p_lo', 'p_hi', 's_lo', 's_hi',
                             'mean_dist', 'accuracy', 'n'])
            for subset in ('all', 'changed', 'unchanged', 'all_corrupted'):
                for _, (attr_name, _) in _ATTR.items():
                    for row in results[subset][attr_name]['by_prob_std']:
                        for cell in row:
                            plo, phi = cell['p_range']
                            slo, shi = cell['s_range']
                            writer.writerow([subset, attr_name, plo, phi, slo, shi,
                                             cell['mean_dist'], cell['accuracy'], cell['n']])

    if 'ins_del' in results:
        with open(output_dir / 'ins_del_summary.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['group', 'metric', 'value'])
            for group in ('insertion', 'deletion', 'timing'):
                for k, v in results['ins_del'][group].items():
                    if isinstance(v, list):   # by_t and the timing breakdown tables
                        continue
                    writer.writerow([group, k, v])

        # TIMING breakdown tables: net/phantom/lost seconds per sequence, binned
        # by the corruption knobs (time-shift & duration prob×std grids for V2,
        # plus the insertion/deletion-rate 1D breakdowns).
        tim = results['ins_del']['timing']
        if 'by_insert_t' in tim:
            with open(output_dir / 'timing_breakdown.csv', 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['breakdown', 'p_lo', 'p_hi', 's_lo', 's_hi',
                                 'net_per_seq', 'phantom_per_seq', 'lost_per_seq', 'n'])
                for gkey, gname in (('by_shift_prob_std', 'time_shift'),
                                    ('by_dur_prob_std', 'duration'),
                                    ('by_pitch_prob_std', 'pitch'),
                                    ('by_vel_prob_std', 'velocity')):
                    for row in tim.get(gkey, []):
                        for c in row:
                            writer.writerow([gname, *c['p_range'], *c['s_range'],
                                             c['net_per_seq'], c['phantom_per_seq'],
                                             c['lost_per_seq'], c['n']])
                for rkey, rname in (('by_insert_t', 'insertion_rate'),
                                    ('by_delete_t', 'deletion_rate')):
                    for c in tim[rkey]:
                        lo, hi = c['t_range']
                        writer.writerow([rname, lo, hi, '', '',
                                         c['net_per_seq'], c['phantom_per_seq'],
                                         c['lost_per_seq'], c['n']])

    print(f">> Saved results to {output_dir}")


# ---------------------------------------------------------------------------
# Confusion-matrix rendering / averaged saving
# ---------------------------------------------------------------------------

def _get_plt():
    """Headless matplotlib.pyplot, or None if matplotlib is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:  # pragma: no cover - depends on env
        print(f">> matplotlib unavailable ({e}); skipping confusion-matrix figures.")
        return None


def confusion_figure(cm, cat_id, attr_name, subset, caption=''):
    """Render one confusion matrix as a matplotlib figure (log1p-normalized).

    Rendered in grayscale: darker = fewer counts at that (true, pred) cell,
    lighter = more. For the pitch matrix, index 0 is the <NUL> marker
    (insertion/deletion mass). The NUL row/col is split off from the
    substitution block and centred in a blank corridor -- half way between the
    axis and the body -- so it reads as distinct from substitution errors, and
    the (NUL true, NUL predicted) "correct" cell is drawn as an isolated square
    in that corridor. The whole background -- figure, axes, and every gap -- is
    left transparent (the figure is saved with transparent=True), so only the
    grayscale cells and labels carry ink; drop it onto any paper background
    (e.g. a light grey) as needed. Returns the figure, or None if matplotlib is
    unavailable.
    """
    plt = _get_plt()
    if plt is None:
        return None

    img = np.log1p(np.asarray(cm, dtype=np.float64))
    if img.max() > 0:
        img /= img.max()

    has_nul = _CONF_SIZES[cat_id] != _CAT_SIZES[cat_id]
    if has_nul:
        # Split the NUL row/col (index 0) off from the substitution block and
        # centre it in a blank corridor: `gut` blank cells on EACH side put the
        # NUL band exactly half way between the axis and the body. Gaps are NaN
        # (transparent). The (NUL, NUL) correct cell is placed as an isolated
        # square in that corridor so it stays readable on its own.
        sz     = img.shape[0]          # NUL + real bins
        n_real = sz - 1
        gut    = max(2, n_real // 32)  # blank width on each side of the NUL band
        nul    = gut                   # NUL band index (blank [0, gut) before it)
        b0     = 2 * gut + 1           # body start (blank gutter [gut+1, b0) after)
        disp = np.full((sz + 2 * gut, sz + 2 * gut), np.nan)
        disp[b0:, b0:] = img[1:, 1:]   # substitution block
        disp[nul, nul] = img[0, 0]     # isolated NUL-correct square
        disp[nul, b0:] = img[0, 1:]    # NUL true,  real predicted
        disp[b0:, nul] = img[1:, 0]    # real true, NUL predicted
    else:
        disp = img

    fig, ax = plt.subplots(figsize=(5.5, 5))
    # Grayscale: 0 -> black (fewest counts), 1 -> white (most counts). NaN gaps
    # stay transparent (the whole figure is saved with transparent=True), so the
    # background can be set to anything when the figure is placed in a document.
    cmap = plt.get_cmap('gray').copy()
    cmap.set_bad(alpha=0.0)
    ax.imshow(disp, cmap=cmap, interpolation='nearest')
    if has_nul:
        mid = n_real // 2
        ticks  = [nul, b0 + mid, b0 + n_real - 1]
        labels = ['NUL', str(mid), str(n_real - 1)]
        ax.set_xticks(ticks); ax.set_xticklabels(labels)
        ax.set_yticks(ticks); ax.set_yticklabels(labels)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    title = f'{attr_name} [{subset}]'
    if caption:
        title += f'\n{caption}'
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def average_conf_matrices(all_conf_matrices: list) -> dict:
    """Element-wise mean of the per-run count matrices -> float64 matrices.

    Subsets are taken from the dicts themselves ('all'/'changed' for test.py;
    test_with_resample.py uses 'aligned' for mistake-sim)."""
    n = len(all_conf_matrices)
    return {
        subset: {
            cat_id: sum(cm[subset][cat_id].astype(np.float64)
                        for cm in all_conf_matrices) / n
            for cat_id in _ATTR
        }
        for subset in all_conf_matrices[0]
    }


def save_confusion_average(avg_conf: dict, output_dir: Path, n_runs: int) -> None:
    """Save the run-averaged confusion matrices as .npy + rendered .png.

    The .npy holds the untouched averaged counts (pitch: [129, 129] with
    row/col 0 = <NUL>); the visual NUL gutter exists only in the .png render.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for subset in avg_conf:
        for cat_id, (attr_name, _) in _ATTR.items():
            cm = avg_conf[subset][cat_id]
            np.save(output_dir / f'confusion_{attr_name}_{subset}_avg.npy', cm)
            fig = confusion_figure(cm, cat_id, attr_name, subset,
                                   caption=f'mean over {n_runs} run(s)')
            if fig is not None:
                fig.savefig(output_dir / f'confusion_{attr_name}_{subset}_avg.png',
                            dpi=150, transparent=True)
                import matplotlib.pyplot as plt
                plt.close(fig)
    print(f">> Saved averaged confusion matrices to {output_dir}")


def save_aggregate(all_results: list, output_dir: Path) -> None:
    """Save mean ± std summaries across all runs (confusion matrices are
    handled separately by save_confusion_average)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # predicted + corrupted-input subsets, whichever are present
    agg_subsets = [s for s in ('all', 'changed', 'unchanged',
                               'all_corrupted', 'changed_corrupted')
                   if s in all_results[0]]
    with open(output_dir / 'aggregate_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute',
                          'mean_dist_mean', 'mean_dist_std',
                          'accuracy_mean',  'accuracy_std'])
        for subset in agg_subsets:
            for _, (attr_name, _) in _ATTR.items():
                dists = [r[subset][attr_name]['mean_dist'] for r in all_results]
                accs  = [r[subset][attr_name]['accuracy']  for r in all_results]
                writer.writerow([subset, attr_name,
                                  np.mean(dists), np.std(dists),
                                  np.mean(accs),  np.std(accs)])

    # change (model - corrupted input), 'all' subset. Both are predicted -
    # corrupted: distance change < 0 = better (error down); accuracy change > 0 = better.
    if 'all_corrupted' in all_results[0]:
        with open(output_dir / 'aggregate_improvement.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['subset', 'attribute',
                             'dist_change_mean', 'dist_change_std',
                             'accuracy_change_mean', 'accuracy_change_std'])
            for _, (attr_name, _) in _ATTR.items():
                d_imp = [r['all'][attr_name]['mean_dist'] - r['all_corrupted'][attr_name]['mean_dist']
                         for r in all_results]
                a_imp = [r['all'][attr_name]['accuracy'] - r['all_corrupted'][attr_name]['accuracy']
                         for r in all_results]
                writer.writerow(['all', attr_name,
                                 np.mean(d_imp), np.std(d_imp),
                                 np.mean(a_imp), np.std(a_imp)])

    # by corruption level t, per subset -- predicted all/changed plus the
    # corrupted-input 'all' baseline (same by_t structure).
    byt_subsets = ['all', 'changed', 'unchanged'] + (['all_corrupted'] if 'all_corrupted' in all_results[0] else [])
    with open(output_dir / 'aggregate_by_t_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute', 't_lo', 't_hi',
                          'mean_dist_mean', 'mean_dist_std',
                          'accuracy_mean',  'accuracy_std', 'n_total'])
        for subset in byt_subsets:
            for _, (attr_name, _) in _ATTR.items():
                for bt in _aggregate_by_t(all_results,
                                          lambda r, s=subset, a=attr_name: r[s][a]['by_t']):
                    lo, hi = bt['t_range']
                    writer.writerow([subset, attr_name, lo, hi,
                                     bt['mean_dist_mean'], bt['mean_dist_std'],
                                     bt['accuracy_mean'],  bt['accuracy_std'], bt['n']])

    # False-positive change rate across runs: headline + by-t (+ the prob×std
    # grid for V2), with the ins/del FP-NUL rate appended under the pseudo
    # attribute 'ins_del_nul' -- the same layout as the per-run
    # false_positive_summary.csv, one mean/std pair per cell.
    with open(output_dir / 'aggregate_false_positive.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['attribute', 'breakdown', 'p_lo', 'p_hi', 's_lo', 's_hi',
                         'fp_rate_mean', 'fp_rate_std',
                         'mean_dist_mean', 'mean_dist_std', 'n_total'])
        for _, (attr_name, _) in _ATTR.items():
            u = [r['unchanged'][attr_name] for r in all_results]
            fps   = [x['fp_rate']   for x in u]
            dists = [x['mean_dist'] for x in u]
            writer.writerow([attr_name, 'total', '', '', '', '',
                             np.mean(fps), np.std(fps),
                             np.mean(dists), np.std(dists),
                             sum(x['n_tokens'] for x in u)])
            for bt in _aggregate_by_t(all_results,
                                      lambda r, a=attr_name: r['unchanged'][a]['by_t']):
                lo, hi = bt['t_range']
                writer.writerow([attr_name, 't', lo, hi, '', '',
                                 bt['fp_rate_mean'], bt['fp_rate_std'],
                                 bt['mean_dist_mean'], bt['mean_dist_std'], bt['n']])
            if 'by_prob_std' not in u[0]:
                continue
            grids = [x['by_prob_std'] for x in u]
            for pi in range(len(grids[0])):
                for si in range(len(grids[0][0])):
                    cells = [g[pi][si] for g in grids]
                    fp = np.array([c['fp_rate']   for c in cells], dtype=float)
                    dd = np.array([c['mean_dist'] for c in cells], dtype=float)
                    allnan = np.all(np.isnan(fp))
                    writer.writerow([attr_name, 'prob_std',
                                     *cells[0]['p_range'], *cells[0]['s_range'],
                                     float('nan') if allnan else float(np.nanmean(fp)),
                                     float('nan') if allnan else float(np.nanstd(fp)),
                                     float('nan') if np.all(np.isnan(dd)) else float(np.nanmean(dd)),
                                     float('nan') if np.all(np.isnan(dd)) else float(np.nanstd(dd)),
                                     sum(c['n'] for c in cells)])
        if all('ins_del' in r for r in all_results):
            fp_rate = [r['ins_del']['insertion']['fp_nul_rate'] for r in all_results]
            writer.writerow(['ins_del_nul', 'total', '', '', '', '',
                             np.mean(fp_rate), np.std(fp_rate), '', '',
                             sum(r['ins_del']['insertion']['n_real_kept'] for r in all_results)])
            ins_bins = [r['ins_del']['insertion']['by_t'] for r in all_results]
            for bi, bt in enumerate(_aggregate_by_t(
                    all_results, lambda r: r['ins_del']['insertion']['by_t'])):
                lo, hi = bt['t_range']
                writer.writerow(['ins_del_nul', 't', lo, hi, '', '',
                                 bt['fp_nul_rate_mean'], bt['fp_nul_rate_std'], '', '',
                                 sum(b[bi]['fp_n'] for b in ins_bins)])

    # V2 only: aggregate (mean±std across runs) of the 2D prob×std grid.
    if 'by_prob_std' in all_results[0].get('all', {}).get('pitch', {}):
        with open(output_dir / 'aggregate_by_prob_std.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['subset', 'attribute', 'p_lo', 'p_hi', 's_lo', 's_hi',
                             'mean_dist_mean', 'mean_dist_std',
                             'accuracy_mean', 'accuracy_std', 'n_total'])
            for subset in ('all', 'changed', 'unchanged', 'all_corrupted'):
                for _, (attr_name, _) in _ATTR.items():
                    grids = [r[subset][attr_name]['by_prob_std'] for r in all_results]
                    n_p, n_s = len(grids[0]), len(grids[0][0])
                    for pi in range(n_p):
                        for si in range(n_s):
                            plo, phi = grids[0][pi][si]['p_range']
                            slo, shi = grids[0][pi][si]['s_range']
                            dists = np.array([g[pi][si]['mean_dist'] for g in grids], dtype=float)
                            accs  = np.array([g[pi][si]['accuracy']  for g in grids], dtype=float)
                            ntot  = sum(g[pi][si]['n'] for g in grids)
                            md_m = float(np.nanmean(dists)) if not np.all(np.isnan(dists)) else float('nan')
                            md_s = float(np.nanstd(dists))  if not np.all(np.isnan(dists)) else float('nan')
                            ac_m = float(np.nanmean(accs))  if not np.all(np.isnan(accs))  else float('nan')
                            ac_s = float(np.nanstd(accs))   if not np.all(np.isnan(accs))  else float('nan')
                            writer.writerow([subset, attr_name, plo, phi, slo, shi,
                                             md_m, md_s, ac_m, ac_s, ntot])

    # change (model - corrupted) by corruption level t, 'all' subset
    # (distance change < 0 = better; accuracy change > 0 = better)
    if 'all_corrupted' in all_results[0]:
        with open(output_dir / 'aggregate_improvement_by_t.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['subset', 'attribute', 't_lo', 't_hi',
                             'dist_change_mean', 'dist_change_std',
                             'accuracy_change_mean', 'accuracy_change_std', 'n_total'])
            for _, (attr_name, _) in _ATTR.items():
                for bt in _aggregate_by_t(all_results, lambda r, a=attr_name: _improvement_bins(
                        r['all'][a]['by_t'], r['all_corrupted'][a]['by_t'])):
                    lo, hi = bt['t_range']
                    writer.writerow(['all', attr_name, lo, hi,
                                     bt['dist_imp_mean'], bt['dist_imp_std'],
                                     bt['acc_imp_mean'],  bt['acc_imp_std'], bt['n']])

    if all('ins_del' in r for r in all_results):
        with open(output_dir / 'aggregate_ins_del.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['group', 'metric', 'mean', 'std'])
            for group in ('insertion', 'deletion', 'timing'):
                keys = [k for k in all_results[0]['ins_del'][group]
                        if not isinstance(all_results[0]['ins_del'][group][k], list)]
                for k in keys:
                    vals = [r['ins_del'][group][k] for r in all_results]
                    writer.writerow([group, k, np.mean(vals), np.std(vals)])

        # ins/del by-rate-t breakdown, aggregated over runs
        with open(output_dir / 'aggregate_ins_del_by_t.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['group', 't_lo', 't_hi', 'metric', 'mean', 'std', 'n_total'])
            for group, metrics in (('insertion', ('accuracy', 'fp_nul_rate')),
                                    ('deletion', ('accuracy', 'mean_dist', 'wrongly_nul_rate', 'real_del_nul_rate'))):
                for bt in _aggregate_by_t(all_results,
                                          lambda r, g=group: r['ins_del'][g]['by_t']):
                    lo, hi = bt['t_range']
                    for m in metrics:
                        writer.writerow([group, lo, hi, m,
                                         bt[f'{m}_mean'], bt[f'{m}_std'], bt['n']])

        # TIMING breakdown tables aggregated over runs (mean±std of net seconds
        # per sequence, + phantom/lost means), binned by the corruption knobs.
        t0 = all_results[0]['ins_del']['timing']
        if 'by_insert_t' in t0:
            def _nms(vals):
                a = np.asarray(vals, dtype=float)
                if np.all(np.isnan(a)):
                    return float('nan'), float('nan')
                return float(np.nanmean(a)), float(np.nanstd(a))
            with open(output_dir / 'aggregate_timing_breakdown.csv', 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['breakdown', 'p_lo', 'p_hi', 's_lo', 's_hi',
                                 'net_mean', 'net_std', 'phantom_mean', 'lost_mean', 'n_total'])
                for gkey, gname in (('by_shift_prob_std', 'time_shift'),
                                    ('by_dur_prob_std', 'duration'),
                                    ('by_pitch_prob_std', 'pitch'),
                                    ('by_vel_prob_std', 'velocity')):
                    if gkey not in t0:
                        continue
                    grids = [r['ins_del']['timing'][gkey] for r in all_results]
                    n_p, n_s = len(grids[0]), len(grids[0][0])
                    for pi in range(n_p):
                        for si in range(n_s):
                            net_m, net_s = _nms([g[pi][si]['net_per_seq']     for g in grids])
                            ph_m, _      = _nms([g[pi][si]['phantom_per_seq'] for g in grids])
                            lo_m, _      = _nms([g[pi][si]['lost_per_seq']    for g in grids])
                            ntot = sum(g[pi][si]['n'] for g in grids)
                            plo, phi = grids[0][pi][si]['p_range']
                            slo, shi = grids[0][pi][si]['s_range']
                            writer.writerow([gname, plo, phi, slo, shi,
                                             net_m, net_s, ph_m, lo_m, ntot])
                for rkey, rname in (('by_insert_t', 'insertion_rate'),
                                    ('by_delete_t', 'deletion_rate')):
                    for bt in _aggregate_by_t(all_results,
                                              lambda r, k=rkey: r['ins_del']['timing'][k]):
                        lo, hi = bt['t_range']
                        writer.writerow([rname, lo, hi, '', '',
                                         bt['net_per_seq_mean'], bt['net_per_seq_std'],
                                         bt['phantom_per_seq_mean'], bt['lost_per_seq_mean'], bt['n']])

    print(f">> Saved aggregate results to {output_dir}")


def meanstd_wandb_images(all_results: list, ckpt_label: str) -> dict:
    """Build mean±std bar charts across runs and return {wandb_key: wandb.Image}.

    Error bars are ±1 std over the `len(all_results)` runs. Two charts per subset:
      - accuracy   : one grouped bar chart (shared 0-100% scale across attributes)
      - mean_dist  : one subplot per attribute, since the units/scales differ
                     (semitones / vel-units / seconds)
    Logged alongside the scalar agg/* metrics so wandb auto-renders a panel that
    shows both the mean (bar) and the spread (error bar). Returns {} if wandb or
    matplotlib is unavailable (the scalar mean/std are still logged either way).
    """
    if not _WANDB_AVAILABLE:
        return {}
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless: no display needed (cluster/CI safe)
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover - depends on env
        print(f">> matplotlib unavailable ({e}); skipping mean±std plots "
              f"(scalar agg/* mean & std still logged).")
        return {}

    attrs = ['pitch', 'velocity', 'duration', 'time_shift']
    units = {1: 'semitones', 2: 'vel units', 3: 'seconds', 4: 'seconds'}
    n = len(all_results)
    images = {}
    for subset in ('all', 'changed'):
        # ---- accuracy: single bar chart, shared 0-100% scale ----
        acc_m = [float(np.mean([r[subset][a]['accuracy'] for r in all_results])) * 100 for a in attrs]
        acc_s = [float(np.std ([r[subset][a]['accuracy'] for r in all_results])) * 100 for a in attrs]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(attrs, acc_m, yerr=acc_s, capsize=6, color='#4c72b0', edgecolor='black')
        ax.set_ylabel('exact accuracy (%)')
        ax.set_ylim(0, 100)
        ax.set_title(f'Accuracy  mean ± std over {n} runs\n{ckpt_label}  [{subset}]')
        for x, (m, s) in enumerate(zip(acc_m, acc_s)):
            ax.text(x, min(m + s + 1.5, 99), f'{m:.1f}±{s:.1f}', ha='center', va='bottom', fontsize=8)
        fig.tight_layout()
        images[f'agg/{subset}/accuracy_meanstd'] = wandb.Image(fig)
        plt.close(fig)

        # ---- mean_dist: per-attribute subplots (units/scales differ) ----
        fig, axes = plt.subplots(1, 4, figsize=(13, 4))
        for ax, cat_id in zip(axes, (1, 2, 3, 4)):
            a = attrs[cat_id - 1]
            m = float(np.mean([r[subset][a]['mean_dist'] for r in all_results]))
            s = float(np.std ([r[subset][a]['mean_dist'] for r in all_results]))
            ax.bar([a], [m], yerr=[s], capsize=6, color='#dd8452', edgecolor='black')
            ax.set_ylabel(units[cat_id])
            ax.set_title(f'{a}\n{m:.4f} ± {s:.4f}', fontsize=9)
        fig.suptitle(f'Mean semantic distance  mean ± std over {n} runs — {ckpt_label}  [{subset}]')
        fig.tight_layout()
        images[f'agg/{subset}/mean_dist_meanstd'] = wandb.Image(fig)
        plt.close(fig)
    return images


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DIT checkpoint on the test set."
    )
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to a saved .pt state-dict',
    )
    parser.add_argument(
        '--model_size', type=str, default='tiny',
        choices=list(model_lib.PRESETS.keys()),
        help='DIT preset size - must match the checkpoint (default: tiny)',
    )
    parser.add_argument(
        '--test_dir', type=str, default=str(_REPO_ROOT / 'data' / 'aria-packed' / 'test.npy'),
        help='Packed .npy test set, or a directory of .txt token files '
             '(default: <repo>/data/aria-packed/test.npy)',
    )
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument(
        '--corruptor', type=str, default=None,
        choices=list(_CORRUPTORS.keys()),
        help='Corruption method override. By default (unset) the corruptor is '
             'auto-detected from the checkpoint directory name '
             '(saved_models/<size>/<label>/...), so the test set is corrupted with '
             'the SAME forward process the model was trained on -- mirroring '
             'generate.py. Pass this only to force a specific method.',
    )
    parser.add_argument(
        '--corruptor_variant', type=str, default=None,
        help='Optional corruptor variant override (forwarded as variant=...); '
             'e.g. D1, D2 for GaussianCorruptionDenseBase. Only used alongside an '
             'explicit --corruptor; ignored when auto-detecting. Default: None.',
    )
    parser.add_argument(
        '--corruptor_sub_variant', type=str, default=None,
        help='Optional corruptor sub-variant override (forwarded as match=...); '
             'e.g. mask, uniform. Only used alongside an explicit --corruptor; '
             'ignored when auto-detecting. Default: None.',
    )
    parser.add_argument(
        '--no_augment', action='store_true', default=False,
        help='Disable eval-time data augmentation. By DEFAULT the eval re-applies '
             'the SAME training-time augmentation the checkpoint was trained with '
             '(parsed from its `augs=` filename tag, e.g. augs=pvt), applied to '
             'the clean batch before corruption -- so the metrics and confusion '
             'matrices span the full usable note range the model saw in training, '
             'not just the range present in the raw test set. Pass this to score '
             'the un-augmented test set instead.',
    )
    parser.add_argument(
        '--runs', type=int, default=10,
        help='Number of times to run evaluation (default: 1). '
             'Use >1 to get mean ± std across different random corruptions.',
    )
    parser.add_argument(
        '--seed', type=int, default=None,
        help='Optional fixed seed. If given, run i uses seed+i so results are '
             'reproducible. If omitted, corruption is random each run.',
    )
    parser.add_argument(
        '--no_wandb', action='store_true', default=False,
        help='Skip wandb logging (uses WANDB_PROJECT/WANDB_ENTITY in test.py). '
             'wandb logging is ON by default, matching EMD_compare.py.',
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help='Directory to save results (JSON, CSV, confusion matrices). '
             'Defaults to <repo>/eval_results/<checkpoint_stem>/.',
    )
    args = parser.parse_args()

    # Resolve the corruptor: explicit --corruptor override, else auto-detect from
    # the checkpoint directory name so the eval-time forward process matches the
    # one the model was trained on (the eval analogue of generate.py's kernel
    # auto-detection).
    corruption_label = Path(args.checkpoint).parent.name
    if args.corruptor is not None:
        corruptor             = _CORRUPTORS[args.corruptor]
        corruptor_variant     = args.corruptor_variant
        corruptor_sub_variant = args.corruptor_sub_variant
        print(f">> Corruptor (manual override): {corruptor.__name__}  "
              f"variant={corruptor_variant}  sub_variant={corruptor_sub_variant}")
    else:
        detected = _detect_corruptor(corruption_label)
        if detected is None:
            raise SystemExit(
                f">> Could not auto-detect a corruptor from checkpoint dir "
                f"'{corruption_label}'. Re-run with an explicit --corruptor "
                f"(one of {list(_CORRUPTORS)}).")
        corruptor, corruptor_variant, corruptor_sub_variant = detected
        print(f">> Corruptor (auto from '{corruption_label}'): {corruptor.__name__}  "
              f"variant={corruptor_variant}  sub_variant={corruptor_sub_variant}")

    # Data augmentation: by default re-apply the SAME training-time augmentation
    # the checkpoint was trained with (parsed from its `augs=` filename tag) so the
    # eval distribution / confusion matrices span the full usable note range; the
    # ranges use augment_batch's defaults, matching training. --no_augment forces
    # it off (score the raw, un-augmented test set).
    if args.no_augment:
        augment, augment_opts = False, None
        print(">> Data augmentation: OFF (--no_augment)")
    else:
        detected_aug = _detect_augment(Path(args.checkpoint).name)
        if detected_aug is None:
            augment, augment_opts = False, None
            print(">> Data augmentation: OFF (no 'augs=' tag found in checkpoint name)")
        else:
            augment, augment_opts = detected_aug
            if augment:
                on = [k for k, v in augment_opts.items() if v]
                print(f">> Data augmentation: ON  {on}  "
                      f"(matching training; pass --no_augment to disable)")
            else:
                print(">> Data augmentation: OFF (checkpoint trained with augs=none)")

    # Mistake-sim checkpoints embed their corruption hyper-parameters in the
    # filename (train.py's hyperparam_suffix); warn if the current file-level
    # constants differ, since the eval corruption would then not match training.
    if corruptor is mistake_sim_corruptors.MistakeSimCorruptionV1:
        mistake_sim_corruptors.check_hyperparams_match(Path(args.checkpoint).name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Device: {device}")
    if device.type == 'cuda':
        print(f">> GPU:    {torch.cuda.get_device_name(0)}")

    log = (not args.no_wandb) and _WANDB_AVAILABLE
    if (not args.no_wandb) and not _WANDB_AVAILABLE:
        print(">> wandb not installed — skipping logging. Run: pip install wandb")
    if log:
        # Match EMD_compare.py's run-name convention:
        #   EMD_<size>_<label(gen_dir)>_vs_<label(ref_dir)>
        # where _label joins a path's last two parts with '-'. Here the "gen"
        # side is the checkpoint -- its parent corruptor dir + filename stem,
        # which is exactly the label EMD builds for that model's generations
        # (model_generated/<size>/<corruptor>/<ckpt_stem>) -- and the "ref" side
        # is the test set. Only the prefix differs (eval_ instead of EMD_).
        ckpt_path = Path(args.checkpoint)
        gen_label = f"{ckpt_path.parent.name}-{ckpt_path.stem}"
        ref_label = "-".join(Path(args.test_dir).resolve().parts[-2:])
        run_name  = f"eval_{args.model_size}_{gen_label}_vs_{ref_label}"
        wandb.init(
            project = WANDB_PROJECT,
            entity  = WANDB_ENTITY,
            name    = run_name,
            config  = {
                "checkpoint":  args.checkpoint,
                "model_size":  args.model_size,
                "test_dir":    args.test_dir,
                "batch_size":  args.batch_size,
                "runs":        args.runs,
                "seed":        args.seed,
                "corruptor":             corruptor.__name__,
                "corruptor_variant":     corruptor_variant,
                "corruptor_sub_variant": corruptor_sub_variant,
                "corruptor_auto_detected": args.corruptor is None,
                "augment":               augment,
                "augment_opts":          augment_opts,
                **({"insertion_rate_cap": mistake_sim_corruptors.INSERTION_RATE_CAP,
                    "deletion_rate_cap":  mistake_sim_corruptors.DELETION_RATE_CAP,
                    "distribution_slope": mistake_sim_corruptors.DISTRIBUTION_SLOPE}
                   if corruptor is mistake_sim_corruptors.MistakeSimCorruptionV1
                   else {}),
            },
        )
        print(f">> wandb: {wandb.run.url}")

    # corrupt_dims comes from the resolved corruptor's declared width (see the
    # corruption_dimensions attribute on each corruptor). `replace` copies the
    # preset instead of mutating the shared entry. This must match the width
    # the checkpoint was trained with -- guaranteed when the corruptor is
    # auto-detected from the checkpoint directory.
    _cond_groups, _cond_global = corruptor.corruption_dimensions
    model_config = dataclasses.replace(model_lib.PRESETS[args.model_size],
                                       cond_groups=_cond_groups, cond_global=_cond_global)
    dit = model_lib.DIT(SimpleNamespace(model=model_config), tokenizer.VOCAB_SIZE)
    dit.load_state_dict(torch.load(args.checkpoint, map_location=device))
    dit = dit.to(device)
    ckpt_stem   = Path(args.checkpoint).stem
    output_root = (Path(args.output_dir) if args.output_dir
                   else _REPO_ROOT / 'eval_results' / ckpt_stem)
    print(f">> Loaded: {args.checkpoint}")
    print(f">> Test dir: {args.test_dir}")
    print(f">> Runs: {args.runs}  |  Seed: {'random each run' if args.seed is None else f'{args.seed}+i'}")
    print(f">> Output dir: {output_root}")

    all_results       = []
    all_conf_matrices = []
    for i in range(args.runs):
        if args.seed is not None:
            s = args.seed + i
            torch.manual_seed(s)
            np.random.seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)

        print(f"\n-- Run {i + 1}/{args.runs}" + (f"  (seed={args.seed + i})" if args.seed is not None else "") + " --")
        results, conf_matrices = evaluate(
            dit,
            args.test_dir,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            corruptor=corruptor,
            corruptor_variant=corruptor_variant,
            corruptor_sub_variant=corruptor_sub_variant,
            augment=augment,
            augment_opts=augment_opts,
        )
        all_results.append(results)
        all_conf_matrices.append(conf_matrices)
        # No per-run report: every run's numbers are saved to disk (and logged to
        # wandb) below, and the tables are printed ONCE at the end over all runs,
        # so the console holds a single aggregate report instead of one per run.
        run_dir = output_root / f'run_{i + 1}' if args.runs > 1 else output_root
        save_results(results, run_dir)

        if log:
            flat = {}
            for subset in ('all', 'changed'):
                for attr_name in ('pitch', 'velocity', 'duration', 'time_shift'):
                    s = results[subset][attr_name]
                    flat[f"runs/{subset}/{attr_name}/mean_dist"] = s['mean_dist']
                    flat[f"runs/{subset}/{attr_name}/accuracy"]  = s['accuracy']
            for attr_name in ('pitch', 'velocity', 'duration', 'time_shift'):
                u = results['unchanged'][attr_name]
                flat[f"runs/false_positive/{attr_name}/fp_rate"]   = u['fp_rate']
                flat[f"runs/false_positive/{attr_name}/mean_dist"] = u['mean_dist']
            if 'ins_del' in results:
                ins, dele, tim = (results['ins_del'][k] for k in ('insertion', 'deletion', 'timing'))
                flat["runs/ins_del/insertion/accuracy"]      = ins['accuracy']
                flat["runs/ins_del/deletion/accuracy"]       = dele['accuracy']
                flat["runs/ins_del/deletion/mean_dist"]      = dele['mean_dist']
                flat["runs/ins_del/deletion/wrongly_nul_rate"]  = dele['wrongly_nul_rate']
                flat["runs/ins_del/deletion/restored_rate"]  = dele['restored_rate']
                flat["runs/ins_del/deletion/real_del_nul_rate"] = dele['real_del_nul_rate']
                flat["runs/ins_del/timing/phantom_sec_per_seq"] = tim['phantom_sec_per_seq']
                flat["runs/ins_del/timing/lost_sec_per_seq"]    = tim['lost_sec_per_seq']
                flat["runs/ins_del/timing/net_sec_per_seq"]     = tim['net_sec_per_seq']
            wandb.log(flat, step=i + 1)

    # Single run-averaged confusion matrix per (subset, attribute) -- replaces
    # the old per-run matrices. Saved as .npy + .png; also logged to wandb.
    avg_conf = average_conf_matrices(all_conf_matrices)
    save_confusion_average(avg_conf, output_root / 'confusion_avg', len(all_conf_matrices))

    # The one and only report: the master print functions given the FULL run
    # list, so every table is the mean ± std across runs (a single run prints
    # plain values). Nothing is printed per run -- see the loop above.
    agg_tag = f"aggregate of {args.runs} runs" if args.runs > 1 else "1 run"
    print_reconstruction(all_results, agg_tag)
    print_corrupted(all_results, agg_tag)
    print_improvement(all_results, agg_tag)
    print_false_positive(all_results, agg_tag)
    if args.runs > 1:
        save_aggregate(all_results, output_root / 'aggregate')

    if log:
        agg = {}
        for subset in avg_conf:   # all / changed / all_corrupted / changed_corrupted
            for cat_id, (attr_name, _) in _ATTR.items():
                fig = confusion_figure(avg_conf[subset][cat_id], cat_id, attr_name,
                                       subset, caption=f"mean over {len(all_results)} run(s)")
                if fig is not None:
                    agg[f"agg/{subset}/{attr_name}/confusion_avg"] = wandb.Image(fig)
                    import matplotlib.pyplot as plt
                    plt.close(fig)
        if args.runs > 1:
            # predicted all/changed + corrupted-input 'all' baseline
            for subset in ('all', 'changed', 'all_corrupted'):
                for attr_name in ('pitch', 'velocity', 'duration', 'time_shift'):
                    dists = [r[subset][attr_name]['mean_dist'] for r in all_results]
                    accs  = [r[subset][attr_name]['accuracy']  for r in all_results]
                    agg[f"agg/{subset}/{attr_name}/mean_dist_mean"] = float(np.mean(dists))
                    agg[f"agg/{subset}/{attr_name}/mean_dist_std"]  = float(np.std(dists))
                    agg[f"agg/{subset}/{attr_name}/accuracy_mean"]  = float(np.mean(accs))
                    agg[f"agg/{subset}/{attr_name}/accuracy_std"]   = float(np.std(accs))
            # change: model - corrupted input, 'all' subset. distance change < 0
            # = better (error reduced); accuracy change > 0 = better.
            for attr_name in ('pitch', 'velocity', 'duration', 'time_shift'):
                d_imp = [r['all'][attr_name]['mean_dist'] - r['all_corrupted'][attr_name]['mean_dist']
                         for r in all_results]
                a_imp = [r['all'][attr_name]['accuracy'] - r['all_corrupted'][attr_name]['accuracy']
                         for r in all_results]
                agg[f"agg/improvement/all/{attr_name}/dist_mean"]     = float(np.mean(d_imp))
                agg[f"agg/improvement/all/{attr_name}/dist_std"]      = float(np.std(d_imp))
                agg[f"agg/improvement/all/{attr_name}/accuracy_mean"] = float(np.mean(a_imp))
                agg[f"agg/improvement/all/{attr_name}/accuracy_std"]  = float(np.std(a_imp))
            # false-positive change rate: already-correct tokens the model rewrote
            for attr_name in ('pitch', 'velocity', 'duration', 'time_shift'):
                fps   = [r['unchanged'][attr_name]['fp_rate']   for r in all_results]
                dists = [r['unchanged'][attr_name]['mean_dist'] for r in all_results]
                agg[f"agg/false_positive/{attr_name}/fp_rate_mean"]   = float(np.mean(fps))
                agg[f"agg/false_positive/{attr_name}/fp_rate_std"]    = float(np.std(fps))
                agg[f"agg/false_positive/{attr_name}/mean_dist_mean"] = float(np.mean(dists))
                agg[f"agg/false_positive/{attr_name}/mean_dist_std"]  = float(np.std(dists))
            if all('ins_del' in r for r in all_results):
                for group, key in (('insertion', 'accuracy'), ('insertion', 'fp_nul_rate'),
                                   ('deletion', 'accuracy'),
                                   ('deletion', 'mean_dist'), ('deletion', 'wrongly_nul_rate'),
                                   ('deletion', 'restored_rate'), ('deletion', 'real_del_nul_rate'),
                                   ('timing', 'net_sec_per_seq')):
                    vals = [r['ins_del'][group][key] for r in all_results]
                    agg[f"agg/ins_del/{group}/{key}_mean"] = float(np.mean(vals))
                    agg[f"agg/ins_del/{group}/{key}_std"]  = float(np.std(vals))
            # mean±std bar charts (error bars = ±1 std across runs) so wandb
            # renders a panel showing both the mean and the spread per attribute.
            agg.update(meanstd_wandb_images(all_results, ckpt_stem))
        # Log past the per-run steps (1..runs) so the step stays monotonic.
        wandb.log(agg, step=args.runs + 1)

    if log:
        wandb.finish()


if __name__ == '__main__':
    main()

