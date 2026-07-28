"""
Ancestral-sampling evaluation for the Symbolic Music Diffusion model.

Like test.py, but instead of a single forward pass per corrupted sequence,
the model denoises each sequence with the ANCESTRAL sampler it uses at
inference time (predict x0 -> re-noise via its OWN forward kernel to the next
lower level -> repeat). The number of diffusion steps scales with how
corrupted the sample actually is:

    steps(sample) = round(max_steps * mean(t_vals))     (>= 1)

so a sample corrupted at average level 0.5 with --max_steps 50 gets 25 steps.
Each conditioning dimension anneals LINEARLY from its own sampled starting
level down to 0 over that sample's step count (t_d(i) = t_d0 * (1 - i/steps)),
and the final step's x0 prediction is the model's answer.

Mistake-sim specifics:
  * Between steps, the x0 prediction is passed through
    mistake_sim_corruptors.clean_insertions (timing-preserving), so notes the
    model flags <NUL> are removed BEFORE re-noising -- otherwise every
    re-noise would pile new insertions on top of the old ones, and the
    corruptor's clean-input contract (contiguous real-note tuples + PAD)
    would be violated.
  * Because cleaning removes notes and left-shifts the survivors, the final
    prediction is NOT positionally aligned with the corruptor's target
    anymore. Scoring therefore uses NOTE ALIGNMENT against the clean
    reference (the real -- non-<NUL> -- notes of `original_ids`, i.e. the
    original notes that survived into the corruption window): an
    edit-distance alignment on pitch sequences pairs up predicted and
    reference notes ('equal' + order-paired 'replace' opcodes); leftovers are
    MISSING notes (real notes the model lost) or SPURIOUS notes (inserted
    notes the model kept). Per-attribute accuracy/distance is computed over
    aligned pairs; the pitch confusion matrix books missing notes in the
    <NUL> column and spurious notes in the <NUL> row.
  * For every other kernel, re-noising is in-place, alignment is preserved,
    and the metrics/subsets are identical to test.py's (scored on the final
    prediction instead of the single-step one).

Outputs mirror test.py: per-run results.json/CSVs, a single run-AVERAGED
confusion matrix per attribute (.npy + .png with the NUL row/col drawn first
and visually separated), aggregate mean +- std across runs, and wandb logging.
"""

import argparse
import csv
import dataclasses
import difflib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import model as model_lib
import tokenizer
import dataloader
import mistake_sim_corruptors
import test as test_lib  # shared metric/plot/save helpers + corruptor detection

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

WANDB_PROJECT = test_lib.WANDB_PROJECT
WANDB_ENTITY  = test_lib.WANDB_ENTITY

_ATTR     = test_lib._ATTR
_T_EDGES  = test_lib._T_EDGES
_NUL_ID   = test_lib._NUL_ID
_MASK_IDS = list(tokenizer.MASK_IDs)

_PITCH_LO = tokenizer.PITCH_IDS_START + 1
_PITCH_HI = tokenizer.VELOCITY_IDS_START - 1


def _pick_tokens(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """x0 prediction from masked logits: greedy argmax (temperature 0, the
    default -- the resample analogue of test.py's argmax) or softmax sampling.
    Per-category MASK tokens are forbidden (x0 is always a real data token);
    <NUL> stays allowed -- predicting it is the mistake-sim deletion signal."""
    logits = logits.clone()
    logits[..., _MASK_IDS] = float('-inf')
    if temperature and temperature > 0:
        probs = torch.softmax(logits / temperature, dim=-1)
        B, S, V = probs.shape
        return torch.multinomial(probs.reshape(-1, V), 1).reshape(B, S)
    return logits.argmax(dim=-1)


def _t_bin(t: float) -> int:
    """Corruption level -> index into the _T_EDGES bins."""
    return int(np.clip(np.searchsorted(_T_EDGES, t, side='right') - 1,
                       0, len(_T_EDGES) - 2))


def _tok_values(tok: np.ndarray, cat_id: int) -> np.ndarray:
    """Full-vocab token ids -> semantic values (numpy; see test.ids_to_values)."""
    off = tok - test_lib._CAT_STARTS[cat_id]
    if cat_id in (3, 4):
        return tokenizer.TIME_BINS[np.clip(off, 0, len(tokenizer.TIME_BINS) - 1)]
    return off.astype(np.float64)


def _extract_notes(row: np.ndarray) -> np.ndarray:
    """[S] token row -> [n_notes, 4] array of the real-pitch note tuples
    (skips <NUL> insertion markers and the PAD tail)."""
    notes = row.reshape(-1, 4)
    keep = (notes[:, 0] >= _PITCH_LO) & (notes[:, 0] <= _PITCH_HI)
    return notes[keep]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_resample(
    model:       model_lib.DIT,
    test_dir:    str,
    device:      torch.device,
    batch_size:  int = 32,
    num_workers: int = 2,
    corruptor       = None,
    corruptor_variant     = None,
    corruptor_sub_variant = None,
    max_steps:   int = 50,
    temperature: float = 0.0,
):
    """Ancestral-sampling eval; returns (results, conf_matrices).

    In-place kernels: results/conf_matrices have test.py's exact structure
    ('all' / 'changed' subsets), so test.py's print/save helpers apply.

    Mistake-sim: results = {
        'aligned': {attr: {accuracy, mean_dist, n_tokens, by_t}},   # aligned note pairs
        'notes':   {n_ref, n_pred, aligned_rate, missing_rate, spurious_rate,
                    missing_by_t (binned on deletion-rate t),
                    spurious_by_t (binned on insertion-rate t)},
        'timing':  {ref_sec_per_seq, pred_sec_per_seq, net_sec_per_seq},
        'steps':   {mean_steps},
    } and conf_matrices has the subset 'aligned' (pitch: [129, 129], row/col 0
    = <NUL>: missing notes book into the NUL column, spurious notes into the
    NUL row).

    Every path also gets "before" matrices of the INITIAL corruption --
    (true, corrupted-input) pairs, for comparing against the model's "after"
    matrices: 'all_corrupted'/'changed_corrupted' twins on the positional
    path (same positions as 'all'/'changed', as in test.py), and a positional
    'corrupted' subset on the mistake-sim path (the initial corrupt batch is
    still note-aligned with the target; its NUL row = inserted notes' heard
    pitches, NUL column = deleted notes).
    """
    model.eval()
    is_mistake_sim = corruptor in (mistake_sim_corruptors.MistakeSimCorruptionV1, mistake_sim_corruptors.MistakeSimCorruptionV2)
    # insertion/deletion rate columns of t_val differ by version: V1 packs them at
    # dims 4/5 ([4 sub levels, insert, delete]); V2 at dims 8/9 ([4 probs, 4 stds,
    # insert, delete]). Bin the missing/spurious-note breakdowns on the right ones.
    ins_col, del_col = ((8, 9) if corruptor is mistake_sim_corruptors.MistakeSimCorruptionV2
                        else (4, 5))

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
        device=device,   # corrupt on the GPU, not CPU
    )
    # the corruptor is re-invoked directly for re-noising; rebuild the same
    # optional kwargs the dataloader forwards
    corr_kwargs = {}
    if corruptor_variant is not None:
        corr_kwargs['variant'] = corruptor_variant
    if corruptor_sub_variant is not None:
        corr_kwargs['match'] = corruptor_sub_variant

    id_categories = model_lib.build_category_table(tokenizer.VOCAB_SIZE).to(device)
    n_files = len(dataset)
    n_tbins = len(_T_EDGES) - 1
    print(f">> Dataset: {n_files} sequences  |  batch_size={batch_size}  "
          f"|  max_steps={max_steps}  |  temperature={temperature}")

    def _empty_acc():
        return {'sum_dist': [0.0] * n_tbins, 'n_dist': [0] * n_tbins,
                'sum_exact': [0] * n_tbins, 'n': [0] * n_tbins}

    if is_mistake_sim:
        subsets_keys = ('aligned', 'corrupted')
        al = {cat_id: _empty_acc() for cat_id in _ATTR}
        notes_acc = {
            'n_ref': 0, 'n_pred': 0, 'n_aligned': 0,
            'missing':      [0] * n_tbins, 'missing_ref':  [0] * n_tbins,
            'spurious':     [0] * n_tbins, 'spurious_ref': [0] * n_tbins,
            'ref_sec': 0.0, 'pred_sec': 0.0,
        }
    else:
        subsets_keys = ('all', 'changed', 'all_corrupted', 'changed_corrupted')
        acc = {s: {cat_id: _empty_acc() for cat_id in _ATTR}
               for s in ('all', 'changed')}

    conf_matrices = {
        s: {cat_id: np.zeros((test_lib._CONF_SIZES[cat_id],) * 2, dtype=np.int64)
            for cat_id in _ATTR}
        for s in subsets_keys
    }
    steps_sum, n_seqs_total = 0, 0

    n_seqs_seen = 0
    for batch in loader:
        x0        = batch['original_ids'].to(device)        # corruptor target (mistake-sim: <NUL> at insertions)
        cur       = batch['corrupt_ids'].to(device).clone() # evolving model input
        corrupt0  = batch['corrupt_ids'].to(device)         # initial corruption (for 'changed')
        attn0     = batch['attention_mask'].to(device)      # [B, S] float
        t0        = batch['t_vals'].to(device)              # [B, D]
        cur_pmask = batch['prediction_mask']
        if cur_pmask is not None:
            cur_pmask = cur_pmask.to(device).clone()
        B, S = x0.shape

        # per-sample step count from the sample's AVERAGE corruption level
        steps = (max_steps * t0.mean(dim=1)).round().long().clamp(min=1)   # [B]
        steps_sum += int(steps.sum())
        n_seqs_total += B

        # ---- ancestral loop: predict x0, re-noise to the next lower level ----
        final_pred = torch.zeros_like(x0)
        for i in range(int(steps.max())):
            rows = (steps > i).nonzero(as_tuple=True)[0]
            frac  = 1.0 - i / steps[rows].float()                          # [R]
            t_cur = t0[rows] * frac.unsqueeze(1)                           # [R, D]
            seq_r = cur[rows]
            # mistake-sim re-noising restructures rows (PAD tails move);
            # recompute attention from the current tokens. In-place kernels
            # keep the dataset's mask.
            attn_r = ((seq_r != tokenizer.PAD_ID).float()
                      if is_mistake_sim else attn0[rows])
            logits = model(indices=seq_r, sigma=t_cur, attention_mask=attn_r,
                           prediction_mask=(cur_pmask[rows] if cur_pmask is not None else None))
            x0_hat = _pick_tokens(logits, temperature)                     # [R, S]

            last = steps[rows] == (i + 1)
            if last.any():
                final_pred[rows[last]] = x0_hat[last]
            cont = rows[~last]
            if cont.numel() == 0:
                continue
            pred_c = x0_hat[~last]
            if is_mistake_sim:
                # strip the notes the model flagged <NUL> before re-noising so
                # insertions don't accumulate across steps (timing-preserving:
                # their time-shift folds into the previous real note)
                pred_c = mistake_sim_corruptors.clean_insertions(pred_c, preserve_timing=True)
            t_next = t0[cont] * (1.0 - (i + 1) / steps[cont].float()).unsqueeze(1)
            attn_c = (pred_c != tokenizer.PAD_ID).float()
            _, new_corrupt, new_pmask, _ = corruptor(pred_c, attn_c, t_val=t_next,
                                                     **corr_kwargs)
            cur[cont] = new_corrupt
            if cur_pmask is not None and new_pmask is not None:
                cur_pmask[cont] = new_pmask

        n_seqs_seen += B
        print(f"\r>> Progress: {n_seqs_seen}/{n_files} sequences", end="", flush=True)

        # ------------------------------------------------------------------
        # Scoring
        # ------------------------------------------------------------------
        if not is_mistake_sim:
            # positional, exactly like test.py, on the final prediction
            attn_mask  = attn0.bool()
            preds      = final_pred
            categories = id_categories[x0]
            dist  = (test_lib.ids_to_values(preds, categories)
                     - test_lib.ids_to_values(x0, categories)).abs()
            exact = preds == x0
            changed = (corrupt0 != x0) & attn_mask
            subsets = {'all': attn_mask, 'changed': changed}
            pred_not_nul = preds != _NUL_ID

            for subset, base_mask in subsets.items():
                for cat_id in _ATTR:
                    cat_t = t0[:, cat_id - 1]
                    pos_cat = base_mask & (categories == cat_id)
                    if pos_cat.any():
                        true_off = test_lib._conf_offsets(x0[pos_cat],    cat_id).cpu().numpy()
                        pred_off = test_lib._conf_offsets(preds[pos_cat], cat_id).cpu().numpy()
                        np.add.at(conf_matrices[subset][cat_id], (true_off, pred_off), 1)
                        # "before" twin: the INITIAL corrupted input against the
                        # same truth over the same positions (as in test.py)
                        corr_off = test_lib._conf_offsets(corrupt0[pos_cat], cat_id).cpu().numpy()
                        np.add.at(conf_matrices[f'{subset}_corrupted'][cat_id],
                                  (true_off, corr_off), 1)
                    for bi in range(n_tbins):
                        lo, hi = _T_EDGES[bi], _T_EDGES[bi + 1]
                        pos = pos_cat & ((cat_t >= lo) & (cat_t < hi)).unsqueeze(1)
                        if not pos.any():
                            continue
                        pos_d = pos & pred_not_nul
                        a = acc[subset][cat_id]
                        a['sum_dist'][bi]  += dist[pos_d].sum().item()
                        a['n_dist'][bi]    += pos_d.sum().item()
                        a['sum_exact'][bi] += exact[pos].sum().item()
                        a['n'][bi]         += pos.sum().item()
            continue

        # ---- mistake-sim: note-alignment scoring -------------------------
        # "before" matrices first: the INITIAL corrupt batch is still
        # note-aligned with the target, so (true, corrupted-input) pairs are
        # positional, exactly like test.py's *_corrupted matrices. Abstention
        # positions (prediction_mask == 0: inserted vel/dur, where corrupt is
        # a forced copy of the target) are dropped, matching test.py's 'all'.
        attn_b = attn0.bool()
        pmask0 = batch['prediction_mask']
        if pmask0 is not None:
            attn_b = attn_b & pmask0.to(device).bool()
        categories = id_categories[x0]
        for cat_id in _ATTR:
            pos_cat = attn_b & (categories == cat_id)
            if pos_cat.any():
                true_off = test_lib._conf_offsets(x0[pos_cat],       cat_id).cpu().numpy()
                corr_off = test_lib._conf_offsets(corrupt0[pos_cat], cat_id).cpu().numpy()
                np.add.at(conf_matrices['corrupted'][cat_id], (true_off, corr_off), 1)

        fp = mistake_sim_corruptors.clean_insertions(final_pred, preserve_timing=True)
        x0_np, fp_np = x0.cpu().numpy(), fp.cpu().numpy()
        t0_np = t0.cpu().numpy()
        for b in range(B):
            ref = _extract_notes(x0_np[b])   # surviving original notes (no <NUL>)
            hyp = _extract_notes(fp_np[b])   # model's cleaned final notes
            bi_ins, bi_del = _t_bin(t0_np[b, ins_col]), _t_bin(t0_np[b, del_col])

            sm = difflib.SequenceMatcher(None, ref[:, 0].tolist(), hyp[:, 0].tolist(),
                                         autojunk=False)
            ai, aj = [], []          # aligned (ref, hyp) note indices
            n_missing = n_spurious = 0
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == 'equal':
                    ai.extend(range(i1, i2)); aj.extend(range(j1, j2))
                elif tag == 'replace':
                    # order-pair the overlap as pitch-substitution pairs;
                    # leftovers are missing/spurious notes
                    m = min(i2 - i1, j2 - j1)
                    ai.extend(range(i1, i1 + m)); aj.extend(range(j1, j1 + m))
                    n_missing  += (i2 - i1) - m
                    n_spurious += (j2 - j1) - m
                elif tag == 'delete':
                    n_missing += i2 - i1
                elif tag == 'insert':
                    n_spurious += j2 - j1

            ai, aj = np.asarray(ai, dtype=np.int64), np.asarray(aj, dtype=np.int64)
            notes_acc['n_ref']     += len(ref)
            notes_acc['n_pred']    += len(hyp)
            notes_acc['n_aligned'] += len(ai)
            notes_acc['missing'][bi_del]       += n_missing
            notes_acc['missing_ref'][bi_del]   += len(ref)
            notes_acc['spurious'][bi_ins]      += n_spurious
            notes_acc['spurious_ref'][bi_ins]  += len(ref)
            if len(ref):
                notes_acc['ref_sec']  += _tok_values(ref[:, 3], 4).sum()
            if len(hyp):
                notes_acc['pred_sec'] += _tok_values(hyp[:, 3], 4).sum()

            # confusion: aligned pairs everywhere; pitch additionally books
            # missing notes in the NUL column and spurious notes in the NUL row
            for cat_id, col in ((1, 0), (2, 1), (3, 2), (4, 3)):
                cm = conf_matrices['aligned'][cat_id]
                shift = 1 if cat_id == 1 else 0   # pitch matrix: NUL at index 0
                if len(ai):
                    t_off = np.clip(ref[ai, col] - test_lib._CAT_STARTS[cat_id],
                                    0, test_lib._CAT_SIZES[cat_id] - 1) + shift
                    p_off = np.clip(hyp[aj, col] - test_lib._CAT_STARTS[cat_id],
                                    0, test_lib._CAT_SIZES[cat_id] - 1) + shift
                    np.add.at(cm, (t_off, p_off), 1)
            if len(ref):
                missing_mask = np.ones(len(ref), dtype=bool); missing_mask[ai] = False
                if missing_mask.any():
                    t_off = np.clip(ref[missing_mask, 0] - test_lib._CAT_STARTS[1], 0,
                                    test_lib._CAT_SIZES[1] - 1) + 1
                    np.add.at(conf_matrices['aligned'][1], (t_off, np.zeros_like(t_off)), 1)
            if len(hyp):
                spurious_mask = np.ones(len(hyp), dtype=bool); spurious_mask[aj] = False
                if spurious_mask.any():
                    p_off = np.clip(hyp[spurious_mask, 0] - test_lib._CAT_STARTS[1], 0,
                                    test_lib._CAT_SIZES[1] - 1) + 1
                    np.add.at(conf_matrices['aligned'][1], (np.zeros_like(p_off), p_off), 1)

            # per-attribute metrics over the aligned pairs, binned by that
            # attribute's substitution-level t
            if len(ai):
                for cat_id, col in ((1, 0), (2, 1), (3, 2), (4, 3)):
                    bi = _t_bin(t0_np[b, cat_id - 1])
                    tv = _tok_values(ref[ai, col], cat_id)
                    pv = _tok_values(hyp[aj, col], cat_id)
                    ex = ref[ai, col] == hyp[aj, col]
                    a = al[cat_id]
                    a['sum_dist'][bi]  += float(np.abs(pv - tv).sum())
                    a['n_dist'][bi]    += len(ai)
                    a['sum_exact'][bi] += int(ex.sum())
                    a['n'][bi]         += len(ai)

    print(f"\r>> Done. Evaluated {n_seqs_seen}/{n_files} sequences.          ")

    # ------------------------------------------------------------------
    # Aggregate accumulators
    # ------------------------------------------------------------------
    def _attr_results(a):
        n_total, nd_total = sum(a['n']), sum(a['n_dist'])
        by_t = []
        for bi in range(n_tbins):
            n, nd = a['n'][bi], a['n_dist'][bi]
            by_t.append({'t_range': (_T_EDGES[bi], _T_EDGES[bi + 1]),
                         'mean_dist': a['sum_dist'][bi] / nd if nd > 0 else float('nan'),
                         'accuracy':  a['sum_exact'][bi] / n if n > 0 else float('nan'),
                         'n': n})
        return {'mean_dist': sum(a['sum_dist']) / nd_total if nd_total > 0 else float('nan'),
                'accuracy':  sum(a['sum_exact']) / n_total if n_total > 0 else float('nan'),
                'n_tokens':  n_total, 'by_t': by_t}

    mean_steps = steps_sum / n_seqs_total if n_seqs_total else float('nan')
    if not is_mistake_sim:
        # metrics exist for 'all'/'changed' only; the *_corrupted keys are
        # confusion-matrix-only
        results = {s: {_ATTR[c][0]: _attr_results(acc[s][c]) for c in _ATTR}
                   for s in acc}
        results['steps'] = {'mean_steps': mean_steps}
        return results, conf_matrices

    n_ref, n_pred, n_alg = (notes_acc[k] for k in ('n_ref', 'n_pred', 'n_aligned'))
    missing_by_t, spurious_by_t = [], []
    for bi in range(n_tbins):
        t_range = (_T_EDGES[bi], _T_EDGES[bi + 1])
        nr = notes_acc['missing_ref'][bi]
        missing_by_t.append({'t_range': t_range,
                             'rate': notes_acc['missing'][bi] / nr if nr > 0 else float('nan'),
                             'n_missing': notes_acc['missing'][bi], 'n_ref': nr})
        nr = notes_acc['spurious_ref'][bi]
        spurious_by_t.append({'t_range': t_range,
                              'rate': notes_acc['spurious'][bi] / nr if nr > 0 else float('nan'),
                              'n_spurious': notes_acc['spurious'][bi], 'n_ref': nr})
    results = {
        'aligned': {_ATTR[c][0]: _attr_results(al[c]) for c in _ATTR},
        'notes': {
            'n_ref': n_ref, 'n_pred': n_pred, 'n_aligned': n_alg,
            'aligned_rate':  n_alg / n_ref if n_ref > 0 else float('nan'),
            'missing_rate':  (n_ref - n_alg) / n_ref if n_ref > 0 else float('nan'),
            'spurious_rate': (n_pred - n_alg) / n_ref if n_ref > 0 else float('nan'),
            'missing_by_t':  missing_by_t,
            'spurious_by_t': spurious_by_t,
        },
        'timing': {
            'ref_sec_per_seq':  notes_acc['ref_sec'] / n_seqs_total if n_seqs_total else float('nan'),
            'pred_sec_per_seq': notes_acc['pred_sec'] / n_seqs_total if n_seqs_total else float('nan'),
            'net_sec_per_seq':  (notes_acc['pred_sec'] - notes_acc['ref_sec']) / n_seqs_total
                                if n_seqs_total else float('nan'),
        },
        'steps': {'mean_steps': mean_steps},
    }
    return results, conf_matrices


# ---------------------------------------------------------------------------
# Printing / saving (mistake-sim alignment structure; in-place kernels reuse
# test.py's helpers)
# ---------------------------------------------------------------------------

def print_results_aligned(results: dict, run_label: str = '') -> None:
    header = f"  ANCESTRAL RECONSTRUCTION (note-aligned){f'  [{run_label}]' if run_label else ''}"
    notes, tim = results['notes'], results['timing']
    print(f"\n{'=' * 64}")
    print(header)
    print(f"{'=' * 64}")
    print(f"  mean steps/seq   : {results['steps']['mean_steps']:.1f}")
    print(f"\n  NOTE RECOVERY")
    print(f"    Reference notes  : {notes['n_ref']:>10,}")
    print(f"    Predicted notes  : {notes['n_pred']:>10,}")
    print(f"    Aligned          : {notes['aligned_rate'] * 100:>9.2f}%")
    print(f"    Missing rate     : {notes['missing_rate'] * 100:>9.2f}%  (real notes lost)")
    print(f"    Spurious rate    : {notes['spurious_rate'] * 100:>9.2f}%  (extra notes kept)")
    print(f"    Missing by deletion-rate t:")
    for bt in notes['missing_by_t']:
        lo, hi = bt['t_range']
        if bt['n_ref'] == 0:
            continue
        print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  rate={bt['rate']*100:.1f}%  n_ref={bt['n_ref']:,}")
    print(f"    Spurious by insertion-rate t:")
    for bt in notes['spurious_by_t']:
        lo, hi = bt['t_range']
        if bt['n_ref'] == 0:
            continue
        print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  rate={bt['rate']*100:.1f}%  n_ref={bt['n_ref']:,}")
    print(f"\n  TIMING")
    print(f"    Ref / pred total : {tim['ref_sec_per_seq']:.2f} / {tim['pred_sec_per_seq']:.2f}  s/seq")
    print(f"    Net change       : {tim['net_sec_per_seq']:>+10.4f}  s/seq  (+ = runs long)")
    print(f"\n  ALIGNED-PAIR ATTRIBUTES")
    for cat_id, (attr_name, units) in _ATTR.items():
        s = results['aligned'][attr_name]
        print(f"\n  {attr_name.upper()}")
        print(f"    Pairs evaluated  : {s['n_tokens']:>10,}")
        print(f"    Mean distance    : {s['mean_dist']:>10.4f}  {units}")
        print(f"    Exact accuracy   : {s['accuracy'] * 100:>9.2f}%")
        for bt in s['by_t']:
            lo, hi = bt['t_range']
            if bt['n'] == 0:
                continue
            print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  mean_dist={bt['mean_dist']:.4f}  "
                  f"acc={bt['accuracy']*100:.1f}%  n={bt['n']:,}")
    print(f"\n{'=' * 64}\n")


def save_results_aligned(results: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(test_lib._nan_to_none(results), f, indent=2)

    with open(output_dir / 'aligned_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['attribute', 'mean_dist', 'accuracy', 'n_pairs'])
        for _, (attr_name, _) in _ATTR.items():
            s = results['aligned'][attr_name]
            writer.writerow([attr_name, s['mean_dist'], s['accuracy'], s['n_tokens']])

    with open(output_dir / 'notes_timing_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group', 'metric', 'value'])
        for group in ('notes', 'timing', 'steps'):
            for k, v in results[group].items():
                if isinstance(v, list):
                    continue
                writer.writerow([group, k, v])
    print(f">> Saved results to {output_dir}")


_AGG_SCALARS = [  # (group, key) pairs aggregated across runs for mistake-sim
    ('notes', 'aligned_rate'), ('notes', 'missing_rate'), ('notes', 'spurious_rate'),
    ('timing', 'net_sec_per_seq'),
]


def print_aggregated_aligned(all_results: list) -> None:
    print(f"\n{'=' * 64}")
    print(f"  AGGREGATE RESULTS  ({len(all_results)} runs, note-aligned)")
    print(f"{'=' * 64}")
    for _, (attr_name, units) in _ATTR.items():
        dists = [r['aligned'][attr_name]['mean_dist'] for r in all_results]
        accs  = [r['aligned'][attr_name]['accuracy']  for r in all_results]
        print(f"    {attr_name:<12}  "
              f"mean_dist = {np.mean(dists):.4f} ± {np.std(dists):.4f}  {units}    "
              f"accuracy = {np.mean(accs)*100:.2f} ± {np.std(accs)*100:.2f}%")
    for group, key in _AGG_SCALARS:
        vals = [r[group][key] for r in all_results]
        print(f"    {group}/{key:<20}  {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    print(f"\n{'=' * 64}\n")


def save_aggregate_aligned(all_results: list, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'aggregate_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['attribute', 'mean_dist_mean', 'mean_dist_std',
                         'accuracy_mean', 'accuracy_std'])
        for _, (attr_name, _) in _ATTR.items():
            dists = [r['aligned'][attr_name]['mean_dist'] for r in all_results]
            accs  = [r['aligned'][attr_name]['accuracy']  for r in all_results]
            writer.writerow([attr_name, np.mean(dists), np.std(dists),
                             np.mean(accs), np.std(accs)])
    with open(output_dir / 'aggregate_notes_timing.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group', 'metric', 'mean', 'std'])
        for group, key in _AGG_SCALARS:
            vals = [r[group][key] for r in all_results]
            writer.writerow([group, key, np.mean(vals), np.std(vals)])
    print(f">> Saved aggregate results to {output_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DIT checkpoint with ancestral sampling."
    )
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to a saved .pt state-dict')
    parser.add_argument('--model_size', type=str, default='tiny',
                        choices=list(model_lib.PRESETS.keys()),
                        help='DIT preset size - must match the checkpoint (default: tiny)')
    parser.add_argument('--test_dir', type=str, default="./data/aria-packed/test.npy")
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--max_steps', type=int, default=50,
                        help='Diffusion steps for a FULLY corrupted sample; a sample at '
                             'average corruption x gets round(max_steps * x) steps (default: 50).')
    parser.add_argument('--temperature', type=float, default=0.0,
                        help='Softmax temperature for the per-step x0 prediction; '
                             '0 = greedy argmax (default, the analogue of test.py).')
    parser.add_argument('--corruptor', type=str, default=None,
                        choices=list(test_lib._CORRUPTORS.keys()),
                        help='Corruption method override; by default auto-detected from the '
                             'checkpoint directory name (see test.py).')
    parser.add_argument('--corruptor_variant',     type=str, default=None)
    parser.add_argument('--corruptor_sub_variant', type=str, default=None)
    parser.add_argument('--runs', type=int, default=10,
                        help='Number of eval runs (different random corruptions); '
                             'mean ± std reported across runs (default: 10).')
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional fixed seed; run i uses seed+i.')
    parser.add_argument('--no_wandb', action='store_true', default=False)
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Defaults to ./eval_results_resample/<checkpoint_stem>/.')
    args = parser.parse_args()

    corruption_label = Path(args.checkpoint).parent.name
    if args.corruptor is not None:
        corruptor             = test_lib._CORRUPTORS[args.corruptor]
        corruptor_variant     = args.corruptor_variant
        corruptor_sub_variant = args.corruptor_sub_variant
        print(f">> Corruptor (manual override): {corruptor.__name__}  "
              f"variant={corruptor_variant}  sub_variant={corruptor_sub_variant}")
    else:
        detected = test_lib._detect_corruptor(corruption_label)
        if detected is None:
            raise SystemExit(
                f">> Could not auto-detect a corruptor from checkpoint dir "
                f"'{corruption_label}'. Re-run with an explicit --corruptor "
                f"(one of {list(test_lib._CORRUPTORS)}).")
        corruptor, corruptor_variant, corruptor_sub_variant = detected
        print(f">> Corruptor (auto from '{corruption_label}'): {corruptor.__name__}  "
              f"variant={corruptor_variant}  sub_variant={corruptor_sub_variant}")
    is_mistake_sim = corruptor in (mistake_sim_corruptors.MistakeSimCorruptionV1, mistake_sim_corruptors.MistakeSimCorruptionV2)
    # warn if the checkpoint's embedded corruption hyper-parameters (filename
    # suffix from train.py) differ from the current file-level constants
    if is_mistake_sim:
        mistake_sim_corruptors.check_hyperparams_match(Path(args.checkpoint).name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Device: {device}")
    if device.type == 'cuda':
        print(f">> GPU:    {torch.cuda.get_device_name(0)}")

    log = (not args.no_wandb) and _WANDB_AVAILABLE
    if (not args.no_wandb) and not _WANDB_AVAILABLE:
        print(">> wandb not installed — skipping logging. Run: pip install wandb")
    if log:
        ckpt_path = Path(args.checkpoint)
        gen_label = f"{ckpt_path.parent.name}-{ckpt_path.stem}"
        ref_label = "-".join(Path(args.test_dir).resolve().parts[-2:])
        run_name  = f"reseval_{args.model_size}_{gen_label}_vs_{ref_label}"
        wandb.init(
            project=WANDB_PROJECT, entity=WANDB_ENTITY, name=run_name,
            config={
                "checkpoint": args.checkpoint, "model_size": args.model_size,
                "test_dir": args.test_dir, "batch_size": args.batch_size,
                "runs": args.runs, "seed": args.seed,
                "max_steps": args.max_steps, "temperature": args.temperature,
                "corruptor":             corruptor.__name__,
                "corruptor_variant":     corruptor_variant,
                "corruptor_sub_variant": corruptor_sub_variant,
                "corruptor_auto_detected": args.corruptor is None,
                **({"insertion_rate_cap": mistake_sim_corruptors.INSERTION_RATE_CAP,
                    "deletion_rate_cap":  mistake_sim_corruptors.DELETION_RATE_CAP,
                    "distribution_slope": mistake_sim_corruptors.DISTRIBUTION_SLOPE}
                   if is_mistake_sim else {}),
            },
        )
        print(f">> wandb: {wandb.run.url}")

    _cond_groups, _cond_global = corruptor.corruption_dimensions
    model_config = dataclasses.replace(model_lib.PRESETS[args.model_size],
                                       cond_groups=_cond_groups, cond_global=_cond_global)
    dit = model_lib.DIT(SimpleNamespace(model=model_config), tokenizer.VOCAB_SIZE)
    dit.load_state_dict(torch.load(args.checkpoint, map_location=device))
    dit = dit.to(device)
    ckpt_stem   = Path(args.checkpoint).stem
    output_root = (Path(args.output_dir) if args.output_dir
                   else Path('eval_results_resample') / ckpt_stem)
    print(f">> Loaded: {args.checkpoint}")
    print(f">> Output dir: {output_root}")

    all_results, all_conf_matrices = [], []
    for i in range(args.runs):
        if args.seed is not None:
            s = args.seed + i
            torch.manual_seed(s)
            np.random.seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)

        print(f"\n-- Run {i + 1}/{args.runs}"
              + (f"  (seed={args.seed + i})" if args.seed is not None else "") + " --")
        results, conf_matrices = evaluate_resample(
            dit, args.test_dir, device,
            batch_size=args.batch_size, num_workers=args.num_workers,
            corruptor=corruptor,
            corruptor_variant=corruptor_variant,
            corruptor_sub_variant=corruptor_sub_variant,
            max_steps=args.max_steps, temperature=args.temperature,
        )
        all_results.append(results)
        all_conf_matrices.append(conf_matrices)

        run_dir = output_root / f'run_{i + 1}' if args.runs > 1 else output_root
        if is_mistake_sim:
            print_results_aligned(results, run_label=f"run {i + 1}/{args.runs}")
            save_results_aligned(results, run_dir)
        else:
            test_lib.print_reconstruction([results], f"run {i + 1}/{args.runs}")
            test_lib.save_results(results, run_dir)

        if log:
            flat = {"runs/steps/mean_steps": results['steps']['mean_steps']}
            if is_mistake_sim:
                for _, (attr_name, _) in _ATTR.items():
                    s = results['aligned'][attr_name]
                    flat[f"runs/aligned/{attr_name}/mean_dist"] = s['mean_dist']
                    flat[f"runs/aligned/{attr_name}/accuracy"]  = s['accuracy']
                for group, key in _AGG_SCALARS:
                    flat[f"runs/{group}/{key}"] = results[group][key]
            else:
                for subset in ('all', 'changed'):
                    for _, (attr_name, _) in _ATTR.items():
                        s = results[subset][attr_name]
                        flat[f"runs/{subset}/{attr_name}/mean_dist"] = s['mean_dist']
                        flat[f"runs/{subset}/{attr_name}/accuracy"]  = s['accuracy']
            wandb.log(flat, step=i + 1)

    # single run-averaged confusion matrix per (subset, attribute)
    avg_conf = test_lib.average_conf_matrices(all_conf_matrices)
    test_lib.save_confusion_average(avg_conf, output_root / 'confusion_avg',
                                    len(all_conf_matrices))

    if args.runs > 1:
        if is_mistake_sim:
            print_aggregated_aligned(all_results)
            save_aggregate_aligned(all_results, output_root / 'aggregate')
        else:
            test_lib.print_reconstruction(all_results, f"aggregate of {args.runs} runs")
            test_lib.save_aggregate(all_results, output_root / 'aggregate')

    if log:
        agg = {}
        for subset in avg_conf:
            for cat_id, (attr_name, _) in _ATTR.items():
                fig = test_lib.confusion_figure(avg_conf[subset][cat_id], cat_id,
                                                attr_name, subset,
                                                caption=f"mean over {len(all_results)} run(s)")
                if fig is not None:
                    agg[f"agg/{subset}/{attr_name}/confusion_avg"] = wandb.Image(fig)
                    import matplotlib.pyplot as plt
                    plt.close(fig)
        if args.runs > 1:
            if is_mistake_sim:
                for _, (attr_name, _) in _ATTR.items():
                    dists = [r['aligned'][attr_name]['mean_dist'] for r in all_results]
                    accs  = [r['aligned'][attr_name]['accuracy']  for r in all_results]
                    agg[f"agg/aligned/{attr_name}/mean_dist_mean"] = float(np.mean(dists))
                    agg[f"agg/aligned/{attr_name}/mean_dist_std"]  = float(np.std(dists))
                    agg[f"agg/aligned/{attr_name}/accuracy_mean"]  = float(np.mean(accs))
                    agg[f"agg/aligned/{attr_name}/accuracy_std"]   = float(np.std(accs))
                for group, key in _AGG_SCALARS:
                    vals = [r[group][key] for r in all_results]
                    agg[f"agg/{group}/{key}_mean"] = float(np.mean(vals))
                    agg[f"agg/{group}/{key}_std"]  = float(np.std(vals))
            else:
                for subset in ('all', 'changed'):
                    for _, (attr_name, _) in _ATTR.items():
                        dists = [r[subset][attr_name]['mean_dist'] for r in all_results]
                        accs  = [r[subset][attr_name]['accuracy']  for r in all_results]
                        agg[f"agg/{subset}/{attr_name}/mean_dist_mean"] = float(np.mean(dists))
                        agg[f"agg/{subset}/{attr_name}/mean_dist_std"]  = float(np.std(dists))
                        agg[f"agg/{subset}/{attr_name}/accuracy_mean"]  = float(np.mean(accs))
                        agg[f"agg/{subset}/{attr_name}/accuracy_std"]   = float(np.std(accs))
        wandb.log(agg, step=args.runs + 1)

    if log:
        wandb.finish()


if __name__ == '__main__':
    main()
