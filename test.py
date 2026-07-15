"""
Evaluation script for the Symbolic Music Diffusion model.

Loads a trained DIT checkpoint, runs it on the held-out test set, and
reports a semantic reconstruction quality metric that is aware of each
token attribute's numeric meaning:

  pitch / velocity  →  direct integer distance  (semitones / velocity units)
  duration / time_shift  →  distance in seconds  (via TIME_BINS lookup)

"""

import argparse
import csv
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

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
    # Mistake-sim: optional sub-variant (mask/uniform) H-matches the four
    # substitution kernels (dims 0-3); insertion/deletion rates are unaffected.
    if corruption_label.startswith("MistakeSimCorruptionV1"):
        sub = (corruption_label[len("MistakeSimCorruptionV1_"):]
               if corruption_label.startswith("MistakeSimCorruptionV1_") else None)
        return (mistake_sim_corruptors.MistakeSimCorruptionV1, None, sub)
    return None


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
) -> dict:
    """Run the model on the test set; return per-attribute metric dicts.

    For each attribute the returned dict contains:
        mean_dist  -  mean semantic distance over all evaluated tokens
        accuracy   -  fraction of tokens predicted exactly right
        n_tokens   -  total tokens evaluated
        by_t       -  list of dicts (one per t-bin) with mean_dist and n

    Metrics are computed separately for:
        'all'      -  every real (non-PAD) token
        'changed'  -  only positions the corruptor actually modified

    Note on masking corruption: the batch's prediction_mask is forwarded to the
    model, so unmasked positions are copied through (matching both training and
    the ancestral sampler). Their accuracy is therefore 100% by construction,
    and 'all' = mask_rate * changed_acc + (1 - mask_rate) * 1.0 -- the
    'changed' subset is the informative one for masking.
    """
    model.eval()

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
    )

    # category table – maps vocab id → category id
    id_categories = model_lib.build_category_table(tokenizer.VOCAB_SIZE).to(device)

    n_files = len(dataset)
    n_tbins = len(_T_EDGES) - 1
    print(f">> Dataset: {n_files} sequences  |  batch_size={batch_size}  |  batches={-(-n_files // batch_size)}")

    def _empty_acc():
        return {
            'sum_dist':  [0.0] * n_tbins,
            'sum_exact': [0]   * n_tbins,
            'n':         [0]   * n_tbins,
        }

    # accumulators keyed by (subset, cat_id)
    # subset ∈ {'all', 'changed'}
    acc = {
        subset: {cat_id: _empty_acc() for cat_id in _ATTR}
        for subset in ('all', 'changed')
    }

    # confusion matrices: for each (subset, cat_id), a 2D array where
    # conf[true_offset, pred_offset] counts how many times that pair occurred.
    conf_matrices = {
        subset: {
            cat_id: np.zeros((_CAT_SIZES[cat_id], _CAT_SIZES[cat_id]), dtype=np.int64)
            for cat_id in _ATTR
        }
        for subset in ('all', 'changed')
    }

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

        n_seqs_seen += x0.shape[0]
        print(f"\r>> Progress: {n_seqs_seen}/{n_files} sequences", end="", flush=True)

        # masks for the two evaluation subsets
        changed = (corrupt_ids != x0) & attn_mask
        subsets = {'all': attn_mask, 'changed': changed}

        for subset, base_mask in subsets.items():
            for cat_id in _ATTR:
                # per-attribute corruption level (0-indexed: cat 1→col 0, etc.)
                cat_t = t_vals[:, cat_id - 1]  # [B]

                # confusion matrix: accumulate (true_offset, pred_offset) pairs
                # across all t-bins for this subset+attribute
                pos_cat = base_mask & (categories == cat_id)
                if pos_cat.any():
                    sz       = _CAT_SIZES[cat_id]
                    start    = _CAT_STARTS[cat_id]
                    true_off = (x0[pos_cat]   - start).clamp(0, sz - 1).cpu().numpy()
                    pred_off = (preds[pos_cat] - start).clamp(0, sz - 1).cpu().numpy()
                    np.add.at(conf_matrices[subset][cat_id], (true_off, pred_off), 1)

                for bi in range(n_tbins):
                    lo, hi   = _T_EDGES[bi], _T_EDGES[bi + 1]
                    in_t_bin = (cat_t >= lo) & (cat_t < hi)              # [B]
                    pos      = base_mask & (categories == cat_id) & in_t_bin.unsqueeze(1)

                    if not pos.any():
                        continue

                    a = acc[subset][cat_id]
                    a['sum_dist'][bi]  += dist[pos].sum().item()
                    a['sum_exact'][bi] += exact[pos].sum().item()
                    a['n'][bi]         += pos.sum().item()

    print(f"\r>> Done. Evaluated {n_seqs_seen}/{n_files} sequences.          ")

    # Aggregate accumulators into clean result dicts
    results = {}
    for subset in ('all', 'changed'):
        results[subset] = {}
        for cat_id, (attr_name, _) in _ATTR.items():
            a       = acc[subset][cat_id]
            n_total = sum(a['n'])
            sd      = sum(a['sum_dist'])
            se      = sum(a['sum_exact'])

            by_t = []
            for bi in range(n_tbins):
                n = a['n'][bi]
                by_t.append({
                    't_range':  (_T_EDGES[bi], _T_EDGES[bi + 1]),
                    'mean_dist': a['sum_dist'][bi] / n if n > 0 else float('nan'),
                    'accuracy':  a['sum_exact'][bi] / n if n > 0 else float('nan'),
                    'n':         n,
                })

            results[subset][attr_name] = {
                'mean_dist': sd / n_total if n_total > 0 else float('nan'),
                'accuracy':  se / n_total if n_total > 0 else float('nan'),
                'n_tokens':  n_total,
                'by_t':      by_t,
            }

    return results, conf_matrices


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_results(results: dict, run_label: str = '') -> None:
    header = f"  SEMANTIC RECONSTRUCTION QUALITY{f'  [{run_label}]' if run_label else ''}"
    for subset in ('all', 'changed'):
        label = 'ALL real tokens' if subset == 'all' else 'CHANGED tokens only'
        print(f"\n{'=' * 64}")
        print(f"{header}  —  {label}")
        print(f"{'=' * 64}")
        for cat_id, (attr_name, units) in _ATTR.items():
            stats = results[subset][attr_name]
            print(f"\n  {attr_name.upper()}")
            print(f"    Tokens evaluated : {stats['n_tokens']:>10,}")
            print(f"    Mean distance    : {stats['mean_dist']:>10.4f}  {units}")
            print(f"    Exact accuracy   : {stats['accuracy'] * 100:>9.2f}%")
            print(f"    By corruption level (t):")
            for bt in stats['by_t']:
                lo, hi = bt['t_range']
                n      = bt['n']
                if n == 0:
                    continue
                print(
                    f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
                    f"mean_dist={bt['mean_dist']:.4f}  "
                    f"acc={bt['accuracy']*100:.1f}%  "
                    f"n={n:,}"
                )
    print(f"\n{'=' * 64}\n")


def print_aggregated(all_results: list) -> None:
    """Print mean ± std across multiple runs."""
    print(f"\n{'=' * 64}")
    print(f"  AGGREGATE RESULTS  ({len(all_results)} runs)")
    print(f"{'=' * 64}")
    for subset in ('all', 'changed'):
        label = 'ALL real tokens' if subset == 'all' else 'CHANGED tokens only'
        print(f"\n  [{label}]")
        for cat_id, (attr_name, units) in _ATTR.items():
            dists = [r[subset][attr_name]['mean_dist'] for r in all_results]
            accs  = [r[subset][attr_name]['accuracy']  for r in all_results]
            print(f"    {attr_name:<12}  "
                  f"mean_dist = {np.mean(dists):.4f} ± {np.std(dists):.4f}  {units}    "
                  f"accuracy = {np.mean(accs)*100:.2f} ± {np.std(accs)*100:.2f}%")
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


def save_results(results: dict, conf_matrices: dict, output_dir: Path) -> None:
    """Save one run's results to output_dir.

    Writes:
        results.json               — full nested metrics dict
        summary.csv                — flat table (one row per subset × attribute)
        by_t_summary.csv           — same metrics broken down by t-band
        confusion_<attr>_<subset>.npy  — raw confusion matrix per attribute/subset
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(_nan_to_none(results), f, indent=2)

    with open(output_dir / 'summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute', 'mean_dist', 'accuracy', 'n_tokens'])
        for subset in ('all', 'changed'):
            for _, (attr_name, _) in _ATTR.items():
                s = results[subset][attr_name]
                writer.writerow([subset, attr_name,
                                  s['mean_dist'], s['accuracy'], s['n_tokens']])

    with open(output_dir / 'by_t_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute', 't_lo', 't_hi', 'mean_dist', 'accuracy', 'n'])
        for subset in ('all', 'changed'):
            for _, (attr_name, _) in _ATTR.items():
                for bt in results[subset][attr_name]['by_t']:
                    lo, hi = bt['t_range']
                    writer.writerow([subset, attr_name, lo, hi,
                                     bt['mean_dist'], bt['accuracy'], bt['n']])

    for subset in ('all', 'changed'):
        for cat_id, (attr_name, _) in _ATTR.items():
            np.save(output_dir / f'confusion_{attr_name}_{subset}.npy',
                    conf_matrices[subset][cat_id])

    print(f">> Saved results to {output_dir}")


def save_aggregate(all_results: list, all_conf_matrices: list, output_dir: Path) -> None:
    """Save mean ± std summary and summed confusion matrices across all runs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'aggregate_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute',
                          'mean_dist_mean', 'mean_dist_std',
                          'accuracy_mean',  'accuracy_std'])
        for subset in ('all', 'changed'):
            for _, (attr_name, _) in _ATTR.items():
                dists = [r[subset][attr_name]['mean_dist'] for r in all_results]
                accs  = [r[subset][attr_name]['accuracy']  for r in all_results]
                writer.writerow([subset, attr_name,
                                  np.mean(dists), np.std(dists),
                                  np.mean(accs),  np.std(accs)])

    with open(output_dir / 'aggregate_by_t_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset', 'attribute', 't_lo', 't_hi',
                          'mean_dist_mean', 'mean_dist_std',
                          'accuracy_mean',  'accuracy_std', 'n_total'])
        for subset in ('all', 'changed'):
            for _, (attr_name, _) in _ATTR.items():
                n_bands = len(all_results[0][subset][attr_name]['by_t'])
                for bi in range(n_bands):
                    band0  = all_results[0][subset][attr_name]['by_t'][bi]
                    lo, hi = band0['t_range']
                    dists  = [r[subset][attr_name]['by_t'][bi]['mean_dist'] for r in all_results]
                    accs   = [r[subset][attr_name]['by_t'][bi]['accuracy']  for r in all_results]
                    n_tot  = sum(r[subset][attr_name]['by_t'][bi]['n'] for r in all_results)
                    writer.writerow([subset, attr_name, lo, hi,
                                     np.mean(dists), np.std(dists),
                                     np.mean(accs),  np.std(accs), n_tot])

    # Sum confusion matrices across all runs for a stable aggregate count matrix
    for subset in ('all', 'changed'):
        for cat_id, (attr_name, _) in _ATTR.items():
            summed = sum(cm[subset][cat_id] for cm in all_conf_matrices)
            np.save(output_dir / f'confusion_{attr_name}_{subset}.npy', summed)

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
        '--test_dir', type=str, default="./data/aria-packed/test.npy",
        help='Directory of test .txt token files (default: ./data/aria-packed/train.npy)',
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
             'Defaults to ./eval_results/<checkpoint_stem>/.',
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
            },
        )
        print(f">> wandb: {wandb.run.url}")

    # corrupt_dims comes from the resolved corruptor's declared width (see the
    # corruption_dimensions attribute on each corruptor). `replace` copies the
    # preset instead of mutating the shared entry. This must match the width
    # the checkpoint was trained with -- guaranteed when the corruptor is
    # auto-detected from the checkpoint directory.
    model_config = dataclasses.replace(model_lib.PRESETS[args.model_size],
                                       corrupt_dims=corruptor.corruption_dimensions)
    dit = model_lib.DIT(SimpleNamespace(model=model_config), tokenizer.VOCAB_SIZE)
    dit.load_state_dict(torch.load(args.checkpoint, map_location=device))
    dit = dit.to(device)
    ckpt_stem   = Path(args.checkpoint).stem
    output_root = Path(args.output_dir) if args.output_dir else Path('eval_results') / ckpt_stem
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
        )
        all_results.append(results)
        all_conf_matrices.append(conf_matrices)
        print_results(results, run_label=f"run {i + 1}/{args.runs}")

        run_dir = output_root / f'run_{i + 1}' if args.runs > 1 else output_root
        save_results(results, conf_matrices, run_dir)

        if log:
            flat = {}
            for subset in ('all', 'changed'):
                for attr_name in ('pitch', 'velocity', 'duration', 'time_shift'):
                    s = results[subset][attr_name]
                    flat[f"runs/{subset}/{attr_name}/mean_dist"] = s['mean_dist']
                    flat[f"runs/{subset}/{attr_name}/accuracy"]  = s['accuracy']
                for cat_id, (attr_name, _) in _ATTR.items():
                    cm  = conf_matrices[subset][cat_id]
                    # log1p + normalize so off-diagonal structure is visible
                    img = np.log1p(cm).astype(np.float32)
                    if img.max() > 0:
                        img /= img.max()
                    flat[f"runs/{subset}/{attr_name}/confusion"] = wandb.Image(
                        img, caption=f"{attr_name} {subset} run {i + 1}"
                    )
            wandb.log(flat, step=i + 1)

    if args.runs > 1:
        print_aggregated(all_results)
        save_aggregate(all_results, all_conf_matrices, output_root / 'aggregate')
        if log:
            agg = {}
            for subset in ('all', 'changed'):
                for attr_name in ('pitch', 'velocity', 'duration', 'time_shift'):
                    dists = [r[subset][attr_name]['mean_dist'] for r in all_results]
                    accs  = [r[subset][attr_name]['accuracy']  for r in all_results]
                    agg[f"agg/{subset}/{attr_name}/mean_dist_mean"] = float(np.mean(dists))
                    agg[f"agg/{subset}/{attr_name}/mean_dist_std"]  = float(np.std(dists))
                    agg[f"agg/{subset}/{attr_name}/accuracy_mean"]  = float(np.mean(accs))
                    agg[f"agg/{subset}/{attr_name}/accuracy_std"]   = float(np.std(accs))
                for cat_id, (attr_name, _) in _ATTR.items():
                    summed = sum(cm[subset][cat_id] for cm in all_conf_matrices)
                    img    = np.log1p(summed).astype(np.float32)
                    if img.max() > 0:
                        img /= img.max()
                    agg[f"agg/{subset}/{attr_name}/confusion"] = wandb.Image(
                        img, caption=f"{attr_name} {subset} aggregate ({len(all_results)} runs)"
                    )
            # mean±std bar charts (error bars = ±1 std across runs) so wandb
            # renders a panel showing both the mean and the spread per attribute.
            agg.update(meanstd_wandb_images(all_results, ckpt_stem))
            # Log past the per-run steps (1..runs) so the step stays monotonic.
            wandb.log(agg, step=args.runs + 1)

    if log:
        wandb.finish()


if __name__ == '__main__':
    main()

