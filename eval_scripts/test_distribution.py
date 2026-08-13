"""
Distributional evaluation for the Symbolic Music Diffusion model.

Where test.py scores a repair token-by-token against its own paired original and
test_musicality.py scores the per-sequence feature change, this script asks a
reference-free question: as a POPULATION, do the model's outputs look like real
playing? Three datasets are scored independently and compared to the first:

    reference     what real playing looks like (held-out clean data)
    raw inputs    what went into the model (a real/corrupted performance)
    model outputs what came out

and for every metric the report shows the REFERENCE value first, then how far
each of the other two sits from it:

    Δ = metric(dataset) − metric(reference)          0 = indistinguishable

The model column should sit closer to zero than the raw column; the "gap left"
column states that directly as |Δ model| / |Δ raw| (0 = the gap was closed,
1 = the model changed nothing, > 1 = it made the population worse).

Metrics
  perplexity   true per-token perplexity under the AR verifier LM from
               ./VerifierARModel. The verifier never saw the corruptor, so
               "repaired is more plausible than raw" is evidence that is NOT
               circular with the corruption process. Point --reference_dir at
               data the VERIFIER did not train on (it trains on
               data/textro/train): scoring its own training data would give an
               optimistically low reference perplexity and inflate every Δ.
  diversity    per-category token entropy (pitch / velocity / duration /
               time-shift) plus the mode-collapse diagnostics from
               EMD_compare.diversity_metrics -- perplexity alone rewards
               over-smoothing toward the mean, so it is never reported alone.
  musicality   the MGEval / MusPy feature suite from test_musicality.py, here as
               a per-dataset MEAN rather than a paired per-sequence error. One
               metric is renamed because it answers a different question without
               a paired original: test_musicality.py's Pitch-in-Scale Rate
               (measured against the paired original's key) becomes SCALE
               CONSISTENCY here (muspy.scale_consistency -- each piece against
               its own best-fitting scale). Levenshtein distance is not reported
               at all: it needs paired sequences, and test_musicality.py already
               covers it.

Two run modes
  1. THREE DATASETS (default, no corruption): pass --reference_dir, --raw_dir and
     --predicted_dir. Nothing is corrupted and the diffusion model is not run --
     the three populations are scored exactly as they sit on disk. One pass.
  2. CORRUPT (--reference_dir only): the reference set is corrupted with the
     checkpoint's own forward process to make the "raw inputs", and the model's
     single-step prediction makes the "model outputs". Aggregated over --runs
     runs (default 10) like the other test scripts.

Every sequence is REALIZED before scoring (<NUL> notes removed, their time
donated to the previous note) -- the AR verifier never saw a <NUL> token, so
scoring it unrealized would measure "contains a marker" instead of "sounds
implausible".

Requires the musicality backends: run ./install_musicality_deps.sh first.

    python test_distribution.py --verifier VerifierARModel/saved_models/<ARLM>.pt \
        --reference_dir data/aria-packed/test.npy \
        --raw_dir corrupted/ --predicted_dir predicted/

    python test_distribution.py --verifier <ARLM>.pt \
        --checkpoint saved_models/tiny/MistakeSimCorruptionV2/<ckpt>.pt \
        --reference_dir data/aria-packed/test.npy          # corrupt mode
"""

import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# This script lives in eval_scripts/; the modules it evaluates live in the repo
# root, and the AR verifier's model code in VerifierARModel/, so both go on
# sys.path first. `test` / `test_musicality` resolve to the siblings in this
# same directory (the script's own directory still precedes the repo root).
_REPO_ROOT    = Path(__file__).resolve().parent.parent
_VERIFIER_DIR = _REPO_ROOT / 'VerifierARModel'
for _p in (_REPO_ROOT, _VERIFIER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import model as model_lib
import tokenizer
import dataloader
import EMD_compare
import test as test_lib
import test_musicality as mus_lib

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

WANDB_PROJECT = test_lib.WANDB_PROJECT
WANDB_ENTITY  = test_lib.WANDB_ENTITY

# The three populations, in report order. 'reference' is the yardstick; the other
# two are reported only as their distance from it.
_DATASETS = ('reference', 'raw', 'model')
_DS_LABEL = {'reference': 'reference', 'raw': 'raw inputs', 'model': 'model outputs'}


# ---------------------------------------------------------------------------
# Metric table
# ---------------------------------------------------------------------------

# (section title, [(key, label, unit, print precision), ...])
_SECTIONS = [
    ("PERPLEXITY  (AR verifier — never saw the corruptor)", [
        ('ppl',  'Perplexity',        '',     4),
        ('nll',  'NLL per token',     'nats', 4),
    ]),
    ("DIVERSITY  (per-category token entropy + mode-collapse diagnostics)", [
        ('H_pitch',            'Entropy pitch',        'bits', 4),
        ('H_velocity',         'Entropy velocity',     'bits', 4),
        ('H_duration',         'Entropy duration',     'bits', 4),
        ('H_time_shift',       'Entropy time_shift',   'bits', 4),
        ('n_distinct_pitch',      'Distinct pitch ids',      'ids', 1),
        ('n_distinct_velocity',   'Distinct velocity ids',   'ids', 1),
        ('n_distinct_duration',   'Distinct duration ids',   'ids', 1),
        ('n_distinct_time_shift', 'Distinct time_shift ids', 'ids', 1),
        ('unique_frac',        'Unique sequences',     'frac', 4),
        ('pairwise_sim',       'Pairwise similarity',  'frac', 4),
        ('within_sample_uniq', 'Within-sample uniq',   'frac', 4),
        ('prefix_uniq_frac',   'Unique prefixes',      'frac', 4),
    ]),
    ("MUSICALITY  (MGEval / MusPy, per-dataset mean)", [
        # test_musicality.py's suite minus the paired-only Levenshtein, with
        # pitch-in-scale renamed: there it is measured against the PAIRED
        # original's key, here every piece is scored against its own best-fitting
        # scale (muspy.scale_consistency). Different question -> different name
        # and different key, so the two are never compared by accident.
        (('scale_consistency', 'Scale Consistency', 'fraction', prec)
         if k == 'scale_rate' else (k, lab, unit, prec))
        for k, lab, unit, prec, _grp in mus_lib._METRICS if k != 'levenshtein'
    ]),
]
_ALL_KEYS = [k for _title, rows in _SECTIONS for k, *_ in rows]


# ---------------------------------------------------------------------------
# AR verifier
# ---------------------------------------------------------------------------

def load_verifier(path: str, device: torch.device):
    """Load the ./VerifierARModel checkpoint (TransformerLM) for scoring.

    train.py saves {'model': state_dict, 'model_config': {...}}; a bare
    state_dict is also accepted and falls back to check_params.DEFAULTS. The
    vocab size must match the shared tokenizer -- a mismatch means the verifier
    was trained before a vocabulary change and its perplexities are meaningless.
    """
    from TransformerLM import TransformerLM
    from check_params import DEFAULTS

    ckpt  = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get('model', ckpt) if isinstance(ckpt, dict) else ckpt
    cfg   = {**DEFAULTS, **(ckpt.get('model_config', {}) if isinstance(ckpt, dict) else {})}
    if cfg['vocab_size'] != tokenizer.VOCAB_SIZE:
        raise SystemExit(
            f">> Verifier vocab_size {cfg['vocab_size']} != tokenizer.VOCAB_SIZE "
            f"{tokenizer.VOCAB_SIZE}: this verifier predates the current vocabulary, "
            f"retrain it (VerifierARModel/train.py) before scoring with it.")
    lm = TransformerLM(vocab_size=cfg['vocab_size'], dim=cfg['dim'],
                       depth=cfg['depth'], n_heads=cfg['n_heads'], max_len=cfg['max_len'])
    lm.load_state_dict(state)
    lm = lm.to(device).eval()
    epoch = ckpt.get('epoch', '?') if isinstance(ckpt, dict) else '?'
    print(f">> Verifier: {Path(path).name}  (epoch {epoch}, dim={cfg['dim']} "
          f"depth={cfg['depth']} heads={cfg['n_heads']})")
    return lm


@torch.no_grad()
def nll_sums(lm, seq: torch.Tensor) -> tuple:
    """Causal next-token NLL over one batch -> (summed nats, n scored tokens).

    Identical masking to VerifierARModel/train.py's lm_loss (PAD targets are
    excluded; PAD sits at the tail and never leaks in under causal attention),
    but summed instead of averaged so several batches compose into one corpus
    perplexity, exp(total nats / total tokens) -- a true perplexity, not the
    mean of per-batch perplexities.
    """
    attn = (seq != tokenizer.PAD_ID).float()
    inp, tgt, tgt_mask = seq[:, :-1], seq[:, 1:], attn[:, 1:]
    logits = lm(inp)
    B, S, V = logits.shape
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, V).float(), tgt.reshape(-1), reduction='none').reshape(B, S)
    return float((loss * tgt_mask).sum().item()), int(tgt_mask.sum().item())


# ---------------------------------------------------------------------------
# Per-dataset scoring
# ---------------------------------------------------------------------------

class DatasetScorer:
    """Accumulates every metric for ONE population, batch by batch.

    Fed REALIZED token grids ([B, S] LongTensor, <NUL> notes already removed).
    The same object serves both run modes: three independent scorers over three
    directories, or three scorers fed from the same corruption loop.
    """

    def __init__(self, name: str, lm, extractor, device, use_amp: bool):
        self.name      = name
        self.lm        = lm
        self.extractor = extractor
        self.device    = device
        self.use_amp   = use_amp
        self.nll_sum   = 0.0
        self.n_tok     = 0
        self.rows      = []                                  # PAD-stripped token arrays
        self.feat_sum  = {}
        self.feat_n    = {}
        self.n_seqs    = 0

    def add_batch(self, realized: torch.Tensor) -> None:
        """Score one realized batch (<NUL> notes already removed by
        mus_lib.realize -> clean_insertions(preserve_timing=True))."""
        with torch.amp.autocast(device_type=self.device.type,
                                dtype=torch.bfloat16, enabled=self.use_amp):
            s, n = nll_sums(self.lm, realized)
        self.nll_sum += s
        self.n_tok   += n

        for row in realized.cpu().numpy():
            self.n_seqs += 1
            self.rows.append(row[row != tokenizer.PAD_ID].astype(np.int32))
            # root=None: these populations are unpaired, so there is no original
            # key to score against and the extractor returns scale_consistency
            # (each piece against its own best-fitting scale) instead of
            # test_musicality.py's paired pitch-in-scale rate.
            feats = self.extractor.features(mus_lib.decode_notes(row), root=None)
            for k, v in feats.items():
                if not np.isnan(v):
                    self.feat_sum[k] = self.feat_sum.get(k, 0.0) + v
                    self.feat_n[k]   = self.feat_n.get(k, 0) + 1

    def finish(self) -> dict:
        """-> {metric_key: value} for this population (NaN where undefined)."""
        nll = self.nll_sum / self.n_tok if self.n_tok else float('nan')
        out = {'nll': nll, 'ppl': float(np.exp(nll)) if self.n_tok else float('nan')}
        # Diversity comes from EMD_compare so this script, EMD_compare.py and any
        # future report all share one definition of entropy / collapse.
        if self.rows:
            out.update({k: v for k, v in EMD_compare.diversity_metrics(self.rows).items()
                        if k in _ALL_KEYS})
        else:
            out.update({k: float('nan') for k in _ALL_KEYS})
        for k, n in self.feat_n.items():
            out[k] = self.feat_sum[k] / n if n else float('nan')
        # Any metric this population never produced (an empty set, or a feature
        # undefined for every sequence) still gets a slot, so the report can line
        # the three populations up row by row.
        for k in _ALL_KEYS:
            out.setdefault(k, float('nan'))
        out['n_seqs'] = self.n_seqs
        out['n_tokens'] = self.n_tok
        return out


def _subset(dataset, max_seqs: int, seed: int):
    """A fixed random subset of a dataset (0/None = keep everything). Fixed so
    every run of the corrupt mode scores the SAME sequences and only the
    corruption draw varies."""
    n = len(dataset)
    if not max_seqs or max_seqs >= n:
        return dataset, n
    idx = np.random.default_rng(seed).choice(n, max_seqs, replace=False)
    return torch.utils.data.Subset(dataset, sorted(idx.tolist())), n


# ---------------------------------------------------------------------------
# Run mode 1: three datasets on disk, no corruption
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_unpaired(dirs: dict, lm, extractor, device, *, batch_size, num_workers,
                      max_seqs, subset_seed, use_amp) -> dict:
    """Score three independent populations exactly as they sit on disk.

    No corruptor and no diffusion model are involved -- this is the default mode,
    for real inputs and real model outputs. The three sets need not be paired or
    even the same size; every metric here is a property of a population.
    """
    results = {}
    for ds in _DATASETS:
        dataset, n_all = _subset(dataloader.SymbolicMusicDataset(dirs[ds]), max_seqs, subset_seed)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
            pin_memory=(device.type == 'cuda'))
        scorer = DatasetScorer(ds, lm, extractor, device, use_amp)
        print(f">> {_DS_LABEL[ds]:<14} {len(dataset)}/{n_all} sequences from {dirs[ds]}")
        seen = 0
        for batch in loader:
            ids = batch['input_ids'].to(device)
            scorer.add_batch(mus_lib.realize(ids))
            seen += ids.shape[0]
            print(f"\r>> Progress: {seen}/{len(dataset)} sequences", end="", flush=True)
        print(f"\r>> Done: {_DS_LABEL[ds]} ({seen} sequences).            ")
        results[ds] = scorer.finish()
    return {'datasets': results, 'paired': False}


# ---------------------------------------------------------------------------
# Run mode 2: corrupt the reference set, then repair it
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_corrupt(reference_dir, dit, lm, extractor, device, *,
                     batch_size, num_workers, corruptor, corruptor_variant,
                     corruptor_sub_variant, augment, augment_opts,
                     max_seqs, subset_seed, use_amp) -> dict:
    """Build the raw and model-output populations from the reference set.

    reference = the corruptor's target x0, raw = its corrupted input, model =
    the single-step argmax prediction -- the same three tensors test.py scores
    per token, here scored as three populations. The sets happen to be paired in
    this mode, but nothing here uses that: every metric is a property of a
    population, and the paired view is test.py / test_musicality.py's job.
    """
    dit.eval()
    dataset, n_all = _subset(dataloader.SymbolicMusicDataset(reference_dir), max_seqs, subset_seed)
    loader = dataloader.SymbolicMusicDataloader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        drop_last=False, pin_memory=(device.type == 'cuda'),
        corruptor=corruptor, corruptor_variant=corruptor_variant,
        corruptor_sub_variant=corruptor_sub_variant,
        augment=augment, augment_opts=augment_opts, device=device)
    print(f">> Dataset: {len(dataset)}/{n_all} sequences  |  batch_size={batch_size}")

    scorers = {ds: DatasetScorer(ds, lm, extractor, device, use_amp) for ds in _DATASETS}
    seen    = 0

    for batch in loader:
        x0          = batch['original_ids'].to(device)
        corrupt_ids = batch['corrupt_ids'].to(device)
        pred_mask   = batch['prediction_mask']
        if pred_mask is not None:
            pred_mask = pred_mask.to(device)
        logits = dit(indices=corrupt_ids, sigma=batch['t_vals'].to(device),
                     attention_mask=batch['attention_mask'].to(device),
                     prediction_mask=pred_mask)
        preds = logits.argmax(dim=-1)

        # All three go through the SAME realization as every other script in the
        # repo: mus_lib.realize -> clean_insertions(preserve_timing=True).
        for ds, t in (('reference', x0), ('raw', corrupt_ids), ('model', preds)):
            scorers[ds].add_batch(mus_lib.realize(t))

        seen += x0.shape[0]
        print(f"\r>> Progress: {seen}/{len(dataset)} sequences", end="", flush=True)
    print(f"\r>> Done. Evaluated {seen}/{len(dataset)} sequences.          ")

    return {'datasets': {ds: scorers[ds].finish() for ds in _DATASETS}, 'paired': True}


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _vals(all_runs, ds, key):
    return np.array([r['datasets'][ds][key] for r in all_runs], dtype=float)


def _gap_left(raw_delta, model_delta) -> float:
    """|Δ model| / |Δ raw| -- how much of the raw population's distance from the
    reference survived the repair. NaN when there was no real gap to close.

    A metric the corruption barely moves has |Δ raw| ≈ 0, and the ratio then
    explodes on noise: average pitch under a symmetric substitution kernel, for
    instance, drifts by less than its own run-to-run spread, so a model that
    nudges it by half a semitone would score a meaningless "14x worse". The
    guard is exactly that comparison -- the raw gap must exceed its own spread
    across runs to be worth taking a ratio of. Callers print 'n/s' for NaN here.
    """
    raw = np.asarray(raw_delta, dtype=float)
    mod = np.asarray(model_delta, dtype=float)
    if np.all(np.isnan(raw)) or np.all(np.isnan(mod)):
        return float('nan')
    m_raw, s_raw = float(np.nanmean(raw)), float(np.nanstd(raw))
    if abs(m_raw) <= max(s_raw, 1e-12):
        return float('nan')
    return abs(float(np.nanmean(mod))) / abs(m_raw)


def _fmt(vals, prec, plus=False, width=None, compact=False):
    """mean (single run) or mean ± std (several), '-' when every run is NaN.
    compact drops the spaces around ± so three populations fit on one line."""
    arr = np.asarray(vals, dtype=float)
    if np.all(np.isnan(arr)):
        s = '-'
    else:
        m, sd = float(np.nanmean(arr)), float(np.nanstd(arr))
        sign = '+' if plus else ''
        sep  = '±' if compact else ' ± '
        s = f"{m:{sign}.{prec}f}" if arr.size <= 1 else f"{m:{sign}.{prec}f}{sep}{sd:.{prec}f}"
    return s.rjust(width) if width else s


def print_distribution(all_runs, label='') -> None:
    """The report: every metric's REFERENCE value first, then the two Δs.

    Printed once (a single-run list shows plain values, several runs mean ± std),
    matching test.py / test_musicality.py.

    The Δ section is where the question gets answered: Δ raw is how far the input
    population sits from real playing, Δ model how far the output population
    does, and 'gap left' = |Δ model| / |Δ raw| how much of that distance survived
    the repair (0 = closed, 1 = untouched, > 1 = pushed further away). Δ is
    computed per run and then averaged, so its ± is the run-to-run spread.
    """
    n = len(all_runs)
    n_seq = {ds: sum(r['datasets'][ds]['n_seqs'] for r in all_runs) for ds in _DATASETS}

    print(f"\n{'=' * 88}")
    print(f"  DISTRIBUTION EVAL — REFERENCE VALUES{f'  [{label}]' if label else ''}")
    print(f"  metrics on the reference population (the yardstick the other two are measured against)")
    print(f"  sequences: reference {n_seq['reference']:,} | raw {n_seq['raw']:,} | model {n_seq['model']:,}"
          f"  over {n} run(s)")
    print(f"{'=' * 88}")
    for title, rows in _SECTIONS:
        print(f"\n  {title}")
        for key, mlabel, unit, prec in rows:
            v = _vals(all_runs, 'reference', key)
            if np.all(np.isnan(v)):
                continue
            print(f"    {mlabel:<26}: {_fmt(v, prec):>22}  {unit}")

    print(f"\n{'=' * 88}")
    print(f"  Δ FROM REFERENCE  (dataset − reference; 0 = matches the reference population)")
    print(f"  gap left = |Δ model| / |Δ raw|:  0 = gap closed,  1 = unchanged,  >1 = worse")
    print(f"  'n/s' = the raw gap is smaller than its own run-to-run spread: no gap to close")
    print(f"{'=' * 88}")
    print(f"    {'metric':<26}{'Δ raw inputs':>22}{'Δ model outputs':>22}{'gap left':>12}")
    for title, rows in _SECTIONS:
        print(f"\n  {title}")
        for key, mlabel, unit, prec in rows:
            ref = _vals(all_runs, 'reference', key)
            raw = _vals(all_runs, 'raw',   key) - ref
            mod = _vals(all_runs, 'model', key) - ref
            if np.all(np.isnan(raw)) and np.all(np.isnan(mod)):
                print(f"    {mlabel:<26}{'-':>22}{'-':>22}{'-':>12}")
                continue
            gap = _gap_left(raw, mod)
            gap_s = 'n/s' if np.isnan(gap) else f"{gap:.2f}"
            print(f"    {mlabel:<26}{_fmt(raw, prec, plus=True, width=22)}"
                  f"{_fmt(mod, prec, plus=True, width=22)}{gap_s:>12}")
    print(f"\n{'=' * 88}\n")


def print_final_aggregate(all_runs, label='') -> None:
    """FINAL AGGREGATE RESULTS: every metric on one line, all three populations
    side by side, pooled over runs (± is the run-to-run spread).

    The two sections above split each metric in half -- the reference value in
    one, the two Δs in the other -- which is the right framing for judging a
    repair but means the aggregate perplexity of the raw and model populations
    never appears as a plain number. This table is that: reference, raw and
    model absolutes together, with the gap-left ratio, so the summary numbers
    are readable at a glance. Δ (shown above) is simply column − reference.

    Same numbers as distribution_summary.csv, which additionally carries the
    per-population standard deviations as separate fields.
    """
    n = len(all_runs)
    print(f"\n{'=' * 88}")
    print(f"  FINAL AGGREGATE RESULTS{f'  [{label}]' if label else ''}")
    print(f"  every metric, all three populations, pooled over {n} run(s)")
    print(f"  gap left = |Δ model| / |Δ raw|   ('n/s' = the raw gap is noise; see the Δ section)")
    print(f"{'=' * 88}")
    print(f"    {'metric':<24}{'reference':>17}{'raw inputs':>17}{'model outputs':>17}{'gap left':>9}")
    for title, rows in _SECTIONS:
        print(f"\n  {title.split('  ')[0]}")
        for key, mlabel, unit, prec in rows:
            ref = _vals(all_runs, 'reference', key)
            raw = _vals(all_runs, 'raw',   key)
            mod = _vals(all_runs, 'model', key)
            if np.all(np.isnan(ref)) and np.all(np.isnan(raw)) and np.all(np.isnan(mod)):
                continue
            gap   = _gap_left(raw - ref, mod - ref)
            gap_s = 'n/s' if np.isnan(gap) else f"{gap:.2f}"
            print(f"    {mlabel:<24}"
                  f"{_fmt(ref, prec, width=17, compact=True)}"
                  f"{_fmt(raw, prec, width=17, compact=True)}"
                  f"{_fmt(mod, prec, width=17, compact=True)}{gap_s:>9}")
    print(f"\n{'=' * 88}\n")


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_distribution(all_runs, output_dir: Path) -> None:
    """results.json (every run, every dataset) + distribution_summary.csv (one
    row per metric: the three absolute values and the two Δs, mean ± std)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(test_lib._nan_to_none(all_runs), f, indent=2)

    with open(output_dir / 'distribution_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['section', 'metric', 'unit',
                    'reference_mean', 'reference_std',
                    'raw_mean', 'raw_std', 'model_mean', 'model_std',
                    'delta_raw_mean', 'delta_raw_std',
                    'delta_model_mean', 'delta_model_std', 'gap_left'])
        for title, rows in _SECTIONS:
            for key, _lab, unit, _prec in rows:
                ref = _vals(all_runs, 'reference', key)
                rw  = _vals(all_runs, 'raw',   key)
                md  = _vals(all_runs, 'model', key)
                d_r, d_m = rw - ref, md - ref
                def ms(a):
                    a = np.asarray(a, dtype=float)
                    if np.all(np.isnan(a)):
                        return float('nan'), float('nan')
                    return float(np.nanmean(a)), float(np.nanstd(a))
                (rm, rs), (wm, ws), (mm, msd) = ms(ref), ms(rw), ms(md)
                (drm, drs), (dmm, dms) = ms(d_r), ms(d_m)
                w.writerow([title.split('  ')[0], key, unit, rm, rs, wm, ws, mm, msd,
                            drm, drs, dmm, dms, _gap_left(d_r, d_m)])
    print(f">> Saved distribution results to {output_dir}")


# ---------------------------------------------------------------------------
# wandb
# ---------------------------------------------------------------------------

def wandb_scalars(run: dict, prefix: str) -> dict:
    """One run's flat scalars: each dataset's absolute value plus the two Δs."""
    flat = {}
    ds_res = run['datasets']
    for key in _ALL_KEYS:
        ref = ds_res['reference'][key]
        for ds in _DATASETS:
            flat[f"{prefix}/{ds}/{key}"] = ds_res[ds][key]
        for ds in ('raw', 'model'):
            flat[f"{prefix}/delta_{ds}/{key}"] = ds_res[ds][key] - ref
    return flat


def gap_wandb_image(all_runs, run_label: str) -> dict:
    """'Gap left' bar chart -> {wandb_key: wandb.Image}.

    One unit-free bar per metric: |Δ model| / |Δ raw|, so metrics with wildly
    different units (bits, perplexity, semitones, seconds) share one axis. Below
    the 1.0 line the repair moved the population toward the reference; above it,
    away. Returns {} if wandb or matplotlib is unavailable.
    """
    if not _WANDB_AVAILABLE:
        return {}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover - depends on env
        print(f">> matplotlib unavailable ({e}); skipping the gap-left chart.")
        return {}

    labels, gaps = [], []
    for _title, rows in _SECTIONS:
        for key, mlabel, _unit, _prec in rows:
            ref = _vals(all_runs, 'reference', key)
            gap = _gap_left(_vals(all_runs, 'raw', key) - ref,
                            _vals(all_runs, 'model', key) - ref)
            if np.isnan(gap):     # no real gap to close -- a bar here is noise
                continue
            labels.append(mlabel)
            gaps.append(gap)
    if not labels:
        return {}

    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(labels) + 4), 5))
    ax.bar(labels, gaps, color=['#4c72b0' if g <= 1 else '#c44e52' for g in gaps],
           edgecolor='black')
    ax.axhline(1.0, color='black', linewidth=0.8, linestyle='--')
    ax.set_ylabel('|Δ model| / |Δ raw|')
    ax.set_title(f'Gap to the reference population left after repair — {run_label}\n'
                 f'(below the dashed line = moved toward the reference)')
    ax.tick_params(axis='x', labelrotation=75)
    fig.tight_layout()
    images = {'agg/distribution/gap_left': wandb.Image(fig)}
    plt.close(fig)
    return images


def wandb_metric_table(all_runs):
    """The whole printed report as one browsable wandb.Table."""
    if not _WANDB_AVAILABLE:
        return None
    table = wandb.Table(columns=['section', 'metric', 'unit', 'reference',
                                 'delta_raw', 'delta_model', 'gap_left'])
    for title, rows in _SECTIONS:
        for key, mlabel, unit, _prec in rows:
            ref = _vals(all_runs, 'reference', key)
            dr  = _vals(all_runs, 'raw',   key) - ref
            dm  = _vals(all_runs, 'model', key) - ref
            if np.all(np.isnan(ref)) and np.all(np.isnan(dr)):
                continue
            m_ref = None if np.all(np.isnan(ref)) else float(np.nanmean(ref))
            m_dr  = None if np.all(np.isnan(dr))  else float(np.nanmean(dr))
            m_dm  = None if np.all(np.isnan(dm))  else float(np.nanmean(dm))
            gap   = _gap_left(dr, dm)
            table.add_data(title.split('  ')[0], mlabel, unit, m_ref, m_dr, m_dm,
                           None if np.isnan(gap) else gap)
    return table


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _label(path) -> str:
    """A path's last two parts joined with '-', matching test.py / EMD_compare."""
    return "-".join(Path(path).resolve().parts[-2:])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Distributional evaluation: how close the raw inputs and the "
                    "model outputs sit to a reference population, under the AR "
                    "verifier's perplexity, token-entropy diversity and the "
                    "MGEval/MusPy feature suite.")
    parser.add_argument('--verifier', type=str, required=True,
                        help='Path to the AR verifier checkpoint (VerifierARModel/train.py)')
    parser.add_argument('--reference_dir', type=str, required=True,
                        help='Reference population: a packed .npy or a folder of .txt files')
    parser.add_argument('--raw_dir', type=str, default=None,
                        help='Raw-input population. Omit (together with --predicted_dir) '
                             'to run in corrupt mode instead.')
    parser.add_argument('--predicted_dir', type=str, default=None,
                        help='Model-output population.')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Diffusion checkpoint. Required in corrupt mode; unused when '
                             'all three directories are given.')
    parser.add_argument('--model_size', type=str, default='tiny',
                        choices=list(model_lib.PRESETS.keys()),
                        help='DIT preset size - must match the checkpoint (default: tiny)')
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--corruptor', type=str, default=None,
                        choices=list(test_lib._CORRUPTORS.keys()),
                        help='Corrupt mode only: corruption override. Default: auto-detected '
                             'from the checkpoint directory name, as in test.py.')
    parser.add_argument('--corruptor_variant', type=str, default=None)
    parser.add_argument('--corruptor_sub_variant', type=str, default=None)
    parser.add_argument('--no_augment', action='store_true', default=False,
                        help="Corrupt mode only: disable the checkpoint's training-time "
                             "augmentation (re-applied by default, as in test.py).")
    parser.add_argument('--runs', type=int, default=10,
                        help='Corrupt mode only: number of runs to aggregate (default: 10). '
                             'The three-directory mode is deterministic and always runs once.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional fixed seed; run i uses seed+i.')
    parser.add_argument('--max_seqs', type=int, default=2000,
                        help='Score a fixed random subset of this many sequences per dataset '
                             '(0 = all). Default: 2000.')
    parser.add_argument('--subset_seed', type=int, default=42,
                        help='Seed for the --max_seqs subset draw (default: 42).')
    parser.add_argument('--no_wandb', action='store_true', default=False)
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Where to save results. Default: <repo>/eval_results/<name>/distribution/')
    args = parser.parse_args()

    # ---- resolve the run mode ------------------------------------------------
    have_raw, have_pred = args.raw_dir is not None, args.predicted_dir is not None
    if have_raw != have_pred:
        raise SystemExit(">> --raw_dir and --predicted_dir must be given together "
                         "(three-dataset mode), or both omitted (corrupt mode).")
    corrupt_mode = not have_raw
    if corrupt_mode and args.checkpoint is None:
        raise SystemExit(">> corrupt mode (only --reference_dir given) needs --checkpoint. "
                         "To score three existing datasets instead, pass --raw_dir and "
                         "--predicted_dir.")
    n_runs = args.runs if corrupt_mode else 1
    print(f">> Mode: {'CORRUPT (reference -> corrupt -> repair)' if corrupt_mode else 'THREE DATASETS (no corruption)'}")

    # (the Levenshtein backend comes back too, but this script reports no paired
    # edit distance -- that lives in test_musicality.py)
    muspy, pretty_midi, _lev, mgeval = mus_lib._import_backends()
    print(f">> Backends: muspy {muspy.__version__} | pretty_midi {pretty_midi.__version__} "
          f"| MGEval (vendored) | rapidfuzz Levenshtein")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    print(f">> Device: {device}  |  AMP: {'ON (bf16)' if use_amp else 'OFF (fp32)'}")

    lm        = load_verifier(args.verifier, device)
    extractor = mus_lib.FeatureExtractor(muspy, pretty_midi, mgeval)

    # ---- the diffusion model + its forward process (corrupt mode only) --------
    dit = corruptor = corruptor_variant = corruptor_sub_variant = None
    augment, augment_opts = False, None
    if corrupt_mode:
        corruption_label = Path(args.checkpoint).parent.name
        if args.corruptor is not None:
            corruptor             = test_lib._CORRUPTORS[args.corruptor]
            corruptor_variant     = args.corruptor_variant
            corruptor_sub_variant = args.corruptor_sub_variant
            print(f">> Corruptor (manual override): {corruptor.__name__}")
        else:
            detected = test_lib._detect_corruptor(corruption_label)
            if detected is None:
                raise SystemExit(
                    f">> Could not auto-detect a corruptor from checkpoint dir "
                    f"'{corruption_label}'. Re-run with an explicit --corruptor.")
            corruptor, corruptor_variant, corruptor_sub_variant = detected
            print(f">> Corruptor (auto from '{corruption_label}'): {corruptor.__name__}  "
                  f"variant={corruptor_variant}  sub_variant={corruptor_sub_variant}")

        if args.no_augment:
            print(">> Data augmentation: OFF (--no_augment)")
        else:
            detected_aug = test_lib._detect_augment(Path(args.checkpoint).name)
            if detected_aug is None:
                print(">> Data augmentation: OFF (no 'augs=' tag found in checkpoint name)")
            else:
                augment, augment_opts = detected_aug
                print(f">> Data augmentation: "
                      f"{'ON  ' + str([k for k, v in augment_opts.items() if v]) if augment else 'OFF (augs=none)'}")

        _groups, _global = corruptor.corruption_dimensions
        model_config = dataclasses.replace(model_lib.PRESETS[args.model_size],
                                           cond_groups=_groups, cond_global=_global)
        dit = model_lib.DIT(SimpleNamespace(model=model_config), tokenizer.VOCAB_SIZE)
        dit.load_state_dict(torch.load(args.checkpoint, map_location=device))
        dit = dit.to(device)
        print(f">> Loaded: {args.checkpoint}")

    # ---- output location + wandb --------------------------------------------
    stem = (Path(args.checkpoint).stem if corrupt_mode
            else Path(args.predicted_dir).resolve().name)
    output_root = (Path(args.output_dir) if args.output_dir
                   else _REPO_ROOT / 'eval_results' / stem / 'distribution')
    print(f">> Output dir: {output_root}")

    log = (not args.no_wandb) and _WANDB_AVAILABLE
    if (not args.no_wandb) and not _WANDB_AVAILABLE:
        print(">> wandb not installed — skipping logging. Run: pip install wandb")
    if log:
        # 'distribution_eval' prefix, then the same <thing scored>_vs_<reference>
        # shape test.py uses, so the three eval scripts line up in the run list.
        ref_label = _label(args.reference_dir)
        if corrupt_mode:
            ckpt_path = Path(args.checkpoint)
            run_name = (f"distribution_eval_{args.model_size}_"
                        f"{ckpt_path.parent.name}-{ckpt_path.stem}_vs_{ref_label}")
        else:
            run_name = f"distribution_eval_{_label(args.predicted_dir)}_vs_{ref_label}"
        wandb.init(
            project=WANDB_PROJECT, entity=WANDB_ENTITY, name=run_name,
            config={"mode": "corrupt" if corrupt_mode else "three_datasets",
                    "verifier": args.verifier,
                    "checkpoint": args.checkpoint, "model_size": args.model_size,
                    "reference_dir": args.reference_dir, "raw_dir": args.raw_dir,
                    "predicted_dir": args.predicted_dir,
                    "runs": n_runs, "seed": args.seed,
                    "max_seqs": args.max_seqs, "subset_seed": args.subset_seed,
                    "corruptor": corruptor.__name__ if corruptor else None,
                    "corruptor_variant": corruptor_variant,
                    "corruptor_sub_variant": corruptor_sub_variant,
                    "augment": augment, "augment_opts": augment_opts},
        )
        print(f">> wandb: {wandb.run.url}")

    # ---- run(s) --------------------------------------------------------------
    all_runs = []
    for i in range(n_runs):
        if args.seed is not None:
            s = args.seed + i
            torch.manual_seed(s)
            np.random.seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
        if n_runs > 1:
            print(f"\n-- Run {i + 1}/{n_runs}" +
                  (f"  (seed={args.seed + i})" if args.seed is not None else "") + " --")
        if corrupt_mode:
            run = evaluate_corrupt(
                args.reference_dir, dit, lm, extractor, device,
                batch_size=args.batch_size, num_workers=args.num_workers,
                corruptor=corruptor, corruptor_variant=corruptor_variant,
                corruptor_sub_variant=corruptor_sub_variant,
                augment=augment, augment_opts=augment_opts,
                max_seqs=args.max_seqs, subset_seed=args.subset_seed, use_amp=use_amp)
        else:
            run = evaluate_unpaired(
                {'reference': args.reference_dir, 'raw': args.raw_dir,
                 'model': args.predicted_dir},
                lm, extractor, device,
                batch_size=args.batch_size, num_workers=args.num_workers,
                max_seqs=args.max_seqs, subset_seed=args.subset_seed, use_amp=use_amp)
        all_runs.append(run)
        if log:
            wandb.log(wandb_scalars(run, "runs/distribution"), step=i + 1)

    # One report over all runs, printed once -- same convention as the other
    # scripts -- with the collected headline numbers last.
    run_tag = f"aggregate of {n_runs} runs" if n_runs > 1 else "1 run"
    print_distribution(all_runs, run_tag)
    print_final_aggregate(all_runs, run_tag)
    save_distribution(all_runs, output_root)

    if log:
        agg = {}
        for key in _ALL_KEYS:
            ref = _vals(all_runs, 'reference', key)
            for ds in _DATASETS:
                v = _vals(all_runs, ds, key)
                if np.all(np.isnan(v)):
                    continue
                agg[f"agg/distribution/{ds}/{key}_mean"] = float(np.nanmean(v))
                agg[f"agg/distribution/{ds}/{key}_std"]  = float(np.nanstd(v))
            for ds in ('raw', 'model'):
                d = _vals(all_runs, ds, key) - ref
                if np.all(np.isnan(d)):
                    continue
                agg[f"agg/distribution/delta_{ds}/{key}_mean"] = float(np.nanmean(d))
                agg[f"agg/distribution/delta_{ds}/{key}_std"]  = float(np.nanstd(d))
        agg.update(gap_wandb_image(all_runs, stem))
        table = wandb_metric_table(all_runs)
        if table is not None:
            agg["agg/distribution/metrics"] = table
        wandb.log(agg, step=n_runs + 1)
        wandb.finish()


if __name__ == '__main__':
    main()
