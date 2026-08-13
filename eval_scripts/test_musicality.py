"""
Musical-feature evaluation for the Symbolic Music Diffusion model.

Companion to test.py. Where test.py scores the repair token-by-token (semantic
distance, exact accuracy, insertion/deletion behaviour), this script asks a
different question: does the repaired performance look more like real music than
the corrupted one did, measured with the field-standard MGEval / MusPy features?

Every number reported is a CHANGE, never an absolute:

    err(X)  = |feature(X) - feature(original)|          (feature metrics)
            =  Levenshtein(original, X)                 (edit distance)

    Δ       = err(predicted) - err(corrupted)           per sequence, then averaged

so a NEGATIVE Δ means the model moved that feature closer to the clean original.
The absolute per-version values are written to the JSON/CSV output but are
deliberately kept out of the printed report -- the corrupted-vs-predicted change
is the only thing this eval is about.

Features (all computed on the REALIZED sequence: <NUL>-flagged notes actually
removed and their time donated to the previous note, exactly as the deployment
path does via mistake_sim_corruptors.clean_insertions):

  pitch   Pitch Count, Pitch Range, Average Pitch, Pitch-in-Scale Rate, Interval
  timing  Groove Consistency, Average Inter-Onset-Interval
  edit    Levenshtein distance over the realized token sequence

Each metric is broken down by corruption type: a prob x std matrix for each of
the four substitution kernels (MistakeSimCorruptionV2's two decoupled knobs; a
1D by-t table for the single-knob corruptors) plus 1D tables for the insertion
and deletion rates. Cross-type grids (e.g. Average IOI vs the PITCH knobs) are
sanity checks -- pitch corruption cannot move timing, so those should read flat.

Requires muspy, rapidfuzz and a vendored MGEval: run ./install_dependencies.sh
first.

Usage mirrors test.py:
    python test_musicality.py --checkpoint saved_models/tiny/<corruptor>/<ckpt>.pt
"""

import argparse
import csv
import dataclasses
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# This script lives in eval_scripts/; the modules it evaluates live in the repo
# root, so the root goes on sys.path first. `test` resolves to the sibling
# eval_scripts/test.py (the script's own directory still precedes the repo root
# and the stdlib), and the paths below are anchored to the root so the script
# behaves identically from any working directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import model as model_lib
import tokenizer
import dataloader
import mistake_sim_corruptors as msc
import test as test_lib   # corruptor/augment auto-detection, t-bin edges, formatting

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

WANDB_PROJECT = test_lib.WANDB_PROJECT
WANDB_ENTITY  = test_lib.WANDB_ENTITY

_T_EDGES = test_lib._T_EDGES   # same corruption-level bins as test.py


# ---------------------------------------------------------------------------
# Third-party metric backends
# ---------------------------------------------------------------------------

# The vendored MGEval clone lives at the REPO ROOT (third_party/mgeval), not
# next to this script -- install_dependencies.sh puts it there.
_MGEVAL_DIR = _REPO_ROOT / 'third_party' / 'mgeval'

_INSTALL_HINT = (
    "Run ./install_dependencies.sh (in the repo root) first: it installs "
    "muspy + rapidfuzz and vendors MGEval into third_party/mgeval."
)


def _import_backends():
    """Import MusPy, rapidfuzz and MGEval, or exit with the install hint.

    MGEval is a vendored clone (it is not on PyPI and has no setup.py), so its
    checkout root is put on sys.path. Its core.py imports `midi` (python-midi)
    at module level, which is Python-2 only -- but only the midi-pattern
    features need it, and this script calls none of them, so an empty stub
    module is enough to let the import through. The features we DO call
    (avg_IOI, and total_used_pitch / pitch_range under --verify) are all
    pretty_midi-based and run unmodified.
    """
    try:
        import muspy
        import pretty_midi
        from rapidfuzz.distance import Levenshtein
    except ImportError as e:
        raise SystemExit(f">> missing dependency: {e}. {_INSTALL_HINT}")

    if _MGEVAL_DIR.is_dir() and str(_MGEVAL_DIR) not in sys.path:
        sys.path.insert(0, str(_MGEVAL_DIR))
    sys.modules.setdefault('midi', types.ModuleType('midi'))
    try:
        from mgeval import core as mgeval_core
    except (ImportError, SyntaxError) as e:
        raise SystemExit(f">> could not import MGEval ({e}). {_INSTALL_HINT}")

    return muspy, pretty_midi, Levenshtein, mgeval_core.metrics()


# ---------------------------------------------------------------------------
# Metric table
# ---------------------------------------------------------------------------

# key, printed label, unit, print precision, group
_METRICS = [
    ('pitch_count', 'Pitch Count',          'pitches',   4, 'pitch'),
    ('pitch_range', 'Pitch Range',          'semitones', 4, 'pitch'),
    ('avg_pitch',   'Average Pitch',        'semitones', 4, 'pitch'),
    ('scale_rate',  'Pitch-in-Scale Rate',  'fraction',  5, 'pitch'),
    ('interval',    'Interval',             'semitones', 4, 'pitch'),
    ('groove',      'Groove Consistency',   'fraction',  5, 'timing'),
    ('avg_ioi',     'Average IOI',          'seconds',   5, 'timing'),
    ('levenshtein', 'Levenshtein Distance', 'tokens',    3, 'edit'),
]
_METRIC_KEYS  = [m[0] for m in _METRICS]
_FEATURE_KEYS = [m[0] for m in _METRICS if m[0] != 'levenshtein']
# Unpaired callers (test_distribution.py) have no paired original to take a key
# from, so pitch-in-scale becomes muspy.scale_consistency -- the piece against
# its OWN best-fitting scale. That is a different question, so it carries a
# different key and never lands in the same column as 'scale_rate'.
_UNPAIRED_FEATURE_KEYS = ['scale_consistency' if k == 'scale_rate' else k
                          for k in _FEATURE_KEYS]
_GROUP_LABEL  = {'pitch':  'PITCH / HARMONY METRICS',
                 'timing': 'TIMING / RHYTHM METRICS',
                 'edit':   'EDIT DISTANCE'}

# Tick grid for the MusPy metrics. MusPy works in ticks, our tokens work in
# seconds, and the token stream carries no tempo -- so a fixed 120 BPM 4/4 grid
# is assumed: 24 ticks per quarter note at 0.5 s per quarter = 48 ticks/second,
# i.e. ~20.8 ms per tick, which is (deliberately) about the 20 ms resolution of
# the finest TIME_BINS region. Groove consistency is therefore measured against
# a fixed metronome rather than a detected beat; all three versions of a
# sequence use the same grid, so the corrupted-vs-predicted CHANGE this script
# reports is unaffected by the assumption (the absolute values do depend on it).
_TPQ           = 24
_TICKS_PER_SEC = _TPQ / 0.5
_MEASURE_RES   = 4 * _TPQ          # one 4/4 measure

# Major-scale pitch-class mask, used only to pick the root the MusPy
# pitch-in-scale rate is then measured against (see _fit_root).
#
# Why only major is defined: the 12 major masks already enumerate EVERY scale
# MusPy knows. Its 'minor' is the NATURAL minor, and _get_scale(r, 'minor') ==
# _get_scale((r + 3) % 12, 'major') for all r -- C natural minor and Eb major
# are the same pitch-class set -- so searching both modes would relabel each
# result without changing the score (checked: max over major roots equals
# muspy.scale_consistency exactly on real data). The harmonic / melodic minor's
# raised 6th/7th ARE different sets and are not covered, but MusPy has no mask
# for them either, so this matches its definition rather than diverging from it.
#
# Caveat: the fitted root is the set's MAJOR name -- a piece in A minor fits
# root 0 (C), not 9 (A). Harmless here, since the root exists only to score all
# three versions against the SAME set, but this is not a key detector: relative
# major and minor cannot be told apart from pitch-class content alone.
_MAJOR = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=bool)


# ---------------------------------------------------------------------------
# Token -> notes
# ---------------------------------------------------------------------------

_P0 = tokenizer.PITCH_IDS_START      + 1
_V0 = tokenizer.VELOCITY_IDS_START   + 1
_D0 = tokenizer.DURATION_IDS_START   + 1
_S0 = tokenizer.TIME_SHIFT_IDS_START + 1
_NBINS = len(tokenizer.TIME_BINS)
_BINS  = np.asarray(tokenizer.TIME_BINS, dtype=np.float64)


def realize(seq: torch.Tensor) -> torch.Tensor:
    """[B, S] token grid -> the sequence as it would actually be heard.

    Delegates to mistake_sim_corruptors.clean_insertions(preserve_timing=True):
    every note whose pitch slot is <NUL> is removed and its time-shift donated
    to the closest previous surviving note, so the sequence keeps its total
    duration (a missed note leaves a gap; it does not pull the rest of the
    performance earlier). Survivors are packed left and the tail is PAD.

    This is the same realization the deployment path uses, and it is what makes
    both the feature metrics and the Levenshtein distance meaningful:
      * original   -- <NUL> marks an inserted note that should not exist
      * corrupted  -- <NUL> marks a note the "player" dropped
      * predicted  -- <NUL> is the model saying "remove this note"
    For the corruptors that never emit <NUL> (gaussian / masking / uniform) this
    is just PAD compaction, i.e. a no-op on the note content.
    """
    return msc.clean_insertions(seq, preserve_timing=True)


def decode_notes(row: np.ndarray):
    """One realized row -> (pitch, velocity, duration_sec, onset_sec) arrays.

    The row is note-aligned: slot k occupies tokens 4k..4k+3 as
    [pitch, velocity, duration, time_shift], and a slot's time-shift is the gap
    to the NEXT slot's onset (data_conversions.py's convention), so onsets are
    the exclusive cumulative sum of the shifts.

    Slots whose PITCH token is not a real pitch (PAD tail, or a malformed
    prediction) yield no note, but their time-shift still advances the clock --
    dropping the note must not pull the rest of the sequence earlier. Malformed
    velocity/duration/time-shift tokens fall back to 64 / 0 s / 0 s; none of the
    reported metrics reads velocity or duration, so those fallbacks only affect
    the objects handed to MusPy/pretty_midi, never a reported number.
    """
    p, v, d, s = row[0::4], row[1::4], row[2::4], row[3::4]

    keep  = (p >= _P0) & (p < _P0 + 128)
    pitch = (p - _P0)[keep].astype(np.int64)

    vel = np.where((v >= _V0) & (v < _V0 + 128), v - _V0, 64)[keep].astype(np.int64)

    d_ok  = (d >= _D0) & (d < _D0 + _NBINS)
    dur   = np.where(d_ok, _BINS[np.clip(d - _D0, 0, _NBINS - 1)], 0.0)[keep]

    s_ok   = (s >= _S0) & (s < _S0 + _NBINS)
    shift  = np.where(s_ok, _BINS[np.clip(s - _S0, 0, _NBINS - 1)], 0.0)
    onset  = np.concatenate(([0.0], np.cumsum(shift)[:-1]))[keep]

    return pitch, vel, dur, onset


def _fit_root(pitch: np.ndarray) -> int:
    """Best-fitting major-scale root (pitch class) for a set of MIDI pitches.

    The pitch-in-scale rate needs a key, and there is none in the token stream.
    The root is fitted ONCE per sequence on the clean original and then reused
    for the corrupted and predicted versions, so all three are scored against
    the same key -- which is the point: a repair that pulls notes back into the
    original's key should score better, and one that invents a new key should
    not be rewarded for being internally consistent.

    Fitting the root here (rather than calling muspy.scale_consistency) is just
    an argmax over the 12 roots of the same in-scale fraction MusPy computes;
    the reported rates themselves all come from muspy.pitch_in_scale_rate.
    """
    if pitch.size == 0:
        return 0
    pc = np.bincount(pitch % 12, minlength=12)
    scores = [pc[_MAJOR[(np.arange(12) - r) % 12]].sum() for r in range(12)]
    return int(np.argmax(scores))


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """Per-sequence MGEval / MusPy features, in the units each library returns.

    One instance holds the backends and a scratch pretty_midi object (rebuilding
    a PrettyMIDI per call costs more than the features do). Every feature is
    NaN when it is undefined for the sequence -- an empty realization, or fewer
    than two notes for the interval / IOI metrics -- and NaN sequences are
    dropped from the averages rather than counted as zero change.
    """

    def __init__(self, muspy, pretty_midi, mgeval):
        self.muspy = muspy
        self.pm    = pretty_midi
        self.mg    = mgeval
        self._pm_scratch = pretty_midi.PrettyMIDI()
        self._pm_scratch.instruments.append(pretty_midi.Instrument(program=0))

    def _to_muspy(self, pitch, vel, dur, onset):
        Note = self.muspy.Note
        notes = [Note(time=int(round(o * _TICKS_PER_SEC)),
                      pitch=int(p),
                      duration=max(1, int(round(du * _TICKS_PER_SEC))),
                      velocity=int(vl))
                 for p, vl, du, o in zip(pitch, vel, dur, onset)]
        return self.muspy.Music(resolution=_TPQ,
                                tracks=[self.muspy.Track(notes=notes)])

    def _to_pretty_midi(self, pitch, vel, dur, onset):
        Note = self.pm.Note
        self._pm_scratch.instruments[0].notes = [
            Note(velocity=int(vl), pitch=int(p), start=float(o), end=float(o + du))
            for p, vl, du, o in zip(pitch, vel, dur, onset)]
        return self._pm_scratch

    def features(self, notes, root=None) -> dict:
        """Features for one realized sequence.

        root: the pitch class to measure the pitch-in-scale rate against --
        fitted on the PAIRED original, so a repair that pulls notes back into
        the original's key scores better (this script's use). Pass None when
        there is no paired original (test_distribution.py's unpaired
        populations): the piece is then scored against its own best-fitting
        scale with muspy.scale_consistency, returned under the separate key
        'scale_consistency' so the two can never be read as one metric.
        """
        pitch, vel, dur, onset = notes
        out = {k: float('nan')
               for k in (_FEATURE_KEYS if root is not None else _UNPAIRED_FEATURE_KEYS)}
        if pitch.size == 0:
            return out

        music = self._to_muspy(pitch, vel, dur, onset)
        out['pitch_count'] = float(self.muspy.n_pitches_used(music))
        out['pitch_range'] = float(self.muspy.pitch_range(music))
        out['avg_pitch']   = float(pitch.mean())
        if root is not None:
            out['scale_rate'] = float(self.muspy.pitch_in_scale_rate(music, root, 'major'))
        else:
            out['scale_consistency'] = float(self.muspy.scale_consistency(music))
        out['groove']      = float(self.muspy.groove_consistency(music, _MEASURE_RES))

        if pitch.size >= 2:
            # MGEval's avg_pitch_shift: the mean absolute interval between
            # consecutive notes. Its own implementation walks a python-midi
            # pattern (Python-2 only, and it would need a MIDI file on disk),
            # so the identical formula is applied to the note array here.
            out['interval'] = float(np.abs(np.diff(pitch)).mean())
            # MGEval's avg_IOI, called for real: mean gap between consecutive
            # onsets of the pretty_midi object.
            out['avg_ioi'] = float(self.mg.avg_IOI(
                {'pretty_midi': self._to_pretty_midi(pitch, vel, dur, onset)}))
        return out

    def verify_against_mgeval(self, notes) -> dict:
        """MGEval's own piano-roll implementations of the two features MusPy and
        MGEval both define, for the --verify cross-check. Returns {} when the
        sequence is empty."""
        pitch, vel, dur, onset = notes
        if pitch.size == 0:
            return {}
        feat = {'pretty_midi': self._to_pretty_midi(pitch, vel, dur, onset)}
        return {'pitch_count': float(self.mg.total_used_pitch(feat)),
                'pitch_range': float(self.mg.pitch_range(feat))}


def _strip_pad(row: np.ndarray) -> str:
    """Realized token row -> a string for rapidfuzz, PAD tail removed.

    The vocabulary is < 1000 symbols, so each token id maps to one character and
    the distance runs on rapidfuzz's bit-parallel string path. <NUL> markers are
    already gone: `realize` removed those notes outright, which is what makes
    the edit distance meaningful (a dropped note is a real deletion, not a
    same-length substitution)."""
    row = row[row != tokenizer.PAD_ID]
    return ''.join(map(chr, row.tolist()))


# ---------------------------------------------------------------------------
# Corruption axes
# ---------------------------------------------------------------------------

def corruption_axes(corruptor):
    """The corruption knobs to break every metric down by.

    Returns [(key, label, prob_col, std_col or None), ...] over the corruptor's
    t_vals columns:
      * V2 packs [4 substitution probs, 4 jump stds, insert, delete], so each
        substitution type gets a prob x std matrix and insert/delete a 1D table.
      * V1 packs [4 substitution levels, insert, delete] -- one knob each.
      * the gaussian / masking / uniform corruptors have the four substitution
        levels only and no insertion/deletion.
    """
    v1 = corruptor is msc.MistakeSimCorruptionV1
    v2 = corruptor is msc.MistakeSimCorruptionV2
    names = (('pitch', 'PITCH'), ('velocity', 'VELOCITY'),
             ('duration', 'DURATION'), ('time_shift', 'TIME-SHIFT'))
    axes = [(k, lab, c, (4 + c) if v2 else None)
            for c, (k, lab) in enumerate(names)]
    if v1 or v2:
        ins, dele = (8, 9) if v2 else (4, 5)
        axes += [('insertion', 'INSERTION', ins, None),
                 ('deletion',  'DELETION',  dele, None)]
    return axes


def _tbin(vals: np.ndarray) -> np.ndarray:
    """Corruption levels -> t-bin indices, matching test.py's [lo, hi) bins."""
    return np.digitize(vals, _T_EDGES[1:-1], right=False)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_musicality(
    model:       model_lib.DIT,
    test_dir:    str,
    device:      torch.device,
    extractor:   FeatureExtractor,
    lev,
    batch_size:  int = 32,
    num_workers: int = 2,
    corruptor        = None,
    corruptor_variant     = None,
    corruptor_sub_variant = None,
    augment          = False,
    augment_opts     = None,
    max_seqs:    int = 2000,
    subset_seed: int = 42,
    verify:      int = 16,
) -> dict:
    """One pass over the test set; returns this run's musicality changes.

    Same model call as test.py's evaluate(): a single denoising step
    (argmax of the logits) with the corruptor's prediction_mask forwarded, so
    positions the model is architecturally forced to copy are copied.

    `max_seqs` caps the pass at a fixed random subset of the test set (drawn
    with `subset_seed`, so every run scores the SAME sequences and only the
    corruption draw varies). The features are per-sequence python-object work,
    ~2 ms per sequence per version, which is why the whole 117k-row test set is
    not the default.
    """
    model.eval()

    dataset = dataloader.SymbolicMusicDataset(test_dir)
    n_total = len(dataset)
    if max_seqs and max_seqs < n_total:
        idx = np.random.default_rng(subset_seed).choice(n_total, max_seqs, replace=False)
        dataset = torch.utils.data.Subset(dataset, sorted(idx.tolist()))
    n_files = len(dataset)

    loader = dataloader.SymbolicMusicDataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=(device.type == 'cuda'),
        corruptor=corruptor,
        corruptor_variant=corruptor_variant,
        corruptor_sub_variant=corruptor_sub_variant,
        augment=augment,
        augment_opts=augment_opts,
        device=device,
    )
    print(f">> Dataset: {n_files}/{n_total} sequences  |  batch_size={batch_size}")

    err_corr = {k: [] for k in _METRIC_KEYS}   # per-sequence |feature - original|
    err_pred = {k: [] for k in _METRIC_KEYS}
    t_rows   = []
    n_seen   = 0
    n_verified = n_verify_bad = 0

    for batch in loader:
        x0          = batch['original_ids'].to(device)
        corrupt_ids = batch['corrupt_ids'].to(device)
        t_vals      = batch['t_vals'].to(device)
        pred_mask   = batch['prediction_mask']
        if pred_mask is not None:
            pred_mask = pred_mask.to(device)

        logits = model(
            indices=corrupt_ids,
            sigma=t_vals,
            attention_mask=batch['attention_mask'].to(device),
            prediction_mask=pred_mask,
        )
        preds = logits.argmax(dim=-1)

        # realize all three versions, then leave the GPU for good
        r_orig = realize(x0).cpu().numpy()
        r_corr = realize(corrupt_ids).cpu().numpy()
        r_pred = realize(preds).cpu().numpy()
        t_rows.append(t_vals.cpu().numpy())

        for b in range(r_orig.shape[0]):
            n_orig = decode_notes(r_orig[b])
            n_corr = decode_notes(r_corr[b])
            n_pred = decode_notes(r_pred[b])
            root   = _fit_root(n_orig[0])

            f_orig = extractor.features(n_orig, root)
            f_corr = extractor.features(n_corr, root)
            f_pred = extractor.features(n_pred, root)
            for k in _FEATURE_KEYS:
                err_corr[k].append(abs(f_corr[k] - f_orig[k]))
                err_pred[k].append(abs(f_pred[k] - f_orig[k]))

            s_orig = _strip_pad(r_orig[b])
            err_corr['levenshtein'].append(float(lev.distance(s_orig, _strip_pad(r_corr[b]))))
            err_pred['levenshtein'].append(float(lev.distance(s_orig, _strip_pad(r_pred[b]))))

            # Cross-check our MusPy-side numbers against MGEval's own
            # piano-roll implementations on the first `verify` sequences.
            if n_verified < verify:
                ref = extractor.verify_against_mgeval(n_orig)
                for k, v in ref.items():
                    if not np.isclose(v, f_orig[k]):
                        n_verify_bad += 1
                        print(f"\n>> WARNING: MGEval/MusPy disagree on {k}: "
                              f"{v} vs {f_orig[k]}")
                n_verified += 1

        n_seen += r_orig.shape[0]
        print(f"\r>> Progress: {n_seen}/{n_files} sequences", end="", flush=True)

    print(f"\r>> Done. Evaluated {n_seen}/{n_files} sequences.          ")
    if verify:
        print(f">> MGEval cross-check: {n_verified} sequence(s), "
              f"{n_verify_bad} disagreement(s)")

    t_all = np.concatenate(t_rows, axis=0) if t_rows else np.zeros((0, 4))
    axes  = corruption_axes(corruptor)

    results = {'n_seqs': n_seen, 'n_verified': n_verified,
               'n_verify_bad': n_verify_bad,
               'axes': [{'key': k, 'label': lab, 'grid': s is not None}
                        for k, lab, _, s in axes],
               'metrics': {}}

    for key in _METRIC_KEYS:
        ec = np.asarray(err_corr[key], dtype=float)
        ep = np.asarray(err_pred[key], dtype=float)
        delta = ep - ec
        ok = ~np.isnan(delta)

        entry = {
            'delta':    float(np.mean(delta[ok])) if ok.any() else float('nan'),
            'err_corr': float(np.mean(ec[ok]))    if ok.any() else float('nan'),
            'err_pred': float(np.mean(ep[ok]))    if ok.any() else float('nan'),
            'n':        int(ok.sum()),
            'by_axis':  {},
        }
        for akey, _label, p_col, s_col in axes:
            pb = _tbin(t_all[:, p_col])
            if s_col is None:
                bins = []
                for bi in range(len(_T_EDGES) - 1):
                    m = ok & (pb == bi)
                    bins.append({'t_range': (_T_EDGES[bi], _T_EDGES[bi + 1]),
                                 'delta': float(delta[m].mean()) if m.any() else float('nan'),
                                 'n': int(m.sum())})
                entry['by_axis'][akey] = {'kind': 't', 'by_t': bins}
            else:
                sb = _tbin(t_all[:, s_col])
                grid = []
                for pi in range(len(_T_EDGES) - 1):
                    row = []
                    for si in range(len(_T_EDGES) - 1):
                        m = ok & (pb == pi) & (sb == si)
                        row.append({'p_range': (_T_EDGES[pi], _T_EDGES[pi + 1]),
                                    's_range': (_T_EDGES[si], _T_EDGES[si + 1]),
                                    'delta': float(delta[m].mean()) if m.any() else float('nan'),
                                    'n': int(m.sum())})
                    grid.append(row)
                entry['by_axis'][akey] = {'kind': 'grid', 'grid': grid}
        results['metrics'][key] = entry

    return results


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _print_delta_grid(all_results, mkey, akey, prec):
    """Δ as a prob (rows) x std (cols) matrix, averaged over runs -- the layout
    test.py uses for its V2 breakdowns. '-' marks an empty cell."""
    grids = [r['metrics'][mkey]['by_axis'][akey]['grid'] for r in all_results]
    n_p, n_s = len(grids[0]), len(grids[0][0])
    LABEL_W, COL_W = 16, 15
    header = " " * LABEL_W + "".join(
        f"std[{_T_EDGES[si]:.2f},{min(_T_EDGES[si + 1], 1.0):.2f})".rjust(COL_W)
        for si in range(n_s))
    print("      " + header)
    for pi in range(n_p):
        plo, phi = _T_EDGES[pi], min(_T_EDGES[pi + 1], 1.0)
        cells = []
        for si in range(n_s):
            vals = np.array([g[pi][si]['delta'] for g in grids], dtype=float)
            ntot = sum(g[pi][si]['n'] for g in grids)
            if ntot == 0 or np.all(np.isnan(vals)):
                cells.append("-".rjust(COL_W))
            else:
                cells.append(f"{float(np.nanmean(vals)):+.{prec}g}".rjust(COL_W))
        print("      " + f"p[{plo:.2f},{phi:.2f})".ljust(LABEL_W) + "".join(cells))


def _print_delta_byt(all_results, mkey, akey, prec):
    """Δ as a 1D table over one corruption rate, averaged over runs."""
    n = len(all_results)
    for bt in test_lib._aggregate_by_t(
            all_results, lambda r: r['metrics'][mkey]['by_axis'][akey]['by_t']):
        lo, hi = bt['t_range']
        if bt['n'] == 0:
            continue
        print(f"      t=[{lo:.2f},{min(hi,1.0):.2f})  "
              f"Δ={test_lib._pm(bt['delta_mean'], bt['delta_std'], n, prec=prec, plus=True)}"
              f"  n={bt['n']:,}")


def print_musicality(all_results, label='') -> None:
    """The whole report: one section per metric group, one block per metric,
    with the aggregate Δ followed by the per-corruption-type breakdowns.

    A single-run list prints plain values; several runs print mean ± std across
    runs, matching test.py's convention."""
    n = len(all_results)
    axes = all_results[0]['axes']
    n_seq = sum(r['n_seqs'] for r in all_results)
    head = f"  MUSICALITY — CHANGE FROM CORRUPTED TO PREDICTED{f'  [{label}]' if label else ''}"

    print(f"\n{'=' * 78}")
    print(head)
    print(f"  Δ = err(predicted) − err(corrupted),  err(X) = |feature(X) − feature(original)|")
    print(f"      (Levenshtein: err(X) = edit distance from the original)")
    print(f"  NEGATIVE = the repair moved the metric CLOSER to the clean original")
    print(f"  sequences scored: {n_seq:,} over {n} run(s)")
    print(f"{'=' * 78}")

    for group in ('pitch', 'timing', 'edit'):
        keys = [m for m in _METRICS if m[4] == group]
        if not keys:
            continue
        print(f"\n{'-' * 78}")
        print(f"  {_GROUP_LABEL[group]}")
        print(f"{'-' * 78}")
        for mkey, mlabel, unit, prec, _ in keys:
            e = [r['metrics'][mkey] for r in all_results]
            print(f"\n  {mlabel.upper()}  ({unit})")
            print(f"    Δ error          : "
                  f"{test_lib._ms([x['delta'] for x in e], prec=prec, plus=True)}"
                  f"   (n={sum(x['n'] for x in e):,} sequences)")
            for ax in axes:
                kind = 'matrix [prob rows × std cols]' if ax['grid'] else 'rate'
                print(f"    By {ax['label']} corruption {kind}:")
                if ax['grid']:
                    _print_delta_grid(all_results, mkey, ax['key'], prec)
                else:
                    _print_delta_byt(all_results, mkey, ax['key'], prec)
    print(f"\n{'=' * 78}\n")


def print_final_aggregate(all_results, label='') -> None:
    """FINAL AGGREGATE RESULTS: every metric's headline Δ collected in one table.

    Nothing new is computed -- these are the same Δs each section above opens
    with, gathered so the summary numbers (the aggregate Levenshtein distance
    included) can be read without scrolling through the per-corruption-type
    breakdowns. Each Δ pools every scored sequence, so a single number spans
    every corruption level and type at once, and is then averaged across runs
    (± is the run-to-run spread).

    Δ-only here, matching the rest of the report: the absolute corrupted and
    predicted errors each Δ is built from are in musicality_summary.csv.
    """
    n = len(all_results)
    print(f"\n{'=' * 78}")
    print(f"  FINAL AGGREGATE RESULTS{f'  [{label}]' if label else ''}")
    print(f"  Δ per metric, pooled over every sequence — all corruption levels and types")
    print(f"  NEGATIVE = the repair moved the metric CLOSER to the clean original")
    print(f"{'=' * 78}")
    print(f"    {'metric':<24}{'Δ error':>24}{'unit':>14}{'sequences':>12}")
    for mkey, mlabel, unit, prec, _grp in _METRICS:
        e    = [r['metrics'][mkey] for r in all_results]
        vals = np.array([x['delta'] for x in e], dtype=float)
        if np.all(np.isnan(vals)):
            cell = '-'
        else:
            m, s = float(np.nanmean(vals)), float(np.nanstd(vals))
            cell = f"{m:+.{prec}f}" if n <= 1 else f"{m:+.{prec}f}±{s:.{prec}f}"
        print(f"    {mlabel:<24}{cell:>24}{unit:>14}{sum(x['n'] for x in e):>12,}")
    print(f"\n{'=' * 78}\n")


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_musicality(all_results: list, output_dir: Path) -> None:
    """Write the full results (including the absolute per-version errors the
    printed report leaves out) as JSON + flat CSVs.

    results.json          -- every run's nested result dict
    musicality_summary.csv-- headline Δ (mean ± std over runs) per metric,
                             alongside the corrupted / predicted absolute errors
    musicality_by_axis.csv-- every breakdown cell: metric × corruption type ×
                             (t-bin | prob-bin × std-bin)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(test_lib._nan_to_none(all_results), f, indent=2)

    with open(output_dir / 'musicality_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'unit', 'delta_mean', 'delta_std',
                    'err_corrupted_mean', 'err_predicted_mean', 'n_sequences'])
        for mkey, _lab, unit, _prec, _g in _METRICS:
            e  = [r['metrics'][mkey] for r in all_results]
            d  = np.array([x['delta']    for x in e], dtype=float)
            ec = np.array([x['err_corr'] for x in e], dtype=float)
            ep = np.array([x['err_pred'] for x in e], dtype=float)
            w.writerow([mkey, unit, np.nanmean(d), np.nanstd(d),
                        np.nanmean(ec), np.nanmean(ep), sum(x['n'] for x in e)])

    with open(output_dir / 'musicality_by_axis.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'corruption_type', 'breakdown',
                    'p_lo', 'p_hi', 's_lo', 's_hi',
                    'delta_mean', 'delta_std', 'n_total'])
        for mkey, *_ in _METRICS:
            for ax in all_results[0]['axes']:
                per_run = [r['metrics'][mkey]['by_axis'][ax['key']] for r in all_results]
                if ax['grid']:
                    grids = [x['grid'] for x in per_run]
                    for pi in range(len(grids[0])):
                        for si in range(len(grids[0][0])):
                            cells = [g[pi][si] for g in grids]
                            vals  = np.array([c['delta'] for c in cells], dtype=float)
                            allnan = bool(np.all(np.isnan(vals)))
                            w.writerow([mkey, ax['key'], 'prob_std',
                                        *cells[0]['p_range'], *cells[0]['s_range'],
                                        float('nan') if allnan else float(np.nanmean(vals)),
                                        float('nan') if allnan else float(np.nanstd(vals)),
                                        sum(c['n'] for c in cells)])
                else:
                    for bt in test_lib._aggregate_by_t(
                            all_results,
                            lambda r, m=mkey, a=ax['key']: r['metrics'][m]['by_axis'][a]['by_t']):
                        lo, hi = bt['t_range']
                        w.writerow([mkey, ax['key'], 't', lo, hi, '', '',
                                    bt['delta_mean'], bt['delta_std'], bt['n']])
    print(f">> Saved musicality results to {output_dir}")


# ---------------------------------------------------------------------------
# wandb
# ---------------------------------------------------------------------------

def wandb_scalars(results: dict, prefix: str) -> dict:
    """One run's flat scalars: the Δ per metric plus the two absolute errors it
    is built from (kept out of the printed report, but useful as wandb series)."""
    flat = {}
    for k in _METRIC_KEYS:
        m = results['metrics'][k]
        flat[f"{prefix}/{k}/delta"]         = m['delta']
        flat[f"{prefix}/{k}/err_corrupted"] = m['err_corr']
        flat[f"{prefix}/{k}/err_predicted"] = m['err_pred']
    return flat


def meanstd_wandb_image(all_results: list, ckpt_label: str) -> dict:
    """Δ mean ± std bar chart across runs -> {wandb_key: wandb.Image}.

    The counterpart of test.py's meanstd_wandb_images: error bars are ±1 std
    over the runs. One subplot per metric rather than one grouped chart, since
    the units are incomparable (pitches vs semitones vs seconds vs edit ops).
    Bars below the zero line are improvements. Returns {} if wandb or matplotlib
    is unavailable -- the scalar agg/* metrics are logged either way.
    """
    if not _WANDB_AVAILABLE:
        return {}
    try:
        import matplotlib
        matplotlib.use("Agg")   # headless: cluster/CI safe
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover - depends on env
        print(f">> matplotlib unavailable ({e}); skipping the Δ mean±std plot "
              f"(scalar agg/* mean & std still logged).")
        return {}

    n = len(all_results)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, (mkey, mlabel, unit, prec, _grp) in zip(axes.ravel(), _METRICS):
        vals = np.array([r['metrics'][mkey]['delta'] for r in all_results], dtype=float)
        m = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float('nan')
        s = float(np.nanstd(vals))  if not np.all(np.isnan(vals)) else float('nan')
        ax.bar([mlabel], [m], yerr=[s], capsize=6,
               color='#4c72b0' if m <= 0 else '#c44e52', edgecolor='black')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_ylabel(unit)
        ax.set_title(f'{mlabel}\nΔ {m:+.{prec}g} ± {s:.{prec}g}', fontsize=9)
        ax.tick_params(axis='x', labelbottom=False)
    fig.suptitle(f'Musicality Δ (predicted − corrupted error)  mean ± std over {n} run(s) '
                 f'— {ckpt_label}   (below 0 = closer to the clean original)')
    fig.tight_layout()
    images = {'agg/musicality/delta_meanstd': wandb.Image(fig)}
    plt.close(fig)
    return images


def wandb_breakdown_table(all_results: list):
    """Every breakdown cell as one wandb.Table, so the per-corruption-type
    matrices are inspectable in the UI and not only in musicality_by_axis.csv.
    Rows: metric × corruption type × bin, with Δ mean ± std across runs."""
    if not _WANDB_AVAILABLE:
        return None
    table = wandb.Table(columns=['metric', 'corruption_type', 'breakdown',
                                 'prob_bin', 'std_bin', 'delta_mean', 'delta_std', 'n'])

    def _bin_label(lo, hi):
        return f"[{lo:.2f},{min(hi, 1.0):.2f})"

    for mkey, *_ in _METRICS:
        for ax in all_results[0]['axes']:
            per_run = [r['metrics'][mkey]['by_axis'][ax['key']] for r in all_results]
            if ax['grid']:
                grids = [x['grid'] for x in per_run]
                for pi in range(len(grids[0])):
                    for si in range(len(grids[0][0])):
                        cells = [g[pi][si] for g in grids]
                        vals  = np.array([c['delta'] for c in cells], dtype=float)
                        allnan = bool(np.all(np.isnan(vals)))
                        table.add_data(
                            mkey, ax['key'], 'prob_std',
                            _bin_label(*cells[0]['p_range']), _bin_label(*cells[0]['s_range']),
                            None if allnan else float(np.nanmean(vals)),
                            None if allnan else float(np.nanstd(vals)),
                            sum(c['n'] for c in cells))
            else:
                for bt in test_lib._aggregate_by_t(
                        all_results,
                        lambda r, m=mkey, a=ax['key']: r['metrics'][m]['by_axis'][a]['by_t']):
                    table.add_data(mkey, ax['key'], 't',
                                   _bin_label(*bt['t_range']), '',
                                   bt['delta_mean'], bt['delta_std'], bt['n'])
    return table


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MGEval / MusPy musical-feature evaluation of a trained DIT "
                    "checkpoint: how much closer to the clean original the repair "
                    "moves each feature, versus the corrupted input.")
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to a saved .pt state-dict')
    parser.add_argument('--model_size', type=str, default='tiny',
                        choices=list(model_lib.PRESETS.keys()),
                        help='DIT preset size - must match the checkpoint (default: tiny)')
    parser.add_argument('--test_dir', type=str,
                        default=str(_REPO_ROOT / 'data' / 'aria-packed' / 'test.npy'),
                        help='Packed .npy (or folder of .txt) test set '
                             '(default: <repo>/data/aria-packed/test.npy)')
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--corruptor', type=str, default=None,
                        choices=list(test_lib._CORRUPTORS.keys()),
                        help='Corruption method override. Default: auto-detected from '
                             'the checkpoint directory name, exactly as test.py does.')
    parser.add_argument('--corruptor_variant', type=str, default=None,
                        help='Optional corruptor variant override (forwarded as variant=...)')
    parser.add_argument('--corruptor_sub_variant', type=str, default=None,
                        help='Optional corruptor sub-variant override (forwarded as match=...)')
    parser.add_argument('--no_augment', action='store_true', default=False,
                        help="Disable eval-time augmentation. By default the checkpoint's "
                             "training-time augmentation (its augs= filename tag) is re-applied, "
                             "matching test.py.")
    parser.add_argument('--runs', type=int, default=10,
                        help='Number of evaluation runs (default: 10). The report is printed '
                             'ONCE at the end as mean ± std across runs.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional fixed seed; run i uses seed+i.')
    parser.add_argument('--max_seqs', type=int, default=2000,
                        help='Score a random subset of this many test sequences (0 = all). '
                             'The subset is fixed across runs (--subset_seed), so only the '
                             'corruption draw varies. Default: 2000.')
    parser.add_argument('--subset_seed', type=int, default=42,
                        help='Seed for the --max_seqs subset draw (default: 42).')
    parser.add_argument('--verify', type=int, default=16,
                        help="Cross-check MusPy's pitch count / pitch range against MGEval's "
                             "own piano-roll implementations on this many sequences per run "
                             "(0 = off). Default: 16.")
    parser.add_argument('--no_wandb', action='store_true', default=False)
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Where to save results. Default: <repo>/eval_results/<ckpt>/musicality/')
    args = parser.parse_args()

    muspy, pretty_midi, lev, mgeval = _import_backends()
    print(f">> Backends: muspy {muspy.__version__} | pretty_midi {pretty_midi.__version__} "
          f"| MGEval (vendored) | rapidfuzz Levenshtein")

    # Corruptor: identical resolution logic to test.py, so this eval corrupts the
    # test set with the same forward process the checkpoint was trained on.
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

    if args.no_augment:
        augment, augment_opts = False, None
        print(">> Data augmentation: OFF (--no_augment)")
    else:
        detected_aug = test_lib._detect_augment(Path(args.checkpoint).name)
        if detected_aug is None:
            augment, augment_opts = False, None
            print(">> Data augmentation: OFF (no 'augs=' tag found in checkpoint name)")
        else:
            augment, augment_opts = detected_aug
            print(f">> Data augmentation: {'ON  ' + str([k for k, v in augment_opts.items() if v]) if augment else 'OFF (augs=none)'}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Device: {device}")

    log = (not args.no_wandb) and _WANDB_AVAILABLE
    if (not args.no_wandb) and not _WANDB_AVAILABLE:
        print(">> wandb not installed — skipping logging. Run: pip install wandb")
    if log:
        # Run name follows test.py's convention -- eval_<size>_<ckpt dir>-<ckpt
        # stem>_vs_<test set> -- with a 'musicality_eval' prefix so these runs
        # sort next to, but stay distinguishable from, the test.py 'eval_' runs
        # of the same checkpoint.
        ckpt_path = Path(args.checkpoint)
        gen_label = f"{ckpt_path.parent.name}-{ckpt_path.stem}"
        ref_label = "-".join(Path(args.test_dir).resolve().parts[-2:])
        wandb.init(
            project=WANDB_PROJECT, entity=WANDB_ENTITY,
            name=f"musicality_eval_{args.model_size}_{gen_label}_vs_{ref_label}",
            config={"checkpoint": args.checkpoint, "model_size": args.model_size,
                    "test_dir": args.test_dir, "runs": args.runs, "seed": args.seed,
                    "max_seqs": args.max_seqs, "subset_seed": args.subset_seed,
                    "verify": args.verify,
                    "corruptor": corruptor.__name__,
                    "corruptor_variant": corruptor_variant,
                    "corruptor_sub_variant": corruptor_sub_variant,
                    "corruptor_auto_detected": args.corruptor is None,
                    "augment": augment, "augment_opts": augment_opts},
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
                   else _REPO_ROOT / 'eval_results' / ckpt_stem / 'musicality')
    print(f">> Loaded: {args.checkpoint}")
    print(f">> Runs: {args.runs}  |  Seed: {'random each run' if args.seed is None else f'{args.seed}+i'}")
    print(f">> Output dir: {output_root}")

    extractor = FeatureExtractor(muspy, pretty_midi, mgeval)

    all_results = []
    for i in range(args.runs):
        if args.seed is not None:
            s = args.seed + i
            torch.manual_seed(s)
            np.random.seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
        print(f"\n-- Run {i + 1}/{args.runs}" +
              (f"  (seed={args.seed + i})" if args.seed is not None else "") + " --")
        results = evaluate_musicality(
            dit, args.test_dir, device, extractor, lev,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            corruptor=corruptor,
            corruptor_variant=corruptor_variant,
            corruptor_sub_variant=corruptor_sub_variant,
            augment=augment,
            augment_opts=augment_opts,
            max_seqs=args.max_seqs,
            subset_seed=args.subset_seed,
            verify=args.verify,
        )
        all_results.append(results)
        # Per-run numbers go to wandb (and to disk) instead of to the console --
        # same split as test.py, which prints only the aggregate report.
        if log:
            wandb.log(wandb_scalars(results, "runs/musicality"), step=i + 1)

    # One report, over all runs (no per-run tables) -- same convention as test.py.
    # Detailed breakdowns first, then the collected headline numbers last, so the
    # summary is what is left on screen at the end of a long run.
    run_tag = f"aggregate of {args.runs} runs" if args.runs > 1 else "1 run"
    print_musicality(all_results, run_tag)
    print_final_aggregate(all_results, run_tag)
    save_musicality(all_results, output_root)

    if log:
        agg = {}
        for k in _METRIC_KEYS:
            d  = np.array([r['metrics'][k]['delta']    for r in all_results], dtype=float)
            ec = np.array([r['metrics'][k]['err_corr'] for r in all_results], dtype=float)
            ep = np.array([r['metrics'][k]['err_pred'] for r in all_results], dtype=float)
            agg[f"agg/musicality/{k}/delta_mean"]         = float(np.nanmean(d))
            agg[f"agg/musicality/{k}/delta_std"]          = float(np.nanstd(d))
            agg[f"agg/musicality/{k}/err_corrupted_mean"] = float(np.nanmean(ec))
            agg[f"agg/musicality/{k}/err_predicted_mean"] = float(np.nanmean(ep))
        # Δ mean±std bar panel (test.py logs the same shape of chart for its
        # accuracy / mean_dist) + every breakdown cell as a browsable table.
        agg.update(meanstd_wandb_image(all_results, ckpt_stem))
        table = wandb_breakdown_table(all_results)
        if table is not None:
            agg["agg/musicality/by_corruption_type"] = table
        # Log past the per-run steps (1..runs) so the step stays monotonic.
        wandb.log(agg, step=args.runs + 1)
        wandb.finish()


if __name__ == '__main__':
    main()
