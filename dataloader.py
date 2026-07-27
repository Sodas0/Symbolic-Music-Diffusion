"""Dataloader skeleton for the symbolic-music diffusion model.

Produces batches of {'input_ids', 'attention_mask'} for the masked-diffusion
training loop. Fill in the TODOs to wire it up to the actual token files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import tokenizer


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
VOCAB_SIZE	= tokenizer.VOCAB_SIZE
PAD_ID		= tokenizer.PAD_ID
MASK_IDs	= tokenizer.MASK_IDs # mask order: pitch, velocity, duration, time-shift


# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------
def augment_batch(batch, attention_mask,
                  pitch_shift=True, velocity_shift=True, time_dilation=True,
                  pitch_range=12, velocity_range=2, dilation=0.1):
    """Per-sequence musical data augmentation on a CLEAN [B, S] token batch.

    Each sequence gets ONE independent random transform of each enabled kind
    (the same shift/factor is applied to every note in that sequence). Only real
    content tokens are touched -- PAD / mask / <NUL> sit outside the category
    windows and pass through unchanged. Category is read from the token value
    (bucketize), same scheme as the corruptors, so this is robust to layout.

    1. pitch_shift:    add a per-sequence integer in [-pitch_range, pitch_range]
       to every pitch (transpose). Clamped to the valid MIDI pitch range
       [0, 127]; notes at the extremes saturate rather than wrap.
    2. velocity_shift: add a per-sequence integer in [-velocity_range,
       velocity_range] to every velocity. Clamped to value [1, 127] -- NOT 0,
       since velocity 0 would effectively delete the note.
    3. time_dilation:  multiply every duration and time-shift by a per-sequence
       factor in [1 - dilation, 1 + dilation]. Because the duration/time-shift
       bins are NON-UNIFORM (20 ms / 100 ms / 1 s regions), this is done in
       seconds: token -> seconds (TIME_BINS) -> * factor -> re-bin. Re-binning
       uses STOCHASTIC rounding -- a value landing between grid points TIME_BINS[k]
       and TIME_BINS[k+1] rounds up with probability equal to its fractional
       position (unbiased in expectation), i.e. a weighted "random ceil/floor".
       Values past the top bin (20 s) saturate at it.

    Returns a new [B, S] LongTensor; `batch` is not modified.
    """
    B, S = batch.shape
    dev = batch.device
    out = batch.clone()

    p_lo, p_hi = tokenizer.PITCH_IDS_START + 1,      tokenizer.VELOCITY_IDS_START - 1
    v_lo, v_hi = tokenizer.VELOCITY_IDS_START + 1,   tokenizer.DURATION_IDS_START - 1
    starts = torch.tensor([p_lo, v_lo, tokenizer.DURATION_IDS_START + 1,
                           tokenizer.TIME_SHIFT_IDS_START + 1], device=dev)
    maxs = torch.tensor([v_hi, tokenizer.DURATION_IDS_START - 1,
                         tokenizer.TIME_SHIFT_IDS_START - 1, tokenizer.VOCAB_SIZE - 1], device=dev)
    cat_idx = (torch.bucketize(batch, starts, right=True) - 1).clamp_(min=0)
    valid = attention_mask.bool() & (batch >= starts[cat_idx]) & (batch <= maxs[cat_idx])

    if pitch_shift:
        shift = torch.randint(-pitch_range, pitch_range + 1, (B, 1), device=dev)
        m = valid & (cat_idx == 0)
        out = torch.where(m, (batch + shift).clamp(p_lo, p_hi), out) # Note: clamping should never occur since dataset uses real-piano notes (pitch values ~19-107 in MIDI)

    if velocity_shift:
        shift = torch.randint(-velocity_range, velocity_range + 1, (B, 1), device=dev)
        m = valid & (cat_idx == 1)
        out = torch.where(m, (batch + shift).clamp(v_lo, v_hi), out)

    if time_dilation:
        factor = torch.rand(B, 1, device=dev) * (2 * dilation) + (1 - dilation)   # [1-d, 1+d)
        time_bins = torch.tensor(tokenizer.TIME_BINS, dtype=torch.float32, device=dev)
        n = time_bins.numel()
        for c, start in ((2, tokenizer.DURATION_IDS_START),
                         (3, tokenizer.TIME_SHIFT_IDS_START)):
            m = valid & (cat_idx == c)
            bin_idx = (batch - (start + 1)).clamp(0, n - 1)          # garbage off-category, unused
            sec = time_bins[bin_idx] * factor                        # [B, S] scaled seconds
            # bracket [left, right] on the non-uniform grid; stochastic round within it
            right = torch.searchsorted(time_bins, sec.reshape(-1)).reshape(B, S).clamp(1, n - 1)
            left = right - 1
            frac = ((sec - time_bins[left]) / (time_bins[right] - time_bins[left])).clamp(0.0, 1.0)
            up = torch.rand(B, S, device=dev) < frac
            new_tok = (start + 1) + torch.where(up, right, left)
            out = torch.where(m, new_tok, out)

    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class SymbolicMusicDataset(Dataset):
    """One example per __getitem__: a single fixed-length sequence.

    ``source`` is either a folder of ``*.txt`` Structured MIDI files (one
    file per sequence, tokenized on the fly) or a packed ``.npy`` file from
    ``pack_dataset.py`` (shape [N, seq_len], uint16, PAD_ID-padded). The
    packed array is memory-mapped, so workers share the OS page cache
    instead of holding a copy each.

    Returns:
        input_ids:      LongTensor  [seq_len]   token ids, PAD-padded
        attention_mask: FloatTensor [seq_len]   1.0 at real tokens, 0.0 at PAD
    """

    def __init__(self, source: str | Path, seq_len: int = 1024):
        self.source  = Path(source)
        self.seq_len = seq_len
        if self.source.suffix == ".npy":
            self.packed = np.load(self.source, mmap_mode="r")
            self.files = None
        else:
            self.packed = None
            self.files = sorted(self.source.glob("*.txt"))

    def __len__(self) -> int:
        return len(self.files) if self.packed is None else self.packed.shape[0]

    def __getitem__(self, idx: int) -> dict:
        # load and tokenize the target file / packed row
        if self.packed is None:
            ids: torch.Tensor = tokenizer.tokenize(self.files[idx])
        else:
            ids = torch.from_numpy(self.packed[idx].astype(np.int64))

        # build attention_mask (1.0 for real tokens, 0.0 for PAD)
        attention_mask: torch.Tensor = torch.where(ids == PAD_ID, 0.0, 1.0)

        return {'input_ids': ids, 'attention_mask': attention_mask}


class SymbolicMusicDataloader(DataLoader):
    """
    Thin DataLoader wrapper that applies `corruptor` to each batch before
    yielding it. All other DataLoader kwargs (batch_size, shuffle, num_workers,
    pin_memory, drop_last, collate_fn, ...) pass through to the parent.

    Corruptors return (original_ids, corrupt_ids, prediction_mask, t_vals).
    The yielded batch carries `original_ids` -- the training target -- alongside
    the raw `input_ids` from the dataset. Train/test code should compare
    predictions against `original_ids`, not `input_ids`: the two are identical
    for the current pass-through corruptors, but a corruptor is free to define
    its own target (e.g. mistake simulation).

    `prediction_mask` is None for corruptors where the model scores every
    position (uniform / Gaussian / D3PM). MaskingCorruption returns its
    corruption mask there (1 = masked, predict; 0 = visible, copy through), and
    the mistake corruptor will return 0 at the velocity/duration slots of
    inserted notes so the model architecturally abstains where no ground truth
    exists. Positions with prediction_mask == 0 are forced to copy their input
    token, so their targets in `original_ids` must equal the corrupt input
    there.

    Optional `corruptor_variant` / `corruptor_sub_variant` are forwarded to the
    corruptor as `variant=` / `match=` kwargs whenever they are non-None. Used
    by `GaussianCorruptionDenseBase` to select the dense-Gaussian variant
    (D1 / D2) and, for D2, the H-curve target (`mask` / `uniform`). Plain
    corruptors (MaskingCorruption, UniformCorruption) accept neither kwarg, so
    leaving these as None keeps the existing fixed two-arg call signature.
    """

    def __init__(self, *args, corruptor, corruptor_variant=None,
                 corruptor_sub_variant=None, augment=False, augment_opts=None,
                 device=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.corruptor = corruptor
        # Compute device for augmentation + corruption. The DataLoader workers
        # always produce CPU tensors (CUDA in forked workers is unsafe); when a
        # `device` is given, each batch is moved there in the MAIN process
        # BEFORE augment/corrupt run, so that work happens on the GPU instead of
        # blocking the training loop on CPU. None -> run on the batch's native
        # (CPU) device, the original behavior. The corruptors are device-aware
        # (their D3PM/Gaussian transition-matrix caches are keyed by device), so
        # the first GPU batch builds the kernels on the GPU and later batches
        # reuse them.
        self.device = torch.device(device) if device is not None else None
        # Pre-build the optional kwargs once: only non-None entries are
        # forwarded, so corruptors that don't accept these params (MaskingCorruption,
        # UniformCorruption) keep their fixed two-arg call signature.
        self._corruptor_kwargs = {}
        if corruptor_variant is not None:
            self._corruptor_kwargs["variant"] = corruptor_variant
        if corruptor_sub_variant is not None:
            self._corruptor_kwargs["match"] = corruptor_sub_variant
        # Data augmentation: when `augment` is True, augment_batch() is applied
        # to each batch's clean input BEFORE corruption, so the corruptor's
        # target (original_ids) reflects the augmented data. Keep this OFF for
        # validation / test loaders -- augmentation is a training-only device.
        # `augment_opts` is forwarded to augment_batch (per-augmentation toggles
        # and ranges); default {} enables all three at their default ranges.
        self.augment = augment
        self.augment_opts = augment_opts or {}
    def __iter__(self):
        for batch in super().__iter__():
            input_ids = batch['input_ids']
            attn      = batch['attention_mask']
            # Move to the compute device FIRST (in the main process) so that
            # augmentation and corruption run on the GPU rather than on the CPU.
            # non_blocking overlaps with the previous step when the loader is
            # pinned (pin_memory=True). If self.device is None this is skipped
            # and everything stays on CPU (original behavior).
            if self.device is not None:
                input_ids = input_ids.to(self.device, non_blocking=True)
                attn      = attn.to(self.device, non_blocking=True)
            if self.augment:
                input_ids = augment_batch(input_ids, attn, **self.augment_opts)
            # `original_ids` is the training target (the y the model is scored
            # against). Every corruptor returns it as its first element; the
            # current corruptors pass the input through unchanged, but a
            # corruptor may also transform the target itself (e.g. mistake
            # simulation, where the clean input becomes the target of a
            # mistake-corrupted sequence). The third return is the
            # prediction_mask (or None), passed straight through to
            # DIT.forward.
            original_ids, corrupt_ids, prediction_mask, t_vals = self.corruptor(
                input_ids, attn,
                **self._corruptor_kwargs,
            )
            # Recompute the attention mask from the corruptor's target: a
            # corruptor may restructure the sequence (e.g. mistake-sim
            # insertions drop the original padding and add notes), making the
            # dataset's mask positionally stale. Only PAD is masked out --
            # every other token (including <NUL> mistake markers) is attended.
            attention_mask = torch.where(original_ids == PAD_ID, 0.0, 1.0)
            yield {
                **batch,
                'input_ids':       input_ids,   # augmented (unchanged if augment=False)
                'attention_mask':  attention_mask,
                'original_ids':    original_ids,
                'corrupt_ids':     corrupt_ids,
                'prediction_mask': prediction_mask,
                't_vals':          t_vals,
            }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import gaussian_corruptors

    # point at your actual data root
    dataset = SymbolicMusicDataset("./data/textro/test")
    loader = SymbolicMusicDataloader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
        corruptor=gaussian_corruptors.OGDiscreteGaussianCorruption,
    )
    batch = next(iter(loader))
    print(batch['input_ids'].shape,    batch['attention_mask'].shape)
    print(batch['corrupt_ids'].shape,  batch['t_vals'].shape)
    print(batch['t_vals'])
