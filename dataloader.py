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
                 corruptor_sub_variant=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.corruptor = corruptor
        # Pre-build the optional kwargs once: only non-None entries are
        # forwarded, so corruptors that don't accept these params (MaskingCorruption,
        # UniformCorruption) keep their fixed two-arg call signature.
        self._corruptor_kwargs = {}
        if corruptor_variant is not None:
            self._corruptor_kwargs["variant"] = corruptor_variant
        if corruptor_sub_variant is not None:
            self._corruptor_kwargs["match"] = corruptor_sub_variant
    def __iter__(self):
        for batch in super().__iter__():
            # `original_ids` is the training target (the y the model is scored
            # against). Every corruptor returns it as its first element; the
            # current corruptors pass the input through unchanged, but a
            # corruptor may also transform the target itself (e.g. mistake
            # simulation, where the clean input becomes the target of a
            # mistake-corrupted sequence). The third return is the
            # prediction_mask (or None), passed straight through to
            # DIT.forward.
            original_ids, corrupt_ids, prediction_mask, t_vals = self.corruptor(
                batch['input_ids'], batch['attention_mask'],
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
