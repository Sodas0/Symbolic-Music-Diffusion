"""Dataloader skeleton for the symbolic-music diffusion model.

Produces batches of {'input_ids', 'attention_mask'} for the masked-diffusion
training loop. Fill in the TODOs to wire it up to the actual token files.
"""

from __future__ import annotations

from pathlib import Path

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

    Returns:
        input_ids:      LongTensor  [seq_len]   token ids, PAD-padded
        attention_mask: FloatTensor [seq_len]   1.0 at real tokens, 0.0 at PAD
    """

    def __init__(self, folder: str | Path, seq_len: int = 1024):
        self.folder  = Path(folder)
        self.seq_len = seq_len
        self.files = sorted(self.folder.glob("*.txt"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        # load and tokenize the target file
        ids: torch.Tensor = tokenizer.tokenize(self.files[idx])

        # build attention_mask (1.0 for real tokens, 0.0 for PAD)
        attention_mask: torch.Tensor = torch.where(ids == PAD_ID, 0.0, 1.0)

        return {'input_ids': ids, 'attention_mask': attention_mask}


class SymbolicMusicDataloader(DataLoader):
    """
    Thin DataLoader wrapper that applies `corruptor` to each batch before
    yielding it. All other DataLoader kwargs (batch_size, shuffle, num_workers,
    pin_memory, drop_last, collate_fn, ...) pass through to the parent.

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
        # MaskingCorruption's second return is the per-position corruption mask
        # (meant to be passed straight through to the model as `prediction_mask`).
        # All other corruptors return `abs_delta_sums` there and want
        # `prediction_mask=None` -- the model scores every position because at
        # inference time there's no oracle telling it which tokens were perturbed.
        # Compared by name to avoid a circular `import corruptors` here.
        self._is_masking = corruptor.__name__ == 'MaskingCorruption'

    def __iter__(self):
        for batch in super().__iter__():
            corrupt_ids, second, t_vals = self.corruptor(
                batch['input_ids'], batch['attention_mask'],
                **self._corruptor_kwargs,
            )
            if self._is_masking:
                prediction_mask, abs_delta_sums = second, None
            else:
                prediction_mask, abs_delta_sums = None, second
            yield {
                **batch,
                'corrupt_ids':     corrupt_ids,
                'abs_delta_sums':  abs_delta_sums,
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
