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
# TODO: define / import the vocab. The diffusion training expects:
#   - VOCAB_SIZE: int
#   - PAD_ID:     int  (positions where attention_mask = 0)
#   - MASK_ID:    int  (absorbing-state token used by q_xt)

# Total tokens: 128 pitch + 128 velocity + 106 duration + 106 timeshift + 1 pad (EOS)
# Vocab size = 469

VOCAB_SIZE: int = ...
PAD_ID:     int = ...
MASK_ID:    int = ...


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
        self.files = sorted(folder.glob(f"*.txt"))
        self.tokenizer = tokenizer.tokenize(, self.seq_len)


    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        # TODO: load and tokenize the file at self.files[idx]
        ids: torch.Tensor = ...

        # TODO: pad or truncate to self.seq_len
        # TODO: build attention_mask (1.0 for real tokens, 0.0 for PAD)
        attention_mask: torch.Tensor = ...

        return {'input_ids': ids, 'attention_mask': attention_mask}


# ---------------------------------------------------------------------------
# Loader factory
# ---------------------------------------------------------------------------
def make_dataloader(
    split: str,                # 'train' | 'validation' | 'test'
    seq_len: int,
    batch_size: int,
    *,
    data_root: str | Path,
    num_workers: int = 2,
    shuffle: bool | None = None,
) -> DataLoader:
    folder = Path(data_root) / split
    dataset = SymbolicMusicDataset(folder, seq_len=seq_len)
    if shuffle is None:
        shuffle = (split == 'train')
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=(split == 'train'),
        pin_memory=torch.cuda.is_available(),
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    # TODO: point at your actual data root
    loader = make_dataloader(
        'train', seq_len=512, batch_size=2,
        data_root='./data', num_workers=0,
    )
    batch = next(iter(loader))
    print(batch['input_ids'].shape, batch['attention_mask'].shape)
