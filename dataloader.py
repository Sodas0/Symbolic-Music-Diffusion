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


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    # point at your actual data root
    dataset = SymbolicMusicDataset("./data/textro/test")
    loader = DataLoader(
        dataset,
        batch_size=100,
        shuffle=True,
        num_workers=0,
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
    )
    batch = next(iter(loader))
    print(batch['input_ids'].shape, batch['attention_mask'].shape)
