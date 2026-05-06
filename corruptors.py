import tokenizer
import dataloader

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset



def MaskingCorruption(batch, attention_masks, mask_ids, pad_id, corruption_distribution = 'uniform'):
    batch_size = batch.shape[0]

    if corruption_distribution == 'uniform':
        corruption_amounts = torch.rand(batch_size, device=batch.device)

    token_count = attention_masks.sum(dim = 1)

    num_to_corrupt = torch.ceil(corruption_amounts*token_count)

    shuffled = [torch.randperm(int(token_count[i]), device=batch.device) for i in range(batch_size)]
    num_to_corrupt = num_to_corrupt.long()

    corrupt_batch = batch.clone()
    corruption_mask = torch.zeros_like(batch, dtype=torch.bool)
    mask_ids_tensor = torch.tensor(mask_ids, device=batch.device) # maps each position to its correct mask token

    for i in range(batch_size):
        indices = shuffled[i][:num_to_corrupt[i]]
        attr_types = indices % 4 # 0=pitch, 1=vel, 2=duration, 3=timeshift
        corrupt_batch[i, indices] = mask_ids_tensor[attr_types]
        corruption_mask[i, indices] = True

    return corrupt_batch, corruption_mask


def TokenReplacementCorruption(batch, attention_masks, mask_ids, pad_id, corruption_distribution='uniform'):
    # TODO
    pass



# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dataset = dataloader.SymbolicMusicDataset("./data/textro/test")
    loader = DataLoader(
        dataset,
        batch_size=5,
        shuffle=True,
        num_workers=0,
        drop_last=False, # Use for train not otherwise
        pin_memory=torch.cuda.is_available(),
    )
    batch = next(iter(loader))
    print(batch['input_ids'], batch['attention_mask'].shape)
    print(batch['input_ids'].shape, batch['attention_mask'].shape)
    corruptor = MaskingCorruption

    print(corruptor(batch['input_ids'], batch['attention_mask'], tokenizer.MASK_IDs, tokenizer.PAD_ID))
