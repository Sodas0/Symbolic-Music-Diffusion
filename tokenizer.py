"""Tokenizer skeleton for the symbolic-music diffusion model.

Maps a token-text file (one note per line, four space-separated tokens)
into a fixed-length LongTensor of integer ids suitable for the DIT
backbone. Fill in the TODOs to wire it up.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
PAD_TOKEN  = '<EOS>'
MISTAKE_TOKEN = '<NUL>'
# stoi / itos. Conventional order:
#   index 0       -> PAD
#   index 1       -> MISTAKE (<NUL>: marks inserted-note targets for the mistake
#                    corruptor; sits OUTSIDE every category content window so all
#                    corruptors pass it through untouched, like the MASK tokens)
#   then per category: <MASK> token followed by that category's content tokens
#   (pitches, velocities, durations, time-shifts)

TIME_BINS = np.concatenate([ # duration and time-shift bins
    np.linspace(0.0, 0.98, 50),    # Short:  50 tokens, 20 ms step
    np.linspace(1.0, 4.9,  40),    # Medium: 40 tokens, 100 ms step
    np.linspace(5.0, 20.0, 16),    # Long:   16 tokens, 1 s step
])
PITCH_BINS      = [p for p in range(128)]
VELOCITY_BINS   = [v for v in range(128)]

PAD_ID      = 0
MISTAKE_ID  = 1
MASK_IDs    = []
VOCAB_SIZE  = 2*len(TIME_BINS) + len(PITCH_BINS) + len(VELOCITY_BINS) + 1 + 4 + 1 # 1 for pad 4 for masks 1 for mistake


stoi: dict[str, int] = {}
itos: dict[int, str] = {}

# Reserve special tokens
reserved = 0
stoi[PAD_TOKEN] = PAD_ID
itos[PAD_ID] = PAD_TOKEN

stoi[MISTAKE_TOKEN] = MISTAKE_ID
itos[MISTAKE_ID] = MISTAKE_TOKEN
reserved += 2

PITCH_IDS_START = reserved
stoi["<pMASK>"] = PITCH_IDS_START # add the pitch mask token at the start of the pitch vocab partition
itos[PITCH_IDS_START] = "<pMASK>"
MASK_IDs.append(PITCH_IDS_START)
for i in range(len(PITCH_BINS)):
    pitch_idx = reserved + i + 1 # +1 for mask
    stoi[f"PITCH_{PITCH_BINS[i]}"] = pitch_idx
    itos[pitch_idx] = f"PITCH_{PITCH_BINS[i]}"
reserved += len(PITCH_BINS) + 1 

VELOCITY_IDS_START = reserved
stoi["<vMASK>"] = VELOCITY_IDS_START
itos[VELOCITY_IDS_START] = "<vMASK>"
MASK_IDs.append(VELOCITY_IDS_START)
for i in range(len(VELOCITY_BINS)):
    vel_idx = reserved + i + 1
    stoi[f"VELOCITY_{VELOCITY_BINS[i]}"] = vel_idx
    itos[vel_idx] = f"VELOCITY_{VELOCITY_BINS[i]}"
reserved += len(VELOCITY_BINS) + 1

DURATION_IDS_START = reserved
stoi["<dMASK>"] = DURATION_IDS_START
itos[DURATION_IDS_START] = "<dMASK>"
MASK_IDs.append(DURATION_IDS_START)
for i in range(len(TIME_BINS)):
    duration_idx = reserved + i + 1
    stoi[f"DURATION_{i}"] = duration_idx
    itos[duration_idx] = f"DURATION_{i}"
reserved += len(TIME_BINS) + 1

TIME_SHIFT_IDS_START = reserved
stoi["<tMASK>"] = TIME_SHIFT_IDS_START
itos[TIME_SHIFT_IDS_START] = "<tMASK>"
MASK_IDs.append(TIME_SHIFT_IDS_START)
for i in range(len(TIME_BINS)):
    time_shift_idx = reserved + i + 1
    stoi[f"TIME_SHIFT_{i}"] = time_shift_idx
    itos[time_shift_idx] = f"TIME_SHIFT_{i}"
reserved += len(TIME_BINS) + 1


# print(len(stoi))
# print(f"{PITCH_IDS_START}: {itos[PITCH_IDS_START]}. One after: {itos[PITCH_IDS_START+1]}")
# print(f"{DURATION_IDS_START}: {itos[DURATION_IDS_START]}. One after: {itos[DURATION_IDS_START+1]}")


# ---------------------------------------------------------------------------
# Encode / decode
# ---------------------------------------------------------------------------
def encode(tokens: list[str]) -> list[int]:
    """String tokens -> integer ids. Unknown tokens should raise."""
    ids = [stoi[i] for i in tokens]
    return ids


def decode(ids: list[int] | torch.Tensor) -> list[str]:
    """Integer ids -> string tokens (inverse of encode, ignoring PAD)."""
    tokens = [itos[i] for i in ids]
    return tokens


# ---------------------------------------------------------------------------
# File-level tokenize
# ---------------------------------------------------------------------------
def tokenize(path: str | Path, seq_len: int = 1024) -> torch.Tensor:
    """Load one token-text file and return a LongTensor of shape [seq_len].

    Pads with PAD_ID on the right; truncates from the right if too long.
    """
    path = Path(path)
    # read the file, split into tokens, encode -> ids
    with open(path, "r") as f: # Read file
        text = f.read()
    tokens = text.split() # Split on ' ' and '\n '
    ids = encode(tokens)

    # pad or truncate to seq_len
    if len(ids) != seq_len:
        assert len(ids) == seq_len, f"ERROR: {path} file has length {len(ids)}, should be {seq_len}"
   
    out = torch.tensor(ids, dtype=torch.long)
    return out


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    # TODO: point at a real token-text file
    sample_path = Path('./data/textro/train').glob('*.txt').__next__()
    ids = tokenize(sample_path, seq_len=1024)
    print(f'>> vocab size: {VOCAB_SIZE}  (PAD={PAD_ID})  MASK={MASK_IDs}')
    print(f'>> ids:        {tuple(ids.shape)}  dtype={ids.dtype}')
    print(f'>> first 16:   {ids[:16].tolist()}')
    print(ids)
