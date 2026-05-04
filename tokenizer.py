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
MASK_TOKENS = ['<pMASK>', '<vMASK>', '<dMASK>', '<tMASK>'] # We use a different mask for each note attribute


# stoi / itos. Conventional order:
#   index 0       -> PAD
#   index 1       -> MASK
#   ...           -> content tokens (pitches, velocities, durations, time-shifts)

TIME_BINS = np.concatenate([ # duration and time-shift bins
    np.linspace(0.0, 0.98, 50),    # Short:  50 tokens, 20 ms step
    np.linspace(1.0, 4.9,  40),    # Medium: 40 tokens, 100 ms step
    np.linspace(5.0, 20.0, 16),    # Long:   16 tokens, 1 s step
])
PITCH_BINS      = [p for p in range(128)]
VELOCITY_BINS   = [p for p in range(128)]

PAD_ID      = 0
MASK_IDs    = [i+1 for i in range(len(MASK_TOKENS))]
VOCAB_SIZE  = 1 + len(MASK_IDs) + 2*len(TIME_BINS) + len(PITCH_BINS) + len(VELOCITY_BINS)


stoi: dict[str, int] = {}
itos: dict[int, str] = {}

# Reserve special tokens
reserved = 0
stoi[PAD_TOKEN] = PAD_ID
itos[PAD_ID] = PAD_TOKEN

for i in range(len(MASK_TOKENS)):
    stoi[MASK_TOKENS[i]] = MASK_IDs[i]
    itos[MASK_IDs[i]] = MASK_TOKENS[i]
reserved += 1 + len(MASK_TOKENS)

# Add pitch and velocity values (happens to work nicely since both have same number of elements)
num_pitch_vel_vals = len(PITCH_BINS) if len(PITCH_BINS) == len(VELOCITY_BINS) else "Error"
for i in range(num_pitch_vel_vals):
    pitch_idx = reserved + i
    stoi[f"PITCH_{PITCH_BINS[i]}"] = pitch_idx # don't really need to index into PITCH_BINS here, done for clarity
    itos[pitch_idx] = f"PITCH_{PITCH_BINS[i]}"

    vel_idx = reserved + len(PITCH_BINS) + i
    stoi[f"VELOCITY_{VELOCITY_BINS[i]}"] = vel_idx
    itos[vel_idx] = f"VELOCITY_{VELOCITY_BINS[i]}"

reserved += len(PITCH_BINS) + len(VELOCITY_BINS)

num_time_vals = len(TIME_BINS)
for i in range(len(TIME_BINS)):
    duration_val = TIME_BINS[i]
    duration_idx = reserved + i
    stoi[f"DURATION_{i}"] = duration_idx
    itos[duration_idx] = f"DURATION_{i}"

    time_shift_val = TIME_BINS[i]
    time_shift_idx = reserved + len(TIME_BINS) + i
    stoi[f"TIME_SHIFT_{i}"] = time_shift_idx
    itos[time_shift_idx] = f"TIME_SHIFT_{i}"

print(len(stoi))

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
    print(f'>> vocab size: {VOCAB_SIZE}  (PAD={PAD_ID}, MASK={MASK_IDs})')
    print(f'>> ids:        {tuple(ids.shape)}  dtype={ids.dtype}')
    print(f'>> first 16:   {ids[:16].tolist()}')
    print(ids)
