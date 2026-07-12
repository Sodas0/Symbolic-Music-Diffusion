"""Pack folders of Structured MIDI text files into single tokenized .npy files.

Each split folder of ``*.txt`` files (one 4-token line per note) is encoded
with the project tokenizer into a ``[num_sequences, seq_len]`` uint16 array,
right-padded with ``PAD_ID`` — this also repairs text files that were written
without ``pad_to_length`` and are shorter than ``seq_len`` tokens. Alongside
each ``<split>.npy`` a ``<split>_files.json`` records the source basenames in
row order so any row can be traced back to its segment.

Encoding is parallelized across CPU cores: the sorted file list is cut into
contiguous chunks, worker processes encode each chunk and write it directly
into the shared output ``.npy`` via a memmap (disjoint row ranges, so no
locking is needed and row order stays deterministic regardless of which
worker finishes first).

Default paths are anchored to this file's own directory (``data/``), so it can
be run from anywhere:

    python data/pack_dataset.py
    python data/pack_dataset.py --splits validation          # single split
    python data/pack_dataset.py --workers 8                  # cap the pool
    python data/pack_dataset.py --text_root ./data/aria-text --out_root ./data/aria-packed
"""

import argparse
import glob
import json
import multiprocessing
import os
import sys

import numpy as np
from tqdm import tqdm

# Project root on sys.path so we can import the in-repo tokenizer.
# (Also runs in each worker under spawn/forkserver start methods, which
# re-import this module.)
_DATA_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_DATA_DIR)
sys.path.insert(0, _REPO_ROOT)

import tokenizer

SEQ_LEN = 1024
CHUNK_FILES = 512  # files per worker task


def _encode_chunk(task):
    """Worker: encode one contiguous chunk of files and write it into the
    shared output memmap at its assigned row range. Returns rows written.

    Rows are fully overwritten (the local chunk is PAD-prefilled), and chunks
    cover disjoint [start, start+len) ranges, so concurrent workers never
    touch the same bytes.
    """
    out_path, paths, start, seq_len = task
    chunk = np.full((len(paths), seq_len), tokenizer.PAD_ID, dtype=np.uint16)
    for i, path in enumerate(paths):
        with open(path) as f:
            ids = tokenizer.encode(f.read().split())
        if len(ids) > seq_len:
            raise ValueError(f"{path} has {len(ids)} tokens, exceeds seq_len={seq_len}")
        chunk[i, : len(ids)] = ids
    out = np.lib.format.open_memmap(out_path, mode="r+")
    out[start : start + len(paths)] = chunk
    out.flush()
    del out
    return len(paths)


def pack_split(text_dir, out_prefix, seq_len=SEQ_LEN, workers=None):
    """Encode every ``.txt`` in ``text_dir`` into one uint16 array, in parallel.

    Writes ``<out_prefix>.npy`` (shape [N, seq_len], PAD_ID-padded) and
    ``<out_prefix>_files.json`` (row-order source basenames).

    workers: process count (default: all cores). ``workers=1`` runs serially
    in-process (no pool), which is handy for debugging.
    """
    files = sorted(glob.glob(os.path.join(text_dir, "*.txt")))
    if not files:
        raise FileNotFoundError(f"no .txt files found in {text_dir}")

    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    out_path = out_prefix + ".npy"
    # Pre-size the output .npy on disk; workers memmap it and fill their rows.
    out = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.uint16, shape=(len(files), seq_len)
    )
    del out  # workers open their own handles; every row is chunk-covered

    tasks = [
        (out_path, files[s : s + CHUNK_FILES], s, seq_len)
        for s in range(0, len(files), CHUNK_FILES)
    ]

    if workers == 1:
        with tqdm(total=len(files), desc=f"packing {text_dir}") as pbar:
            for task in tasks:
                pbar.update(_encode_chunk(task))
    else:
        with multiprocessing.Pool(processes=workers) as pool:
            with tqdm(total=len(files), desc=f"packing {text_dir}") as pbar:
                for n_done in pool.imap_unordered(_encode_chunk, tasks):
                    pbar.update(n_done)

    with open(out_prefix + "_files.json", "w") as f:
        json.dump([os.path.basename(p) for p in files], f)
    return (len(files), seq_len)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text_root", type=str,
                        default=os.path.join(_DATA_DIR, "aria-text"),
                        help="Root folder holding one subfolder of .txt files per split")
    parser.add_argument("--out_root", type=str,
                        default=os.path.join(_DATA_DIR, "aria-packed"),
                        help="Output folder for <split>.npy files")
    parser.add_argument("--splits", type=str, nargs="+",
                        default=["validation", "test", "train"])
    parser.add_argument("--seq_len", type=int, default=SEQ_LEN)
    parser.add_argument("--workers", type=int, default=None,
                        help="Worker processes (default: all CPU cores; 1 = serial)")
    args = parser.parse_args()

    for split in args.splits:
        shape = pack_split(
            os.path.join(args.text_root, split),
            os.path.join(args.out_root, split),
            seq_len=args.seq_len,
            workers=args.workers,
        )
        print(f"{split}: {shape[0]} sequences x {shape[1]} tokens")
