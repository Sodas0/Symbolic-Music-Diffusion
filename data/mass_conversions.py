"""Bulk conversion utilities for MAESTRO-style pipelines.

Each ``folder_*`` function takes an input directory and an output directory,
processing every matching file in the input folder. The ``partition_maestro``,
``partition_aria``, and ``standardize_note_count`` helpers handle dataset
setup.

Typical pipeline:

    partition_maestro(maestro_root, partitioned_root)
    for split in ("train", "test", "validation"):
        standardize_note_count(
            os.path.join(partitioned_root, split),
            os.path.join(segmented_root, split),
        )
        folder_midi_to_text(
            os.path.join(segmented_root, split),
            os.path.join(text_root, split),
            pad_to_length=256,
        )
"""

import csv
import glob
import os
import random
import shutil

from tqdm import tqdm

from data_augmentations import split_midi_by_notes
from data_conversions import (
    midi_to_structured_text,
    midi_to_wav,
    structured_text_to_midi,
)


def _list_midis(input_dir):
    return sorted(
        glob.glob(os.path.join(input_dir, "*.midi"))
        + glob.glob(os.path.join(input_dir, "*.mid"))
    )


def partition_maestro(input_dir, output_dir):
    """Partition the MAESTRO v3 dataset into train/test/validation folders.

    Reads ``maestro-v3.0.0.csv`` at the root of ``input_dir`` and copies each
    MIDI into ``output_dir/<split>/<basename>.midi`` based on the CSV's
    ``split`` column. Year subdirectories are flattened. Creates the output
    directories as needed.
    """
    csv_path = os.path.join(input_dir, "maestro-v3.0.0.csv")

    for split in ("train", "test", "validation"):
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    for row in tqdm(rows, desc="partitioning"):
        split = row["split"]
        src = os.path.join(input_dir, row["midi_filename"])
        dst = os.path.join(output_dir, split, os.path.basename(row["midi_filename"]))
        shutil.copy2(src, dst)


def partition_aria(input_dir, output_dir, test_fraction=0.05, validation_fraction=0.05, seed=42):
    """Partition the ARIA-MIDI dataset into train/test/validation folders.

    ARIA ships as ``<input_dir>/data/<shard>/<id>_<n>.mid`` with no official
    splits, so files are gathered recursively, shuffled with a seeded RNG, and
    randomly assigned: ``test_fraction`` to test, ``validation_fraction`` to
    validation, and the remainder to train. The three splits are disjoint
    slices of the shuffled list, so each file lands in exactly one split.
    Shard subdirectories are flattened (basenames are unique across shards);
    files are copied into ``output_dir/<split>/<basename>``.
    """
    midi_paths = sorted(
        glob.glob(os.path.join(input_dir, "**", "*.mid"), recursive=True)
        + glob.glob(os.path.join(input_dir, "**", "*.midi"), recursive=True)
    )
    if not midi_paths:
        raise FileNotFoundError(f"no MIDI files found under {input_dir}")

    random.Random(seed).shuffle(midi_paths)

    n = len(midi_paths)
    n_test = int(n * test_fraction)
    n_validation = int(n * validation_fraction)
    splits = {
        "test": midi_paths[:n_test],
        "validation": midi_paths[n_test : n_test + n_validation],
        "train": midi_paths[n_test + n_validation :],
    }

    for split, paths in splits.items():
        split_dir = os.path.join(output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        for src in tqdm(paths, desc=f"partitioning ({split})"):
            shutil.copy2(src, os.path.join(split_dir, os.path.basename(src)))


def standardize_note_count(input_dir, output_dir, notes_per_segment=256):
    """Split every MIDI in ``input_dir`` into fixed-note-count segments.

    Delegates to ``split_midi_by_notes`` from ``data_augmentations``;
    segments are written flat into ``output_dir``.
    """
    os.makedirs(output_dir, exist_ok=True)
    for midi_path in tqdm(_list_midis(input_dir), desc="splitting"):
        split_midi_by_notes(midi_path, output_dir, notes_per_segment=notes_per_segment)


def folder_midi_to_text(input_dir, output_dir, pad_to_length=0):
    """Convert every MIDI in ``input_dir`` to a Structured MIDI text file in
    ``output_dir``.

    If ``pad_to_length`` > 0, each text file is padded or truncated so it
    contains exactly that many lines (4 tokens per line, including the
    ``<EOS>``-only padding lines).
    """
    os.makedirs(output_dir, exist_ok=True)
    for midi_path in tqdm(_list_midis(input_dir), desc="midi -> text"):
        out_name = os.path.splitext(os.path.basename(midi_path))[0] + ".txt"
        out_path = os.path.join(output_dir, out_name)
        midi_to_structured_text(midi_path, out_path, pad_to_length=pad_to_length)


def folder_text_to_midi(input_dir, output_dir):
    """Decode every ``.txt`` Structured MIDI file in ``input_dir`` into a
    MIDI file in ``output_dir``. ``<EOS>`` padding lines are skipped."""
    os.makedirs(output_dir, exist_ok=True)
    text_files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    for txt_path in tqdm(text_files, desc="text -> midi"):
        out_name = os.path.splitext(os.path.basename(txt_path))[0] + ".midi"
        out_path = os.path.join(output_dir, out_name)
        structured_text_to_midi(txt_path, out_path)


def folder_midi_to_wav(input_dir, output_dir, sample_rate=44100, sf2_path=None):
    """Render every MIDI in ``input_dir`` to a WAV file in ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    for midi_path in tqdm(_list_midis(input_dir), desc="midi -> wav"):
        out_name = os.path.splitext(os.path.basename(midi_path))[0] + ".wav"
        out_path = os.path.join(output_dir, out_name)
        midi_to_wav(midi_path, out_path, sample_rate=sample_rate, sf2_path=sf2_path)


if __name__ == "__main__":
    partition_aria(
        "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/aria-midi-v1-deduped-ext",
        "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/aria-partitioned",
    )
    for partion in ["test", "validation", "train"]:
        standardize_note_count(
            "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/aria-partitioned/"+partion,
            "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/aria-standardized/"+partion
        )
    for partion in ["test", "validation", "train"]:
        folder_midi_to_text(
            "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/aria-standardized/"+partion,
            "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/aria-text/"+partion
        )

    # folder_midi_to_wav(
    #     "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/generated_midi",
    #     "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data/generated_wavs"
    # )