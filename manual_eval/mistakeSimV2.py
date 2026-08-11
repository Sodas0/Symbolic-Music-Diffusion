"""Apply MistakeSimCorruptionV2 corruption to a single file, from the command line.

Takes a MIDI (.mid/.midi) or SME (Structured MIDI Encoding, .txt) input file, a
set of corruption parameters (one per V2 corruption dimension), and an output
directory. Runs the V2 forward corruption process with those parameters and
writes the corrupted result into the output directory as:

    <name>.txt          faithful SME text (keeps every <NUL> insertion/deletion
                        marker; round-trips back to the exact tokens)
    <name>.mid          rendered MIDI (deletions folded into timing by default)
    <name>.wav          rendered audio
    <name>.params.json  the exact corruption parameters used (+ the raw 10-dim
                        t_val vector and other reproduction metadata)

<name> defaults to '<input-stem>_corrupted' (override with --name).

The ten corruption knobs map onto the V2 conditioning layout
    [p_pitch, p_vel, p_dur, p_shift, std_pitch, std_vel, std_dur, std_shift,
     insert, delete]
as: pp/pstd -> pitch prob/std, vp/vstd -> velocity, dp/dstd -> duration,
tp/tstd -> time_shift, i -> insertion rate, d -> deletion rate. The `p*` knobs
are per-category substitution PROBABILITIES (how often a note attribute is
changed); the `*std` knobs are Gaussian jump widths in category-fraction units
(how far it moves). All default to 0 (no corruption on that axis).

This is the corruption half of the manual-eval pair; mistakeSimV2Predictions.py
is the model half (feed a corrupted file back through a trained model).

Example:
    python manual_eval/mistakeSimV2.py \
        data/aria-text/test/000002_0__seg0000.txt \
        manual_eval/out/ \
        --pp 0.15 --pstd 0.05 --tp 0.2 --tstd 0.1 --i 0.1 --d 0.1 --seed 42
"""

import argparse
import json
from pathlib import Path

import manual_eval_common as C


def main() -> None:
    p = argparse.ArgumentParser(
        description="Apply MistakeSimCorruptionV2 to one MIDI/SME file and render "
                    "the corrupted result to .txt/.mid/.wav (+ a params .json).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('input_file', type=str,
                   help="Input file to corrupt: a .mid/.midi MIDI file or a .txt "
                        "SME (Structured MIDI Encoding) file.")
    p.add_argument('output_dir', type=str,
                   help="Directory to write the corrupted artifacts into.")

    C.add_corruption_knob_args(p)

    p.add_argument('--name', type=str, default=None,
                   help="Output basename (without extension). "
                        "Default: '<input-stem>_corrupted'.")
    p.add_argument('--seq_len', type=int, default=1024,
                   help="Sequence length the input is padded/truncated to before "
                        "corruption. Must be a multiple of 4 (4 tokens per note). "
                        "The default (1024) matches the tiny/small/medium model "
                        "context and leaves PAD room for inserted notes -- with "
                        "no PAD room, insertions push notes off the end.")
    p.add_argument('--seed', type=int, default=None,
                   help="RNG seed so the random corruption is reproducible.")
    p.add_argument('--no_compact_nul', action='store_true',
                   help="MIDI/WAV render only: do NOT fold a deleted note's time "
                        "into the previous note (the <NUL> notes are just skipped, "
                        "so the audio shortens). The .txt always keeps every <NUL> "
                        "marker. Off by default (default folds, preserving timing).")
    p.add_argument('--program', type=int, default=0,
                   help="General MIDI program (instrument) for rendering.")
    p.add_argument('--sample_rate', type=int, default=44100)
    p.add_argument('--sf2', type=str, default=None,
                   help="SoundFont (.sf2) for WAV rendering; default auto-detects a "
                        "system GM SoundFont, else falls back to sine synthesis.")
    args = p.parse_args()

    if args.seq_len % 4 != 0:
        p.error(f"--seq_len must be a multiple of 4 (got {args.seq_len}).")

    C.seed_everything(args.seed)
    device = C.pick_device()      # CPU is fine here (no model); GPU used if present

    input_file = Path(args.input_file)
    if not input_file.is_file():
        raise SystemExit(f">> Input file not found: {input_file}")
    output_dir = Path(args.output_dir)
    stem = input_file.stem
    basename = args.name if args.name else f"{stem}_corrupted"

    knobs = C.knobs_from_args(args)
    compact = not args.no_compact_nul

    # Load the clean input and run the V2 forward corruption.
    ids, attn = C.load_input_ids(input_file, args.seq_len, device)
    t_vals = C.build_tvals(knobs, device)
    # V2 returns (target, corrupted, prediction_mask, t_vals). We render the
    # CORRUPTED sequence -- what a model would receive as input.
    _target, corrupt_ids, prediction_mask, t_vals_out = C.MistakeSimCorruptionV2(
        ids, attn, t_val=t_vals)

    written = C.render(corrupt_ids, output_dir, basename,
                       args.program, args.sample_rate, args.sf2, compact)

    # Params manifest: the human-readable knobs the user asked to record, plus
    # the raw t_val vector and enough metadata to reproduce this corruption.
    manifest = {
        'script':                'mistakeSimV2.py',
        'corruptor':             'MistakeSimCorruptionV2',
        'input_file':            str(input_file.resolve()),
        'output_basename':       basename,
        'seq_len':               args.seq_len,
        'seed':                  args.seed,
        'corruption_parameters': C.knobs_readable(knobs),
        'knobs_flat':            knobs,
        't_val_layout':          C.TVAL_LAYOUT,
        't_vals':                t_vals_out.reshape(-1).tolist(),
        'compact_nul_render':    compact,
        'outputs':               written,
    }
    manifest_path = output_dir / f"{basename}.params.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f">> wrote {manifest_path.name} (corruption parameters)")
    print(f"\n>> Done. Corrupted artifacts written to {output_dir}")


if __name__ == '__main__':
    main()
