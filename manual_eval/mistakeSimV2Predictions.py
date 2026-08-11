"""Run a file through a MistakeSim-V2-trained model, from the command line.

Takes a trained DIT checkpoint (assumed trained on MistakeSimCorruptionV2), a
MIDI (.mid/.midi) or SME (.txt) input file, an output directory, and a set of
corruption parameters. The input file is fed to the model AS-IS (treated as the
already-corrupted sequence the model should restore) and the parameters are fed
as the model's per-token conditioning (telling it how corrupted the input is).
The model's denoised prediction is written into the output directory as:

    <name>.txt          faithful SME text (keeps every <NUL> marker the model
                        predicts; round-trips back to the exact tokens)
    <name>.mid          rendered MIDI
    <name>.wav          rendered audio
    <name>.params.json  the conditioning parameters + model / decoding metadata

<name> defaults to '<input-stem>_predicted' (override with --name).

This is the model half of the manual-eval pair: pipe a corrupted file produced
by mistakeSimV2.py (with some parameters) back through the model here (with the
SAME parameters) to hear the model's restoration.

The ten conditioning knobs map onto the V2 layout
    [p_pitch, p_vel, p_dur, p_shift, std_pitch, std_vel, std_dur, std_shift,
     insert, delete]
as: pp/pstd -> pitch, vp/vstd -> velocity, dp/dstd -> duration,
tp/tstd -> time_shift, i -> insert, d -> delete. All default to 0.

By default (--refining_steps 0) the prediction is a single DIRECT pass. With R
refining steps the model makes R+1 passes: the conditioning is decremented from
the given levels toward 0 in equal steps and the model is re-run on its previous
prediction each pass (no re-corruption between passes). NULs are handled
identically to a direct prediction (never stripped).

Note on the prediction mask (--prediction_mask): pass a (seq_len//4) x 4 CSV --
one row per note, columns [pitch, velocity, duration, time_shift]. A cell of 0
LOCKS that slot (the model copies the input token through unchanged); a cell of 1
lets the model predict it (the default when no CSV is given -- every slot free).
Use 0s to hold chosen notes/attributes fixed through the denoising.

Example:
    python manual_eval/mistakeSimV2Predictions.py \
        saved_models/tiny/MistakeSimCorruptionV2/ \
        manual_eval/out/000002_0__seg0000_corrupted.txt \
        manual_eval/out/ \
        --pp 0.15 --pstd 0.05 --tp 0.2 --tstd 0.1 --i 0.1 --d 0.1
"""

import argparse
import json
from pathlib import Path

import manual_eval_common as C


def main() -> None:
    p = argparse.ArgumentParser(
        description="Feed a MIDI/SME file + V2 conditioning parameters through a "
                    "trained MistakeSim-V2 model and render the prediction to "
                    ".txt/.mid/.wav (+ a params .json).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('model', type=str,
                   help="Path to a .pt checkpoint, or a directory of them "
                        "(newest is used). Assumed trained on MistakeSimCorruptionV2.")
    p.add_argument('input_file', type=str,
                   help="Input file to run through the model: a .mid/.midi MIDI file "
                        "or a .txt SME file (e.g. a corrupted file from mistakeSimV2.py).")
    p.add_argument('output_dir', type=str,
                   help="Directory to write the prediction artifacts into.")

    C.add_corruption_knob_args(p)

    p.add_argument('--name', type=str, default=None,
                   help="Output basename (without extension). "
                        "Default: '<input-stem>_predicted' (with an '_r<R>' tag "
                        "when --refining_steps R>0).")
    p.add_argument('--refining_steps', type=int, default=0, metavar='R',
                   help="Refinement passes. 0 (default) = a single DIRECT prediction. "
                        "R>0 = R extra passes (R+1 total): decrement the conditioning "
                        "from the given levels toward 0 in equal steps, re-running the "
                        "model on its previous prediction each pass. NULs are handled "
                        "the same as a direct prediction.")
    p.add_argument('--prediction_mask', type=str, default=None, metavar='CSV',
                   help="Optional (seq_len//4) x 4 CSV, one row per note with columns "
                        "[pitch, velocity, duration, time_shift]. A cell of 0 LOCKS "
                        "that slot (model copies the input token through unchanged); "
                        "1 lets the model predict it. Default: no mask (predict every "
                        "slot).")
    p.add_argument('--temperature', type=float, default=0.0,
                   help="Prediction softmax temperature; 0 = greedy argmax.")
    p.add_argument('--model_size', type=str, default=None,
                   choices=list(C.model_lib.PRESETS.keys()),
                   help="DIT preset. Default: auto-detected from the checkpoint path "
                        "(saved_models/<size>/<corruptor>/...), else 'tiny'.")
    p.add_argument('--seed', type=int, default=None,
                   help="RNG seed (affects sampling temperature / ancestral re-noise).")
    p.add_argument('--no_compact_nul', action='store_true',
                   help="MIDI/WAV render only: do NOT fold a deleted/removed note's "
                        "time into the previous note (skips <NUL> notes, shortening "
                        "the audio). The .txt always keeps every <NUL> marker.")
    p.add_argument('--program', type=int, default=0,
                   help="General MIDI program (instrument) for rendering.")
    p.add_argument('--sample_rate', type=int, default=44100)
    p.add_argument('--sf2', type=str, default=None,
                   help="SoundFont (.sf2) for WAV rendering; default auto-detects a "
                        "system GM SoundFont, else falls back to sine synthesis.")
    args = p.parse_args()

    C.seed_everything(args.seed)
    device = C.pick_device()
    print(f">> Device: {device}")

    input_file = Path(args.input_file)
    if not input_file.is_file():
        raise SystemExit(f">> Input file not found: {input_file}")
    output_dir = Path(args.output_dir)
    stem = input_file.stem

    knobs = C.knobs_from_args(args)
    compact = not args.no_compact_nul

    # Load the model (fixes seq_len + the 10-dim V2 conditioning width).
    model, seq_len, model_info = C.load_model(args.model, args.model_size, device)

    # Feed the input file AS the model's (corrupted) input; params -> conditioning.
    ids, attn = C.load_input_ids(input_file, seq_len, device)
    t_vals = C.build_tvals(knobs, device)

    prediction_mask = None
    if args.prediction_mask:
        pm_path = Path(args.prediction_mask)
        if not pm_path.is_file():
            raise SystemExit(f">> prediction-mask CSV not found: {pm_path}")
        prediction_mask = C.load_prediction_mask_csv(pm_path, seq_len, device)

    refining = max(0, args.refining_steps)
    print(f">> prediction method: "
          f"{'direct (single pass)' if refining == 0 else f'{refining} refining step(s) -> {refining + 1} passes'}")
    preds = C.predict(model, ids, t_vals, attn, prediction_mask, refining, args.temperature)
    tag = f"_r{refining}" if refining > 0 else ""

    basename = args.name if args.name else f"{stem}_predicted{tag}"
    written = C.render(preds, output_dir, basename,
                       args.program, args.sample_rate, args.sf2, compact)

    manifest = {
        'script':                'mistakeSimV2Predictions.py',
        'corruptor':             'MistakeSimCorruptionV2',
        'input_file':            str(input_file.resolve()),
        'output_basename':       basename,
        'model':                 model_info,
        'refining_steps':        refining,
        'model_passes':          refining + 1,
        'temperature':           args.temperature,
        'prediction_mask':       (str(Path(args.prediction_mask).resolve())
                                  if args.prediction_mask else None),
        'prediction_mask_locked_slots': (int((prediction_mask == 0).sum())
                                         if prediction_mask is not None else 0),
        'corruption_parameters': C.knobs_readable(knobs),
        'knobs_flat':            knobs,
        't_val_layout':          C.TVAL_LAYOUT,
        't_vals':                t_vals.reshape(-1).tolist(),
        'compact_nul_render':    compact,
        'outputs':               written,
    }
    manifest_path = output_dir / f"{basename}.params.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f">> wrote {manifest_path.name} (conditioning parameters + model info)")
    print(f"\n>> Done. Prediction written to {output_dir}")


if __name__ == '__main__':
    main()
