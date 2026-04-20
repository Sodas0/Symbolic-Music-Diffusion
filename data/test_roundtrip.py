"""Round-trip integrity check for the Structured MIDI Encoding.

For every MIDI file in a test directory we:
    1. Render a reference WAV:        midi --> wav
    2. Encode + decode through text:  midi --> text --> midi --> wav
    3. Compare the two WAVs to see how much information the text round-trip
       (quantization of duration and time-shift) destroyed.

Two metrics are reported per file, plus an aggregate:

    duration_drift_s : rt_length - ref_length, in seconds. Accumulates any
                       timing quantization error across the whole piece.
    logmel_mae_db    : mean absolute error between log-mel spectrograms of
                       the two renders. This is the primary perceptual metric
                       and is robust to small onset misalignments.

A raw waveform SNR is also printed for context but is misleading once any
onset drift is present (small timing shifts produce large sample-level
differences even for sonically-identical renders), so don't read too much
into it.
"""

import glob
import os

import librosa
import numpy as np
from tqdm import tqdm

from data_conversions import (
    midi_to_structured_text,
    midi_to_wav,
    structured_text_to_midi,
)


def _log_mel(y, sr, n_mels=64, hop_length=512):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
    return librosa.power_to_db(mel, ref=np.max)


def _audio_diff_metrics(ref_wav, rt_wav):
    ref, sr = librosa.load(ref_wav, sr=None, mono=True)
    rt, _ = librosa.load(rt_wav, sr=sr, mono=True)

    duration_drift_s = (len(rt) - len(ref)) / sr

    ref_lm = _log_mel(ref, sr)
    rt_lm = _log_mel(rt, sr)
    n_frames = min(ref_lm.shape[1], rt_lm.shape[1])
    logmel_mae_db = float(np.mean(np.abs(ref_lm[:, :n_frames] - rt_lm[:, :n_frames])))

    n_s = min(len(ref), len(rt))
    diff = ref[:n_s] - rt[:n_s]
    rms_ref = float(np.sqrt(np.mean(ref[:n_s] ** 2))) + 1e-12
    rms_diff = float(np.sqrt(np.mean(diff ** 2))) + 1e-12
    sample_snr_db = 20.0 * np.log10(rms_ref / rms_diff)

    return {
        "duration_drift_s": duration_drift_s,
        "logmel_mae_db": logmel_mae_db,
        "sample_snr_db": sample_snr_db,
    }


def roundtrip_test(test_dir, output_dir=None, keep_intermediates=True):
    """Run the MIDI -> text -> MIDI round-trip on every MIDI file in
    ``test_dir`` and report per-file and aggregate audio differences.

    Intermediate WAV/text/MIDI artifacts are written to ``output_dir``
    (defaults to ``<test_dir>/../roundtrip_out``). Returns a list of
    per-file result dicts.
    """
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(test_dir)), "roundtrip_out")
    os.makedirs(output_dir, exist_ok=True)

    midi_files = sorted(
        glob.glob(os.path.join(test_dir, "*.midi"))
        + glob.glob(os.path.join(test_dir, "*.mid"))
    )
    if not midi_files:
        raise FileNotFoundError(f"No .mid/.midi files found in {test_dir}")

    results = []
    for midi_path in tqdm(midi_files, desc="round-trip"):
        name = os.path.splitext(os.path.basename(midi_path))[0]
        ref_wav = os.path.join(output_dir, f"{name}__ref.wav")
        txt = os.path.join(output_dir, f"{name}.txt")
        rt_midi = os.path.join(output_dir, f"{name}__rt.midi")
        rt_wav = os.path.join(output_dir, f"{name}__rt.wav")

        midi_to_wav(midi_path, ref_wav)
        midi_to_structured_text(midi_path, txt)
        structured_text_to_midi(txt, rt_midi)
        midi_to_wav(rt_midi, rt_wav)

        metrics = _audio_diff_metrics(ref_wav, rt_wav)
        metrics["file"] = name
        results.append(metrics)

        if not keep_intermediates:
            for p in (ref_wav, txt, rt_midi, rt_wav):
                if os.path.exists(p):
                    os.remove(p)

    _print_report(results)
    return results


def _print_report(results):
    if not results:
        print("No results.")
        return

    print()
    print(f"{'file':<70} {'drift_s':>10} {'logmel_MAE':>12} {'sample_SNR':>12}")
    print("-" * 106)
    for r in results:
        print(
            f"{r['file'][:70]:<70} "
            f"{r['duration_drift_s']:>+10.3f} "
            f"{r['logmel_mae_db']:>12.3f} "
            f"{r['sample_snr_db']:>+12.3f}"
        )
    print("-" * 106)

    def agg(key):
        vals = [r[key] for r in results]
        return np.mean(vals), np.std(vals)

    for key, label in (
        ("duration_drift_s", "mean drift (s)"),
        ("logmel_mae_db", "mean log-mel MAE (dB)"),
        ("sample_snr_db", "mean sample SNR (dB)"),
    ):
        mean, std = agg(key)
        print(f"  {label:<25} {mean:+9.3f}  (std {std:.3f})")


if __name__ == "__main__":
    base_dir = "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data"
    roundtrip_test(os.path.join(base_dir, "test_segments"))
