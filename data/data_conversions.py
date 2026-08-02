import pretty_midi
import numpy as np

import os
import shutil
import subprocess

import numpy as np
from scipy.io import wavfile

import tokenizer


# $$\      $$\ $$$$$$\ $$$$$$$\  $$$$$$\       $$$$$$$$\  $$$$$$\        $$$$$$$$\ $$$$$$$$\ $$\   $$\ $$$$$$$$\ 
# $$$\    $$$ |\_$$  _|$$  __$$\ \_$$  _|      \__$$  __|$$  __$$\       \__$$  __|$$  _____|$$ |  $$ |\__$$  __|
# $$$$\  $$$$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ /  $$ |         $$ |   $$ |      \$$\ $$  |   $$ |   
# $$\$$\$$ $$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ |  $$ |         $$ |   $$$$$\     \$$$$  /    $$ |   
# $$ \$$$  $$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ |  $$ |         $$ |   $$  __|    $$  $$<     $$ |   
# $$ |\$  /$$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ |  $$ |         $$ |   $$ |      $$  /\$$\    $$ |   
# $$ | \_/ $$ |$$$$$$\ $$$$$$$  |$$$$$$\          $$ |    $$$$$$  |         $$ |   $$$$$$$$\ $$ /  $$ |   $$ |   
# \__|     \__|\______|\_______/ \______|         \__|    \______/          \__|   \________|\__|  \__|   \__|   
                                                                                                               
_BINS = np.concatenate([
    np.linspace(0.0, 0.98, 50),    # Short:  50 tokens, 20 ms step
    np.linspace(1.0, 4.9,  40),    # Medium: 40 tokens, 100 ms step
    np.linspace(5.0, 20.0, 16),    # Long:   16 tokens, 1 s step
])

# Total tokens: 128 pitch + 128 velocity + 106 duration + 106 timeshift + 1 pad (EOS)
# Vocab size = 469

def _quantize(value, bins=_BINS):
    diff = np.abs(bins - value) # How far is value from each quantization point
    return int(np.argmin(diff)) # Get index of best-fit quantization point and convert to normal int

def midi_to_structured_text(midi_file, text_file_output, pad_to_length=0):
    """Encode a MIDI file as Structured MIDI tokens (one line per note).

    If ``pad_to_length`` is non-zero, the file is padded with
    ``<EOS> <EOS> <EOS> <EOS>`` lines (or truncated with a warning) so that
    it has exactly ``pad_to_length`` lines.
    """
    midi = pretty_midi.PrettyMIDI(midi_file)

    notes = [note for inst in midi.instruments for note in inst.notes]
    notes.sort(key=lambda n: (n.start, n.pitch))

    lines = []
    for i, note in enumerate(notes):
        duration = max(note.end - note.start, 0.0)
        if i + 1 < len(notes):
            time_shift = max(notes[i + 1].start - note.start, 0.0)
        else:
            time_shift = 0.0 # last note has no time shift

        lines.append(" ".join([
            f"PITCH_{note.pitch}",
            f"VELOCITY_{note.velocity}",
            f"DURATION_{_quantize(duration)}",
            f"TIME_SHIFT_{_quantize(time_shift)}",
        ]))

    if pad_to_length > 0:
        if len(lines) > pad_to_length:
            print(
                f"[midi_to_structured_text] warning: {midi_file} has "
                f"{len(lines)} notes, truncating to {pad_to_length}."
            )
            lines = lines[:pad_to_length]
        else:
            lines.extend(["<EOS> <EOS> <EOS> <EOS>"] * (pad_to_length - len(lines)))

    with open(text_file_output, "w") as f:
        f.write("\n".join(lines))
        if lines:
            f.write("\n")


# $$$$$$$$\ $$$$$$$$\ $$\   $$\ $$$$$$$$\       $$$$$$$$\  $$$$$$\        $$\      $$\ $$$$$$\ $$$$$$$\  $$$$$$\
# \__$$  __|$$  _____|$$ |  $$ |\__$$  __|      \__$$  __|$$  __$$\       $$$\    $$$ |\_$$  _|$$  __$$\ \_$$  _|
#    $$ |   $$ |      \$$\ $$  |   $$ |            $$ |   $$ /  $$ |      $$$$\  $$$$ |  $$ |  $$ |  $$ |  $$ |
#    $$ |   $$$$$\     \$$$$  /    $$ |            $$ |   $$ |  $$ |      $$\$$\$$ $$ |  $$ |  $$ |  $$ |  $$ |
#    $$ |   $$  __|    $$  $$<     $$ |            $$ |   $$ |  $$ |      $$ \$$$  $$ |  $$ |  $$ |  $$ |  $$ |
#    $$ |   $$ |      $$  /\$$\    $$ |            $$ |   $$ |  $$ |      $$ |\$  /$$ |  $$ |  $$ |  $$ |  $$ |
#    $$ |   $$$$$$$$\ $$ /  $$ |   $$ |            $$ |    $$$$$$  |      $$ | \_/ $$ |$$$$$$\ $$$$$$$  |$$$$$$\
#    \__|   \________|\__|  \__|   \__|            \__|    \______/       \__|     \__|\______|\_______/ \______|

def _parse_token(token):
    """Extract the integer value from a 'NAME_<int>' token (rsplit so that
    multi-underscore names like TIME_SHIFT parse correctly)."""
    return int(token.rsplit("_", 1)[1])


def _is_content_token(token):
    """True for a renderable 'NAME_<int>' content token (PITCH_/VELOCITY_/...),
    False for the special tokens that carry no MIDI value -- <EOS> padding, the
    <NUL> deletion/insertion marker, and the per-category <?MASK> tokens (all of
    which start with '<' and have no integer payload)."""
    if token.startswith("<") or "_" not in token:
        return False
    try:
        int(token.rsplit("_", 1)[1])
        return True
    except ValueError:
        return False


def structured_lines_to_midi(lines, midi_file_output, program=0):
    """Decode already-split SME lines (as read from a .txt or produced by
    vec_to_structured_text) into a MIDI file.

    Walks a cursor forward by each line's time-shift (looked up from _BINS by
    index) and places a note of the given pitch, velocity, and quantized duration
    at the cursor's current position. The program argument selects the General
    MIDI instrument (0 = Acoustic Grand Piano).

    Lines that are not four parseable content tokens are skipped: <EOS> padding,
    and any <NUL> deletion/insertion marker (a NUL note has no MIDI note to
    place). A skipped line contributes no time, so a <NUL> note shortens the
    output rather than leaving a gap -- render include_nul=True text only when
    that is the intent; otherwise fold first with vec_to_structured_text(...,
    include_nul=False).
    """
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=program)

    current_time = 0.0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4 or not all(_is_content_token(p) for p in parts):
            continue
        pitch_tok, velocity_tok, duration_tok, time_shift_tok = parts
        pitch = _parse_token(pitch_tok)
        velocity = _parse_token(velocity_tok)
        duration = float(_BINS[_parse_token(duration_tok)])
        time_shift = float(_BINS[_parse_token(time_shift_tok)])

        instrument.notes.append(pretty_midi.Note(
            velocity=velocity,
            pitch=pitch,
            start=current_time,
            end=current_time + duration,
        ))
        current_time += time_shift

    midi.instruments.append(instrument)
    midi.write(midi_file_output)


def structured_text_to_midi(text_file, midi_file_output, program=0):
    """Decode a Structured MIDI Encoding text file into a MIDI file.

    Inverse of midi_to_structured_text. Thin wrapper over structured_lines_to_midi
    that reads the .txt off disk; see that function for the placement / skipping
    rules.
    """
    with open(text_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    structured_lines_to_midi(lines, midi_file_output, program=program)


def _to_id_list(seq_ids):
    """Normalize a token-id container to a flat python list of ints.

    Accepts a torch.Tensor / numpy array of shape [S] or [1, S] / [B, S] (row 0
    is taken), or a python list / nested list. No torch import is needed here --
    tensors are duck-typed through .tolist()."""
    if hasattr(seq_ids, "tolist"):          # torch.Tensor / np.ndarray
        seq_ids = seq_ids.tolist()
    seq_ids = list(seq_ids)
    if seq_ids and isinstance(seq_ids[0], (list, tuple)):   # [1, S] / [B, S] -> row 0
        seq_ids = list(seq_ids[0])
    return [int(x) for x in seq_ids]


def vec_to_structured_text(seq_ids, include_nul=False):
    """Token ids -> Structured MIDI Encoding lines (one note per 4 tokens).

    The id-domain analogue of midi_to_structured_text, and a <NUL>-aware
    replacement for evaluate_pipeline._seq_to_lines. `seq_ids` is a vector/tensor
    of token ids (torch.Tensor [S] or [1, S]/[B, S] -- row 0 is used -- numpy
    array, or python list).

    `include_nul` controls what happens to <NUL> notes -- the corruptor's deleted
    notes (a real note whose PITCH slot became <NUL> in the corrupted input) and
    the model's insertion flags (a note predicted <NUL>):

      include_nul=False (default): each <NUL> note is dropped and its time-shift
        is folded into the closest PREVIOUS real note, so total timing is
        preserved up to bin re-quantization -- exactly like _seq_to_lines /
        clean_insertions(preserve_timing=True). Leading <NUL> notes (no prior
        real note to donate to) drop their time. The result is renderable
        real-note lines only; feed it to structured_lines_to_midi.

      include_nul=True: <NUL> notes are KEPT verbatim (the literal <NUL> token
        stays in whichever slot holds it), so the text preserves every deletion /
        insertion marker and round-trips back to the exact id sequence through
        tokenizer.encode. This text is NOT directly renderable (a <NUL> pitch has
        no MIDI note); use it as the faithful, re-loadable artifact.

    Trailing <EOS> padding and stray mask notes are dropped in both modes (a note
    is classified by its PITCH slot: real PITCH_* or <NUL> is kept, anything else
    is skipped).
    """
    toks = tokenizer.decode(_to_id_list(seq_ids))
    real_pre = "PITCH_"
    nul_tok = tokenizer.MISTAKE_TOKEN

    if include_nul:
        lines = []
        for i in range(0, len(toks) - 3, 4):
            note = toks[i:i + 4]
            if note[0].startswith(real_pre) or note[0] == nul_tok:
                lines.append(" ".join(note))
        return lines

    # Fold mode: accumulate each dropped <NUL> note's seconds into the previous
    # real note, then re-quantize. `emitted` holds [pitch, vel, dur, shift_sec].
    emitted = []
    last_real = -1
    for i in range(0, len(toks) - 3, 4):
        pitch, vel, dur, shift = toks[i:i + 4]
        shift_sec = float(_BINS[_parse_token(shift)]) if shift.startswith("TIME_SHIFT_") else 0.0
        if pitch.startswith(real_pre):
            emitted.append([pitch, vel, dur, shift_sec])
            last_real = len(emitted) - 1
        elif pitch == nul_tok and last_real >= 0:
            emitted[last_real][3] += shift_sec      # donate to previous real note
        # leading <NUL> (last_real < 0) or PAD / mask notes: skipped, time dropped

    return [f"{pitch} {vel} {dur} TIME_SHIFT_{_quantize(shift_sec)}"
            for pitch, vel, dur, shift_sec in emitted]


# $$\      $$\ $$$$$$\ $$$$$$$\  $$$$$$\       $$$$$$$$\  $$$$$$\        $$\      $$\  $$$$$$\  $$\    $$\ 
# $$$\    $$$ |\_$$  _|$$  __$$\ \_$$  _|      \__$$  __|$$  __$$\       $$ | $\  $$ |$$  __$$\ $$ |   $$ |
# $$$$\  $$$$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ /  $$ |      $$ |$$$\ $$ |$$ /  $$ |$$ |   $$ |
# $$\$$\$$ $$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ |  $$ |      $$ $$ $$\$$ |$$$$$$$$ |\$$\  $$  |
# $$ \$$$  $$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ |  $$ |      $$$$  _$$$$ |$$  __$$ | \$$\$$  / 
# $$ |\$  /$$ |  $$ |  $$ |  $$ |  $$ |           $$ |   $$ |  $$ |      $$$  / \$$$ |$$ |  $$ |  \$$$  /  
# $$ | \_/ $$ |$$$$$$\ $$$$$$$  |$$$$$$\          $$ |    $$$$$$  |      $$  /   \$$ |$$ |  $$ |   \$  /   
# \__|     \__|\______|\_______/ \______|         \__|    \______/       \__/     \__|\__|  \__|    \_/    

_DEFAULT_SF2_CANDIDATES = (
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/soundfonts/default.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default.sf2",
)

def _find_default_soundfont():
    for path in _DEFAULT_SF2_CANDIDATES:
        if os.path.exists(path):
            return path
    return None

def midi_to_wav(midi_file, wav_file_output, sample_rate=44100, sf2_path=None):
    """Render a MIDI file to a WAV file.

    Prefers the FluidSynth CLI with a General MIDI SoundFont for realistic
    instrument samples. Falls back to pretty_midi's additive sine synthesis
    when FluidSynth or a SoundFont is unavailable.
    """
    if sf2_path is None:
        sf2_path = _find_default_soundfont()

    if sf2_path and shutil.which("fluidsynth"):
        subprocess.run(
            [
                "fluidsynth", "-ni",
                "-F", wav_file_output,
                "-r", str(sample_rate),
                sf2_path, midi_file,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    else:
        midi = pretty_midi.PrettyMIDI(midi_file)
        audio = midi.synthesize(fs=sample_rate)
        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            audio = audio / peak * 0.95
        wavfile.write(wav_file_output, sample_rate, (audio * 32767).astype(np.int16))








if __name__ == "__main__":
    base_dir = "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data"
    midi_to_structured_text(
        base_dir+"/maestro-v3.0.0/2004/MIDI-Unprocessed_SMF_02_R1_2004_01-05_ORIG_MID--AUDIO_02_R1_2004_05_Track05_wav.midi",
        base_dir+"/textro/MIDI-Unprocessed_SMF_02_R1_2004_01-05_ORIG_MID--AUDIO_02_R1_2004_05_Track05_wav.txt"
    )