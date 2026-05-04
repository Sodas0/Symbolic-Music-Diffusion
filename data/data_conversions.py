import pretty_midi
import numpy as np

import os
import shutil
import subprocess

import numpy as np
from scipy.io import wavfile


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

def structured_text_to_midi(text_file, midi_file_output, program=0):
    """Decode a Structured MIDI Encoding text file into a MIDI file.

    Inverse of midi_to_structured_text. Walks a cursor forward by each line's
    time-shift (looked up from _BINS by index) and places a note of the given
    pitch, velocity, and quantized duration at the cursor's current position.
    The program argument selects the General MIDI instrument (0 = Acoustic
    Grand Piano).
    """
    with open(text_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=program)

    current_time = 0.0
    for line in lines:
        if line.startswith("<EOS>"):
            continue
        pitch_tok, velocity_tok, duration_tok, time_shift_tok = line.split()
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