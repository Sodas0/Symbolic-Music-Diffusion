import glob
import os

import librosa
import numpy as np
import pretty_midi
from tqdm import tqdm

#  $$$$$$\  $$$$$$$\  $$\       $$$$$$\ $$$$$$$$\       $$\      $$\ $$$$$$\ $$$$$$$\  $$$$$$\ 
# $$  __$$\ $$  __$$\ $$ |      \_$$  _|\__$$  __|      $$$\    $$$ |\_$$  _|$$  __$$\ \_$$  _|
# $$ /  \__|$$ |  $$ |$$ |        $$ |     $$ |         $$$$\  $$$$ |  $$ |  $$ |  $$ |  $$ |  
# \$$$$$$\  $$$$$$$  |$$ |        $$ |     $$ |         $$\$$\$$ $$ |  $$ |  $$ |  $$ |  $$ |  
#  \____$$\ $$  ____/ $$ |        $$ |     $$ |         $$ \$$$  $$ |  $$ |  $$ |  $$ |  $$ |  
# $$\   $$ |$$ |      $$ |        $$ |     $$ |         $$ |\$  /$$ |  $$ |  $$ |  $$ |  $$ |  
# \$$$$$$  |$$ |      $$$$$$$$\ $$$$$$\    $$ |         $$ | \_/ $$ |$$$$$$\ $$$$$$$  |$$$$$$\ 
#  \______/ \__|      \________|\______|   \__|         \__|     \__|\______|\_______/ \______|
                                                                                             
def _carry_over_state(src_inst, dst_inst, seg_start):
    """Emit synthetic CC and pitch-bend events at t=0 in ``dst_inst`` that
    reflect the most recent state of ``src_inst`` just before ``seg_start``.
    No-op when ``seg_start`` is 0."""
    if seg_start <= 0:
        return

    last_cc_by_number = {}
    for cc in src_inst.control_changes:
        if cc.time < seg_start:
            prev = last_cc_by_number.get(cc.number)
            if prev is None or prev[0] <= cc.time:
                last_cc_by_number[cc.number] = (cc.time, cc.value)
    for number, (_, value) in last_cc_by_number.items():
        dst_inst.control_changes.append(pretty_midi.ControlChange(
            number=number, value=value, time=0.0,
        ))

    last_pb = None
    for pb in src_inst.pitch_bends:
        if pb.time < seg_start and (last_pb is None or last_pb[0] <= pb.time):
            last_pb = (pb.time, pb.pitch)
    if last_pb is not None and last_pb[1] != 0:
        dst_inst.pitch_bends.append(pretty_midi.PitchBend(
            pitch=last_pb[1], time=0.0,
        ))


def split_midi_by_time(midi_file, output_dir, segment_length_s=12.0, segment_prefix=None):
    """Split a MIDI file into fixed-length segments.

    A note is placed in segment ``k`` if its onset falls in
    ``[k * L, (k + 1) * L)``; its times are shifted so the segment starts at
    t=0, and its end is clipped to the segment boundary.

    Control-change and pitch-bend state is preserved across segment
    boundaries: for each segment, the most recent value of every CC number
    (e.g. sustain pedal CC64) and the most recent pitch-bend prior to the
    segment start are emitted as synthetic events at t=0, so that a chord
    held under sustain at the cut retains its pedal in the next segment.
    Empty segments (no notes) are skipped.

    Returns the list of written segment paths.
    """
    midi = pretty_midi.PrettyMIDI(midi_file)
    total_duration = midi.get_end_time()
    n_segments = max(1, int(np.ceil(total_duration / segment_length_s)))

    os.makedirs(output_dir, exist_ok=True)
    if segment_prefix is None:
        segment_prefix = os.path.splitext(os.path.basename(midi_file))[0]

    output_paths = []
    for k in range(n_segments):
        seg_start = k * segment_length_s
        seg_end = (k + 1) * segment_length_s
        seg_duration = min(seg_end, total_duration) - seg_start

        seg_midi = pretty_midi.PrettyMIDI()
        has_content = False

        for src_inst in midi.instruments:
            dst_inst = pretty_midi.Instrument(
                program=src_inst.program,
                is_drum=src_inst.is_drum,
                name=src_inst.name,
            )

            for note in src_inst.notes:
                if seg_start <= note.start < seg_end:
                    new_start = note.start - seg_start
                    new_end = min(note.end - seg_start, seg_duration)
                    if new_end > new_start:
                        dst_inst.notes.append(pretty_midi.Note(
                            velocity=note.velocity,
                            pitch=note.pitch,
                            start=new_start,
                            end=new_end,
                        ))

            _carry_over_state(src_inst, dst_inst, seg_start)

            for cc in src_inst.control_changes:
                if seg_start <= cc.time < seg_end:
                    dst_inst.control_changes.append(pretty_midi.ControlChange(
                        number=cc.number,
                        value=cc.value,
                        time=cc.time - seg_start,
                    ))

            for pb in src_inst.pitch_bends:
                if seg_start <= pb.time < seg_end:
                    dst_inst.pitch_bends.append(pretty_midi.PitchBend(
                        pitch=pb.pitch,
                        time=pb.time - seg_start,
                    ))

            if dst_inst.notes or dst_inst.control_changes or dst_inst.pitch_bends:
                seg_midi.instruments.append(dst_inst)
                has_content = has_content or bool(dst_inst.notes)

        if has_content:
            path = os.path.join(output_dir, f"{segment_prefix}__seg{k:04d}.midi")
            seg_midi.write(path)
            output_paths.append(path)

    return output_paths


def split_midi_by_notes(midi_file, output_dir, notes_per_segment=256, segment_prefix=None):
    """Split a MIDI file into segments containing a fixed number of notes.

    Notes from every instrument are gathered, sorted by (start, pitch,
    instrument-index), and grouped into consecutive chunks of
    ``notes_per_segment`` in that order. Each chunk's time window spans from
    its first note's onset to the next chunk's first note's onset (or the
    piece end for the final chunk); note times are shifted so the segment
    starts at t=0 and note ends are clipped to the segment window (with a
    1 ms floor so notes tied to the boundary are not dropped).

    Control-change and pitch-bend state is preserved across segment
    boundaries the same way as ``split_midi_by_time``. The final segment
    may contain fewer than ``notes_per_segment`` notes. Segments with no
    notes are skipped.

    Returns the list of written segment paths.
    """
    midi = pretty_midi.PrettyMIDI(midi_file)
    piece_end = midi.get_end_time()

    indexed_notes = []
    for inst_idx, src_inst in enumerate(midi.instruments):
        for note in src_inst.notes:
            indexed_notes.append((note.start, note.pitch, inst_idx, note))
    indexed_notes.sort(key=lambda t: (t[0], t[1], t[2]))

    if not indexed_notes:
        return []

    os.makedirs(output_dir, exist_ok=True)
    if segment_prefix is None:
        segment_prefix = os.path.splitext(os.path.basename(midi_file))[0]

    output_paths = []
    n_chunks = int(np.ceil(len(indexed_notes) / notes_per_segment))
    for k in range(n_chunks):
        chunk = indexed_notes[k * notes_per_segment : (k + 1) * notes_per_segment]
        seg_start = chunk[0][0]
        next_idx = (k + 1) * notes_per_segment
        seg_end = indexed_notes[next_idx][0] if next_idx < len(indexed_notes) else piece_end
        seg_duration = max(seg_end - seg_start, 0.0)

        notes_by_inst = {}
        for (_, _, inst_idx, note) in chunk:
            notes_by_inst.setdefault(inst_idx, []).append(note)

        seg_midi = pretty_midi.PrettyMIDI()
        for inst_idx, src_inst in enumerate(midi.instruments):
            dst_inst = pretty_midi.Instrument(
                program=src_inst.program,
                is_drum=src_inst.is_drum,
                name=src_inst.name,
            )

            for note in notes_by_inst.get(inst_idx, []):
                new_start = note.start - seg_start
                new_end = min(note.end - seg_start, seg_duration)
                if new_end <= new_start:
                    new_end = new_start + 1e-3
                dst_inst.notes.append(pretty_midi.Note(
                    velocity=note.velocity,
                    pitch=note.pitch,
                    start=new_start,
                    end=new_end,
                ))

            _carry_over_state(src_inst, dst_inst, seg_start)

            for cc in src_inst.control_changes:
                if seg_start <= cc.time < seg_end:
                    dst_inst.control_changes.append(pretty_midi.ControlChange(
                        number=cc.number,
                        value=cc.value,
                        time=cc.time - seg_start,
                    ))

            for pb in src_inst.pitch_bends:
                if seg_start <= pb.time < seg_end:
                    dst_inst.pitch_bends.append(pretty_midi.PitchBend(
                        pitch=pb.pitch,
                        time=pb.time - seg_start,
                    ))

            if dst_inst.notes or dst_inst.control_changes or dst_inst.pitch_bends:
                seg_midi.instruments.append(dst_inst)

        if any(inst.notes for inst in seg_midi.instruments):
            path = os.path.join(output_dir, f"{segment_prefix}__seg{k:04d}.midi")
            seg_midi.write(path)
            output_paths.append(path)

    return output_paths


# $$\      $$\  $$$$$$\  $$\    $$\       $$$$$$$$\  $$$$$$\        $$$$$$\ $$\      $$\  $$$$$$\   $$$$$$\  $$$$$$$$\ 
# $$ | $\  $$ |$$  __$$\ $$ |   $$ |      \__$$  __|$$  __$$\       \_$$  _|$$$\    $$$ |$$  __$$\ $$  __$$\ $$  _____|
# $$ |$$$\ $$ |$$ /  $$ |$$ |   $$ |         $$ |   $$ /  $$ |        $$ |  $$$$\  $$$$ |$$ /  $$ |$$ /  \__|$$ |      
# $$ $$ $$\$$ |$$$$$$$$ |\$$\  $$  |         $$ |   $$ |  $$ |        $$ |  $$\$$\$$ $$ |$$$$$$$$ |$$ |$$$$\ $$$$$\    
# $$$$  _$$$$ |$$  __$$ | \$$\$$  /          $$ |   $$ |  $$ |        $$ |  $$ \$$$  $$ |$$  __$$ |$$ |\_$$ |$$  __|   
# $$$  / \$$$ |$$ |  $$ |  \$$$  /           $$ |   $$ |  $$ |        $$ |  $$ |\$  /$$ |$$ |  $$ |$$ |  $$ |$$ |      
# $$  /   \$$ |$$ |  $$ |   \$  /            $$ |    $$$$$$  |      $$$$$$\ $$ | \_/ $$ |$$ |  $$ |\$$$$$$  |$$$$$$$$\ 
# \__/     \__|\__|  \__|    \_/             \__|    \______/       \______|\__|     \__|\__|  \__| \______/ \________|
                                                                                                                   
def wav_to_spectrogram(
    wav_file,
    out_file,
    sr=22050,
    n_mels=128,
    hop_length=512,
    n_fft=2048,
):
    """Compute a log-mel spectrogram from a WAV file and save it as .npy.

    Returns the spectrogram array with shape ``(n_mels, n_frames)``, in
    decibels relative to the per-file peak.
    """
    y, _ = librosa.load(wav_file, sr=sr, mono=True)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, hop_length=hop_length, n_fft=n_fft,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    np.save(out_file, log_mel)
    return log_mel


if __name__ == "__main__":
    base_dir = "/run/media/ian/Work/Work/School/Research/SoundBendor/Symbolic-Music-Diffusion/data"
    test_dir = os.path.join(base_dir, "test")
    out_dir = os.path.join(base_dir, "test_segments")

    midi_files = sorted(
        glob.glob(os.path.join(test_dir, "*.midi"))
        + glob.glob(os.path.join(test_dir, "*.mid"))
    )
    total_segments = 0
    for midi_path in tqdm(midi_files, desc="splitting"):
        paths = split_midi_by_notes(midi_path, out_dir, notes_per_segment=256)
        total_segments += len(paths)
    print(f"Wrote {total_segments} segments from {len(midi_files)} source files to {out_dir}")
