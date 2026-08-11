#!/usr/bin/env python3
"""
Basic MIDI recorder with a small Tkinter UI.

- Pick a MIDI input device from the connected devices.
- Press "Record" to start capturing, "Stop" to finish.
- On stop, a timestamped .mid file and a rendered .wav (piano) are written
  to ./recordings/ next to this script.

WAV rendering uses a small self-contained additive-synthesis "piano" so the
program has no dependency on external soundfonts or fluidsynth.
"""

import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime

import numpy as np
from scipy.io import wavfile
import pretty_midi

import mido
# Be explicit about the backend so behaviour is predictable across machines.
mido.set_backend("mido.backends.rtmidi")

import tkinter as tk
from tkinter import ttk, messagebox


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(SCRIPT_DIR, "recordings")

# MIDI timing constants used when writing the .mid file.
TICKS_PER_BEAT = 480
TEMPO = 500000  # microseconds per beat -> 120 BPM

# Audio constants used when rendering the .wav file.
SAMPLE_RATE = 44100

# Only actual performance messages are recorded. Many keyboards continuously
# stream realtime traffic (MIDI clock, active sensing) even when idle; those
# would inflate the event counter and, worse, cannot be written to a .mid file
# ("realtime messages are not allowed"). Whitelisting keeps the file clean.
RECORDABLE_TYPES = frozenset({
    "note_on",
    "note_off",
    "control_change",
    "program_change",
    "pitchwheel",
    "aftertouch",     # channel pressure
    "polytouch",      # per-note pressure
})


# --------------------------------------------------------------------------- #
# Recording backend
# --------------------------------------------------------------------------- #
class MidiRecorder:
    """Captures MIDI messages from an input port on a background thread."""

    def __init__(self):
        self._port = None
        self._thread = None
        self._running = False
        # Each item: (elapsed_seconds_from_start, mido.Message)
        self._events = []
        self._start_time = None
        self._lock = threading.Lock()

    def start(self, port_name):
        if self._running:
            raise RuntimeError("Already recording.")
        # Open first so any failure happens before we flip state.
        self._port = mido.open_input(port_name)
        self._events = []
        self._start_time = time.monotonic()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        # Poll non-blocking so stop() is responsive and we never hang on a
        # silent port. Timestamps are taken relative to the recording start.
        while self._running:
            for msg in self._port.iter_pending():
                if msg.type not in RECORDABLE_TYPES:
                    continue  # skip clock / active-sensing / sysex etc.
                stamp = time.monotonic() - self._start_time
                with self._lock:
                    self._events.append((stamp, msg))
            time.sleep(0.001)

    def stop(self):
        """Stop capture and return the list of (elapsed_seconds, message)."""
        if not self._running:
            return []
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._port is not None:
            self._port.close()
            self._port = None
        with self._lock:
            return list(self._events)

    @property
    def event_count(self):
        with self._lock:
            return len(self._events)

    @property
    def running(self):
        return self._running


# --------------------------------------------------------------------------- #
# Saving: MIDI file
# --------------------------------------------------------------------------- #
def save_midi(events, path):
    """Write captured (elapsed_seconds, message) events to a Type-0 MIDI file."""
    mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))

    prev_tick = 0
    for elapsed, msg in events:
        # Only channel messages carry a usable delta time here.
        if msg.is_meta:
            continue
        abs_tick = int(round(mido.second2tick(elapsed, TICKS_PER_BEAT, TEMPO)))
        delta = max(0, abs_tick - prev_tick)
        prev_tick = abs_tick
        track.append(msg.copy(time=delta))

    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(path)


# --------------------------------------------------------------------------- #
# Saving: WAV render
#
# Copied from ../data/data_conversions.py so this tool renders audio the same
# way as the rest of the repo: FluidSynth CLI + a General MIDI SoundFont when
# available, falling back to pretty_midi's additive sine synthesis otherwise.
# --------------------------------------------------------------------------- #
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


def midi_to_wav(midi_file, wav_file_output, sample_rate=SAMPLE_RATE, sf2_path=None):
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


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
class RecorderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MIDI Recorder")
        self.root.geometry("460x260")
        self.root.minsize(420, 240)

        self.recorder = MidiRecorder()
        self._status_queue = queue.Queue()

        self._build_ui()
        self.refresh_devices()
        self._poll_status()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}
        frm = ttk.Frame(self.root, padding=12)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="MIDI input device:").grid(row=0, column=0, sticky="w")
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(
            frm, textvariable=self.device_var, state="readonly", width=44
        )
        self.device_combo.grid(row=1, column=0, columnspan=2, sticky="we", pady=(2, 6))

        self.refresh_btn = ttk.Button(frm, text="Refresh", command=self.refresh_devices)
        self.refresh_btn.grid(row=1, column=2, padx=(6, 0))

        btns = ttk.Frame(frm)
        btns.grid(row=2, column=0, columnspan=3, pady=(12, 6), sticky="we")
        self.record_btn = ttk.Button(btns, text="● Record", command=self.start_recording)
        self.record_btn.pack(side="left", expand=True, fill="x", padx=(0, 6))
        self.stop_btn = ttk.Button(
            btns, text="■ Stop", command=self.stop_recording, state="disabled"
        )
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=(6, 0))

        self.status_var = tk.StringVar(value="Ready.")
        status = ttk.Label(frm, textvariable=self.status_var, foreground="#444")
        status.grid(row=3, column=0, columnspan=3, sticky="w", pady=(10, 0))

        self.count_var = tk.StringVar(value="")
        ttk.Label(frm, textvariable=self.count_var).grid(
            row=4, column=0, columnspan=3, sticky="w"
        )

        frm.columnconfigure(0, weight=1)

    def refresh_devices(self):
        try:
            names = mido.get_input_names()
        except Exception as exc:  # pragma: no cover - depends on host MIDI stack
            messagebox.showerror("MIDI error", f"Could not list devices:\n{exc}")
            names = []
        # Drop the ubiquitous "Midi Through" loopback to reduce clutter.
        names = [n for n in names if "Midi Through" not in n] or names
        self.device_combo["values"] = names
        if names and not self.device_var.get():
            self.device_var.set(names[0])
        if not names:
            self.status_var.set("No MIDI input devices found. Connect one and Refresh.")

    def start_recording(self):
        device = self.device_var.get()
        if not device:
            messagebox.showwarning("No device", "Select a MIDI input device first.")
            return
        try:
            self.recorder.start(device)
        except Exception as exc:
            messagebox.showerror("Recording error", f"Could not open device:\n{exc}")
            return
        self.record_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.device_combo.config(state="disabled")
        self.refresh_btn.config(state="disabled")
        self.status_var.set(f"Recording from: {device}")

    def stop_recording(self):
        self.stop_btn.config(state="disabled")
        self.status_var.set("Saving…")
        # Save off the UI thread so a big render doesn't freeze the window.
        events = self.recorder.stop()
        threading.Thread(target=self._save_worker, args=(events,), daemon=True).start()

    def _save_worker(self, events):
        try:
            os.makedirs(RECORDINGS_DIR, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            mid_path = os.path.join(RECORDINGS_DIR, f"recording_{stamp}.mid")
            wav_path = os.path.join(RECORDINGS_DIR, f"recording_{stamp}.wav")
            save_midi(events, mid_path)
            midi_to_wav(mid_path, wav_path)
            self._status_queue.put(
                ("done", f"Saved {os.path.basename(mid_path)} and "
                         f"{os.path.basename(wav_path)} ({len(events)} events).")
            )
        except Exception as exc:
            self._status_queue.put(("error", f"Save failed: {exc}"))

    def _poll_status(self):
        # Live event counter while recording.
        if self.recorder.running:
            self.count_var.set(f"Captured events: {self.recorder.event_count}")

        try:
            while True:
                kind, text = self._status_queue.get_nowait()
                if kind == "error":
                    messagebox.showerror("Error", text)
                self.status_var.set(text)
                self.count_var.set("")
                # Re-enable controls after a save completes.
                self.record_btn.config(state="normal")
                self.device_combo.config(state="readonly")
                self.refresh_btn.config(state="normal")
        except queue.Empty:
            pass

        self.root.after(100, self._poll_status)


def main():
    root = tk.Tk()
    RecorderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
