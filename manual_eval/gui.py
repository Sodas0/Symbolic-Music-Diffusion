"""PyQt6 GUI for manual MistakeSim-V2 evaluation.

Load a MIDI or SME (.txt) file, see it as a piano roll, optionally edit it
(lock notes/attributes so the model can't change them, or insert NUL "fake
deleted" notes for the model to fill in), then apply the V2 corruption and/or a
trained V2 model to it. The heavy work runs by shelling out to the two CLI
scripts (mistakeSimV2.py / mistakeSimV2Predictions.py) in a background thread;
all the Qt-free logic lives in gui_core.py.

    python manual_eval/gui.py

Piano roll:
  * real notes are rectangles (x = onset, width = duration, y = pitch, color =
    velocity); NUL notes sit in a separate red lane below.
  * click / rubber-band-drag to select notes.
  * Lock P/V/D/T toggles a copy-through lock on the selection (locked edges are
    colored: pitch=left, velocity=top, duration=right, time_shift=bottom); locks
    become the prediction-mask CSV passed to the model.
  * Insert NUL adds a fake-deleted note after the selected note (borrowing a
    slice of its time-shift so total timing is preserved).

Corruption and prediction each have their OWN parameter panel, JSON load/save,
and output directory (defaults: ./corrupted and ./predicted).
"""

import os
import sys
import tempfile
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QGraphicsView, QGraphicsScene,
    QGraphicsRectItem, QGraphicsItem, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QDoubleSpinBox, QSpinBox, QLineEdit, QGroupBox, QFileDialog,
    QMessageBox, QPlainTextEdit, QSplitter, QScrollArea, QCheckBox, QToolBar, QStyle,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl, QRectF, QProcess
from PyQt6.QtGui import QColor, QPen, QBrush, QPainter, QAction

try:
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
    _HAS_AUDIO = True
except Exception:
    _HAS_AUDIO = False

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gui_core as core

# --- piano-roll geometry constants -----------------------------------------
PX_PER_SEC = 90.0
PX_PER_PITCH = 5.0
N_PITCH = 128
PITCH_AREA_H = N_PITCH * PX_PER_PITCH        # 640
NUL_GAP = 18.0
NUL_H = 22.0
NUL_LANE_Y = PITCH_AREA_H + NUL_GAP
MIN_NOTE_W = 2.0

MAX_NOTES = 256                               # V2 tiny model holds 1024/4 = 256 notes

# lock-edge colors (pitch=left, velocity=top, duration=right, time_shift=bottom)
_LOCK_COLORS = [QColor(220, 30, 30), QColor(30, 170, 60),
                QColor(40, 90, 230), QColor(240, 150, 20)]


# ===========================================================================
# piano-roll items / view
# ===========================================================================
class NoteItem(QGraphicsRectItem):
    """A selectable note rectangle. Reads its live state from a core.Note so
    lock toggles are reflected on repaint without rebuilding the scene."""

    def __init__(self, note, note_index, rect, is_nul, editable):
        super().__init__(rect)
        self.note = note
        self.note_index = note_index
        self.is_nul = is_nul
        if editable:
            self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)

    def paint(self, painter, option, widget=None):
        r = self.rect()
        if self.is_nul:
            fill = QColor(205, 55, 55)
        else:
            v = core._tok_val(self.note.vel) or 0
            fill = QColor.fromHsvF(0.58, 0.25 + 0.55 * v / 127.0, 0.95)
        painter.fillRect(r, fill)
        painter.setPen(QPen(QColor(40, 40, 40), 0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(r)

        # locked-attribute edges: pitch=left, vel=top, dur=right, shift=bottom
        locks = self.note.locks()
        for i, on in enumerate(locks):
            if not on:
                continue
            painter.setPen(QPen(_LOCK_COLORS[i], 2))
            if i == 0:
                painter.drawLine(r.topLeft(), r.bottomLeft())
            elif i == 1:
                painter.drawLine(r.topLeft(), r.topRight())
            elif i == 2:
                painter.drawLine(r.topRight(), r.bottomRight())
            else:
                painter.drawLine(r.bottomLeft(), r.bottomRight())

        if option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(QPen(QColor(255, 200, 0), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(r.adjusted(1, 1, -1, -1))


class PianoRollView(QGraphicsView):
    """Draws a note list. Editable views allow rubber-band selection; read-only
    views (the result pane) just display."""

    selectionChanged = pyqtSignal()

    def __init__(self, editable=True):
        self._scene = QGraphicsScene()
        super().__init__(self._scene)
        self.editable = editable
        self.notes = []
        self.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.setBackgroundBrush(QBrush(QColor(252, 252, 252)))
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag if editable
                         else QGraphicsView.DragMode.NoDrag)
        self._scene.selectionChanged.connect(self.selectionChanged)

    def set_notes(self, notes, select=None):
        """Rebuild for `notes`. If `select` (a list of note indices) is given,
        those notes are re-selected after the rebuild and a single
        selectionChanged is emitted (scene signals are muted meanwhile so an
        edit doesn't fire a storm of repopulations)."""
        self.notes = notes
        # Mute scene signals across the whole rebuild: scene.clear() would
        # otherwise fire selectionChanged while the OLD items (stale note_index,
        # possibly past the new list's end after a Remove) are still selected,
        # and re-selecting would fire one signal per item. Emit exactly one
        # selectionChanged at the end, when items and self.notes are consistent.
        self._scene.blockSignals(True)
        self.rebuild()
        if select:
            want = set(int(i) for i in select)
            for it in self._scene.items():
                if isinstance(it, NoteItem) and it.note_index in want:
                    it.setSelected(True)
        self._scene.blockSignals(False)
        self.selectionChanged.emit()

    def rebuild(self):
        self._scene.clear()
        # pitch grid: an octave line every 12 semitones + a NUL-lane separator
        grid_pen = QPen(QColor(225, 225, 225), 0)
        oct_pen = QPen(QColor(200, 200, 200), 0)
        total = core.total_time(self.notes)
        width = max(total * PX_PER_SEC, 200.0) + 40.0
        for p in range(0, N_PITCH + 1, 12):
            y = (N_PITCH - p) * PX_PER_PITCH
            self._scene.addLine(0, y, width, y, oct_pen)
        self._scene.addRect(0, NUL_LANE_Y, width, NUL_H,
                            QPen(QColor(205, 55, 55), 0), QBrush(QColor(255, 240, 240)))

        for d, n in zip(core.geometry(self.notes), self.notes):
            x = d['onset'] * PX_PER_SEC
            w = max(d['dur'] * PX_PER_SEC, MIN_NOTE_W)
            if d['is_nul']:
                y, h = NUL_LANE_Y + 2, NUL_H - 4
            else:
                pitch = d['pitch'] if d['pitch'] is not None else 60
                y, h = (N_PITCH - 1 - pitch) * PX_PER_PITCH, PX_PER_PITCH
            self._scene.addItem(NoteItem(n, d['index'], QRectF(x, y, w, h),
                                         d['is_nul'], self.editable))

        self._scene.setSceneRect(-10, -10, width + 20, NUL_LANE_Y + NUL_H + 20)

    def selected_indices(self):
        try:
            items = self._scene.selectedItems()
        except RuntimeError:                     # scene deleted during teardown
            return []
        return sorted(it.note_index for it in items if isinstance(it, NoteItem))

    def repaint_notes(self):
        for it in self._scene.items():
            if isinstance(it, NoteItem):
                it.update()

    def zoom(self, fx, fy=None):
        self.scale(fx, fy if fy is not None else fx)

    def wheelEvent(self, e):
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            self.scale(f, f)
            e.accept()
        else:
            super().wheelEvent(e)


# ===========================================================================
# a panel of the 10 corruption knobs (+ JSON load/save)
# ===========================================================================
class KnobPanel(QGroupBox):
    """Grid of the 10 V2 knobs with JSON load/save."""

    _ROWS = [('pitch', 'pp', 'pstd'), ('velocity', 'vp', 'vstd'),
             ('duration', 'dp', 'dstd'), ('time_shift', 'tp', 'tstd')]

    def __init__(self, title):
        super().__init__(title)
        self.spins = {}
        grid = QGridLayout()
        grid.addWidget(QLabel('<b>prob</b>'), 0, 1)
        grid.addWidget(QLabel('<b>std</b>'), 0, 2)
        for r, (name, pk, sk) in enumerate(self._ROWS, start=1):
            grid.addWidget(QLabel(name), r, 0)
            grid.addWidget(self._spin(pk), r, 1)
            grid.addWidget(self._spin(sk), r, 2)
        r = len(self._ROWS) + 1
        grid.addWidget(QLabel('insert'), r, 0)
        grid.addWidget(self._spin('i'), r, 1)
        grid.addWidget(QLabel('delete'), r + 1, 0)
        grid.addWidget(self._spin('d'), r + 1, 1)

        btns = QHBoxLayout()
        load = QPushButton('Load JSON…'); load.clicked.connect(self._load)
        save = QPushButton('Save JSON…'); save.clicked.connect(self._save)
        btns.addWidget(load); btns.addWidget(save)

        outer = QVBoxLayout(self)
        outer.addLayout(grid)
        outer.addLayout(btns)

    def _spin(self, key):
        s = QDoubleSpinBox()
        s.setRange(0.0, 1.0); s.setSingleStep(0.05); s.setDecimals(3)
        self.spins[key] = s
        return s

    def knobs(self):
        return {k: float(self.spins[k].value()) for k in core.KNOBS}

    def set_knobs(self, knobs):
        for k in core.KNOBS:
            self.spins[k].setValue(float(knobs.get(k, 0.0)))

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load params JSON', '', 'JSON (*.json)')
        if path:
            try:
                self.set_knobs(core.load_params_json(path))
            except Exception as e:
                QMessageBox.warning(self, 'Load failed', str(e))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Save params JSON', 'params.json', 'JSON (*.json)')
        if path:
            core.save_params_json(self.knobs(), path)


# ===========================================================================
# background subprocess worker
# ===========================================================================
class RunWorker(QThread):
    line = pyqtSignal(str)
    finished_run = pyqtSignal(int, str, str)      # returncode, kind, result_txt

    def __init__(self, cmd, kind, result_txt):
        super().__init__()
        self.cmd, self.kind, self.result_txt = cmd, kind, result_txt

    def run(self):
        import subprocess
        self.line.emit('$ ' + ' '.join(str(c) for c in self.cmd))
        try:
            proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, cwd=_ROOT)
            for ln in proc.stdout:
                self.line.emit(ln.rstrip('\n'))
            proc.wait()
            self.finished_run.emit(proc.returncode, self.kind, self.result_txt)
        except Exception as e:
            self.line.emit(f'!! {e}')
            self.finished_run.emit(-1, self.kind, self.result_txt)


# ===========================================================================
# main window
# ===========================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('MistakeSim-V2 manual eval')
        self.resize(1300, 900)
        self.notes = []
        self.stem = 'input'
        self.input_path = None
        self._tmp = Path(tempfile.mkdtemp(prefix='mev2_'))
        self._worker = None
        self._loading_edit = False       # guards the Edit panel against feedback
        self._wavs = {'input': None, 'corrupted': None, 'predicted': None}

        if _HAS_AUDIO:
            self._player = QMediaPlayer()
            self._audio = QAudioOutput()
            self._player.setAudioOutput(self._audio)

        self._build_ui()

    # ---- UI construction --------------------------------------------------
    def _build_ui(self):
        tb = QToolBar(); self.addToolBar(tb)
        act_open = QAction('Open MIDI/TXT…', self); act_open.triggered.connect(self.open_file)
        tb.addAction(act_open)
        self.file_label = QLabel('  (no file loaded)  '); tb.addWidget(self.file_label)
        tb.addSeparator()
        for txt, fn in [('Zoom +', lambda: self._zoom(1.25)),
                        ('Zoom −', lambda: self._zoom(0.8)),
                        ('Fit', self._fit)]:
            a = QAction(txt, self); a.triggered.connect(fn); tb.addAction(a)
        if _HAS_AUDIO:
            tb.addSeparator()
            self.act_play_in = QAction('▶ Input', self); self.act_play_in.triggered.connect(self.play_input)
            self.act_stop = QAction('■ Stop', self); self.act_stop.triggered.connect(lambda: self._player.stop())
            tb.addAction(self.act_play_in); tb.addAction(self.act_stop)

        # piano rolls: editable input (top) + read-only result (bottom)
        self.input_view = PianoRollView(editable=True)
        self.input_view.selectionChanged.connect(self._on_selection_changed)
        self.result_view = PianoRollView(editable=False)
        rolls = QSplitter(Qt.Orientation.Vertical)
        rolls.addWidget(self._wrap('Input (editable)', self.input_view))
        rolls.addWidget(self._wrap('Result (corrupted / predicted)', self.result_view))
        rolls.setSizes([560, 300])

        # control dock on the right
        self.setCentralWidget(rolls)
        self._build_controls()
        self._build_log()

    def _wrap(self, title, view):
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(QLabel(f'<b>{title}</b>')); lay.addWidget(view)
        return w

    def _build_controls(self):
        panel = QWidget(); v = QVBoxLayout(panel)

        # --- selection / editing tools
        sel = QGroupBox('Selection / editing')
        sv = QVBoxLayout(sel)
        self.sel_label = QLabel('0 notes selected')
        sv.addWidget(self.sel_label)
        locks = QHBoxLayout()
        for txt, attr in [('Lock P', 0), ('Lock V', 1), ('Lock D', 2), ('Lock T', 3)]:
            b = QPushButton(txt); b.clicked.connect(lambda _, a=attr: self._toggle_lock(a))
            locks.addWidget(b)
        sv.addLayout(locks)
        row = QHBoxLayout()
        b_nul = QPushButton('Insert NUL'); b_nul.clicked.connect(self._insert_nul); row.addWidget(b_nul)
        b_del = QPushButton('Delete → NUL'); b_del.clicked.connect(self._delete_selected); row.addWidget(b_del)
        b_rm = QPushButton('Remove'); b_rm.clicked.connect(self._remove_selected); row.addWidget(b_rm)
        sv.addLayout(row)
        row2 = QHBoxLayout()
        b_cl = QPushButton('Clear locks'); b_cl.clicked.connect(self._clear_locks); row2.addWidget(b_cl)
        b_re = QPushButton('Reset edits'); b_re.clicked.connect(self._reset_edits); row2.addWidget(b_re)
        sv.addLayout(row2)
        v.addWidget(sel)

        # --- edit selected note(s): pitch / velocity / duration / time-shift.
        # Changing a field applies that attribute to EVERY selected note. Works
        # for real notes and inserted/deleted NUL notes (pitch via the NUL box).
        ebox = QGroupBox('Edit selected note(s)')
        eg = QGridLayout(ebox)
        self.ed_nul = QCheckBox('NUL (no pitch)'); self.ed_nul.toggled.connect(self._ed_nul)
        eg.addWidget(self.ed_nul, 0, 0, 1, 2)
        eg.addWidget(QLabel('pitch'), 1, 0)
        self.ed_pitch = QSpinBox(); self.ed_pitch.setRange(0, core.MAX_PITCH)
        self.ed_pitch.valueChanged.connect(self._ed_pitch); eg.addWidget(self.ed_pitch, 1, 1)
        eg.addWidget(QLabel('velocity'), 2, 0)
        self.ed_vel = QSpinBox(); self.ed_vel.setRange(0, core.MAX_VEL)
        self.ed_vel.valueChanged.connect(self._ed_vel); eg.addWidget(self.ed_vel, 2, 1)
        eg.addWidget(QLabel('duration (s)'), 3, 0)
        self.ed_dur = QDoubleSpinBox(); self.ed_dur.setRange(0.0, 20.0)
        self.ed_dur.setSingleStep(0.02); self.ed_dur.setDecimals(2)
        self.ed_dur.valueChanged.connect(self._ed_dur); eg.addWidget(self.ed_dur, 3, 1)
        eg.addWidget(QLabel('time-shift (s)'), 4, 0)
        self.ed_shift = QDoubleSpinBox(); self.ed_shift.setRange(0.0, 20.0)
        self.ed_shift.setSingleStep(0.02); self.ed_shift.setDecimals(2)
        self.ed_shift.valueChanged.connect(self._ed_shift); eg.addWidget(self.ed_shift, 4, 1)
        self._edit_widgets = [self.ed_nul, self.ed_pitch, self.ed_vel, self.ed_dur, self.ed_shift]
        for w in self._edit_widgets:
            w.setEnabled(False)
        v.addWidget(ebox)

        # --- corruption
        cbox = QGroupBox('Corruption')
        cv = QVBoxLayout(cbox)
        self.corr_knobs = KnobPanel('Corruption parameters')
        cv.addWidget(self.corr_knobs)
        self.corr_out = self._dir_row(cv, 'Output dir:', str(Path.cwd() / 'corrupted'))
        seedrow = QHBoxLayout()
        self.corr_seed_on = QCheckBox('seed'); seedrow.addWidget(self.corr_seed_on)
        self.corr_seed = QSpinBox(); self.corr_seed.setRange(0, 2**31 - 1); self.corr_seed.setValue(42)
        seedrow.addWidget(self.corr_seed); seedrow.addStretch(1)
        cv.addLayout(seedrow)
        self.btn_corr = QPushButton('Apply Corruption'); self.btn_corr.clicked.connect(self.apply_corruption)
        cv.addWidget(self.btn_corr)
        if _HAS_AUDIO:
            b = QPushButton('▶ Corrupted'); b.clicked.connect(lambda: self._play('corrupted')); cv.addWidget(b)
        v.addWidget(cbox)

        # --- prediction
        pbox = QGroupBox('Prediction')
        pv = QVBoxLayout(pbox)
        self.model_edit = self._path_row(pv, 'Model:', self._default_model(), pick_dir=True)
        self.pred_knobs = KnobPanel('Prediction (conditioning) parameters')
        pv.addWidget(self.pred_knobs)
        strow = QHBoxLayout()
        strow.addWidget(QLabel('Refining Steps:'))
        self.steps = QSpinBox(); self.steps.setRange(0, 200); self.steps.setValue(0); strow.addWidget(self.steps)
        strow.addWidget(QLabel('Temp:'))
        self.temp = QDoubleSpinBox(); self.temp.setRange(0.0, 5.0); self.temp.setSingleStep(0.1); self.temp.setDecimals(2)
        strow.addWidget(self.temp); strow.addStretch(1)
        pv.addLayout(strow)
        self.pred_out = self._dir_row(pv, 'Output dir:', str(Path.cwd() / 'predicted'))
        self.btn_pred = QPushButton('Apply Prediction'); self.btn_pred.clicked.connect(self.apply_prediction)
        pv.addWidget(self.btn_pred)
        if _HAS_AUDIO:
            b = QPushButton('▶ Predicted'); b.clicked.connect(lambda: self._play('predicted')); pv.addWidget(b)
        v.addWidget(pbox)
        v.addStretch(1)

        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(panel)
        scroll.setMinimumWidth(360)
        from PyQt6.QtWidgets import QDockWidget
        dock = QDockWidget('Controls', self); dock.setWidget(scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _build_log(self):
        from PyQt6.QtWidgets import QDockWidget
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(2000)
        dock = QDockWidget('Log', self); dock.setWidget(self.log)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)

    def _dir_row(self, layout, label, default):
        row = QHBoxLayout(); row.addWidget(QLabel(label))
        edit = QLineEdit(default); row.addWidget(edit)
        b = QPushButton('…'); b.setFixedWidth(30)
        b.clicked.connect(lambda: self._browse_dir(edit)); row.addWidget(b)
        layout.addLayout(row)
        return edit

    def _path_row(self, layout, label, default, pick_dir=False):
        row = QHBoxLayout(); row.addWidget(QLabel(label))
        edit = QLineEdit(default); row.addWidget(edit)
        b = QPushButton('…'); b.setFixedWidth(30)
        b.clicked.connect(lambda: self._browse_path(edit, pick_dir)); row.addWidget(b)
        layout.addLayout(row)
        return edit

    def _browse_dir(self, edit):
        d = QFileDialog.getExistingDirectory(self, 'Choose directory', edit.text() or str(Path.cwd()))
        if d:
            edit.setText(d)

    def _browse_path(self, edit, pick_dir):
        if pick_dir:
            d = QFileDialog.getExistingDirectory(self, 'Choose model dir', edit.text() or str(Path.cwd()))
            if d:
                edit.setText(d)
        else:
            f, _ = QFileDialog.getOpenFileName(self, 'Choose checkpoint', '', 'Checkpoint (*.pt);;All (*)')
            if f:
                edit.setText(f)

    def _default_model(self):
        cand = Path(_ROOT) / 'saved_models' / 'tiny' / 'MistakeSimCorruptionV2'
        return str(cand) if cand.exists() else ''

    # ---- file loading -----------------------------------------------------
    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open MIDI or SME text', '',
            'Music (*.mid *.midi *.txt);;All (*)')
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            notes = core.parse_file_to_notes(path)
        except Exception as e:
            QMessageBox.critical(self, 'Load failed', str(e))
            return
        self.input_path = str(path)
        self.stem = Path(path).stem
        self.notes = notes
        self.input_view.set_notes(self.notes)
        self.result_view.set_notes([])
        self._wavs = {'input': None, 'corrupted': None, 'predicted': None}
        msg = f'{Path(path).name} — {len(notes)} notes'
        if len(notes) > MAX_NOTES:
            msg += f'  (>{MAX_NOTES}; runs use the first {MAX_NOTES})'
        self.file_label.setText('  ' + msg + '  ')
        self._log(f'Loaded {path} ({len(notes)} notes)')
        self.input_view.resetTransform()
        self.result_view.resetTransform()
        self._update_sel_label()

    # ---- editing ----------------------------------------------------------
    def _toggle_lock(self, attr):
        idx = self.input_view.selected_indices()
        if not idx:
            return
        field = ['lock_pitch', 'lock_vel', 'lock_dur', 'lock_shift'][attr]
        # toggle: if all selected already locked on this attr, unlock; else lock
        all_on = all(getattr(self.notes[i], field) for i in idx)
        for i in idx:
            setattr(self.notes[i], field, not all_on)
        self.input_view.repaint_notes()
        self._log(f'{"Unlocked" if all_on else "Locked"} {field} on {len(idx)} note(s)')

    def _insert_nul(self):
        idx = self.input_view.selected_indices()
        pos = (idx[0] + 1) if idx else len(self.notes)
        if len(self.notes) >= MAX_NOTES:
            QMessageBox.information(self, 'Full',
                                    f'Sequence already has {len(self.notes)} notes '
                                    f'(model holds {MAX_NOTES}).')
            return
        core.insert_nul_at(self.notes, pos)
        self.input_view.set_notes(self.notes)
        self._log(f'Inserted NUL at note {pos}')

    def _clear_locks(self):
        for n in self.notes:
            n.lock_pitch = n.lock_vel = n.lock_dur = n.lock_shift = False
        self.input_view.repaint_notes()
        self._log('Cleared all locks')

    def _reset_edits(self):
        if self.input_path:
            self.load_path(self.input_path)

    def _update_sel_label(self):
        self.sel_label.setText(f'{len(self.input_view.selected_indices())} notes selected')

    def _on_selection_changed(self):
        """Update the count label and repopulate the Edit panel from the first
        selected note (guarded so setting the fields doesn't re-apply them)."""
        self._update_sel_label()
        if not hasattr(self, 'ed_vel'):
            return
        # Filter out any stale indices (defensive: a signal could arrive with a
        # selection that no longer maps into the current notes list).
        idx = [i for i in self.input_view.selected_indices() if 0 <= i < len(self.notes)]
        self._loading_edit = True
        for w in self._edit_widgets:
            w.setEnabled(bool(idx))
        if idx:
            n = self.notes[idx[0]]
            is_nul = n.is_nul
            self.ed_nul.setChecked(is_nul)
            self.ed_pitch.setEnabled(not is_nul)
            if not is_nul:
                self.ed_pitch.setValue(core._tok_val(n.pitch) or 0)
            self.ed_vel.setValue(core._tok_val(n.vel) or 0)
            d, s = core._tok_val(n.dur), core._tok_val(n.shift)
            self.ed_dur.setValue(float(core.TIME_BINS[d]) if d is not None else 0.0)
            self.ed_shift.setValue(float(core.TIME_BINS[s]) if s is not None else 0.0)
        self._loading_edit = False

    def _apply_edit(self, fn):
        """Apply mutation `fn` to every selected note, then rebuild while keeping
        the selection (so several attributes can be edited in a row)."""
        if self._loading_edit:
            return
        idx = self.input_view.selected_indices()
        if not idx:
            return
        for i in idx:
            fn(self.notes[i])
        self.input_view.set_notes(self.notes, select=idx)

    def _ed_pitch(self):
        if self.ed_nul.isChecked():
            return
        p = self.ed_pitch.value()
        self._apply_edit(lambda n: setattr(n, 'pitch', core.pitch_token(p)))

    def _ed_nul(self):
        nul = self.ed_nul.isChecked()
        self.ed_pitch.setEnabled(not nul)
        if self._loading_edit:
            return
        if nul:
            self._apply_edit(lambda n: setattr(n, 'pitch', core.NUL))
        else:
            p = self.ed_pitch.value()
            self._apply_edit(lambda n: setattr(n, 'pitch', core.pitch_token(p)))

    def _ed_vel(self):
        v = self.ed_vel.value()
        self._apply_edit(lambda n: setattr(n, 'vel', core.vel_token(v)))

    def _ed_dur(self):
        b = core.quantize_sec(self.ed_dur.value())
        self._apply_edit(lambda n: setattr(n, 'dur', core.dur_token(b)))

    def _ed_shift(self):
        b = core.quantize_sec(self.ed_shift.value())
        self._apply_edit(lambda n: setattr(n, 'shift', core.shift_token(b)))

    def _delete_selected(self):
        idx = self.input_view.selected_indices()
        if not idx:
            return
        core.delete_notes(self.notes, idx)
        self.input_view.set_notes(self.notes, select=idx)
        self._log(f'Deleted {len(idx)} note(s) → NUL (pitch removed, timing kept)')

    def _remove_selected(self):
        idx = self.input_view.selected_indices()
        if not idx:
            return
        core.remove_notes(self.notes, idx)      # end-to-start; time donated to prev
        self.input_view.set_notes(self.notes)   # indices changed; drop selection
        self._log(f'Removed {len(idx)} note(s) (time-shift donated to previous note)')

    # ---- zoom -------------------------------------------------------------
    def _zoom(self, f):
        self.input_view.zoom(f); self.result_view.zoom(f)

    def _fit(self):
        for view in (self.input_view, self.result_view):
            if view.notes:
                view.fitInView(view._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    # ---- runs -------------------------------------------------------------
    def _notes_for_run(self):
        if len(self.notes) > MAX_NOTES:
            self._log(f'Note: using first {MAX_NOTES} of {len(self.notes)} notes.')
        return self.notes[:MAX_NOTES]

    def _prep_corruption(self):
        if not self.input_path:
            raise RuntimeError('No file loaded.')
        # Corruption uses the CLEAN loaded input (manual locks / NUL inserts are
        # prediction concepts). Re-parsing keeps the corruptor's "no NULs yet"
        # contract and leaves PAD room for insertions on short files.
        notes = core.parse_file_to_notes(self.input_path)
        out_dir = Path(self.corr_out.text()); out_dir.mkdir(parents=True, exist_ok=True)
        sme = core.write_sme(notes, self._tmp / 'corr_input.txt')
        name = f'{self.stem}_corrupted'
        seed = int(self.corr_seed.value()) if self.corr_seed_on.isChecked() else None
        cmd = core.corruption_cmd(sys.executable, sme, out_dir, self.corr_knobs.knobs(),
                                  name=name, seed=seed)
        return cmd, str(out_dir / f'{name}.txt')

    def _prep_prediction(self):
        if not self.notes:
            raise RuntimeError('No file loaded.')
        model = self.model_edit.text().strip()
        if not model:
            raise RuntimeError('Choose a model checkpoint first.')
        notes = self._notes_for_run()
        out_dir = Path(self.pred_out.text()); out_dir.mkdir(parents=True, exist_ok=True)
        sme = core.write_sme(notes, self._tmp / 'pred_input.txt')
        mask_csv = None
        if core.any_locks(notes):
            mask_csv = core.write_mask_csv(notes, self._tmp / 'pred_mask.csv')
        name = f'{self.stem}_predicted'
        cmd = core.prediction_cmd(sys.executable, model, sme, out_dir,
                                  self.pred_knobs.knobs(), refining_steps=int(self.steps.value()),
                                  mask_csv=mask_csv, name=name,
                                  temperature=float(self.temp.value()))
        return cmd, str(out_dir / f'{name}.txt')

    def apply_corruption(self):
        self._run(self._prep_corruption, 'corrupted')

    def apply_prediction(self):
        self._run(self._prep_prediction, 'predicted')

    def _run(self, prep, kind):
        if self._worker and self._worker.isRunning():
            QMessageBox.information(self, 'Busy', 'A run is already in progress.')
            return
        try:
            cmd, result_txt = prep()
        except Exception as e:
            QMessageBox.warning(self, 'Cannot run', str(e))
            return
        self.btn_corr.setEnabled(False); self.btn_pred.setEnabled(False)
        self._log(f'--- {kind} run started ---')
        self._worker = RunWorker(cmd, kind, result_txt)
        self._worker.line.connect(self._log)
        self._worker.finished_run.connect(self._run_done)
        self._worker.start()

    def _run_done(self, rc, kind, result_txt):
        self.btn_corr.setEnabled(True); self.btn_pred.setEnabled(True)
        self._log(f'--- {kind} run finished (rc={rc}) ---')
        if rc == 0 and Path(result_txt).exists():
            try:
                self.result_view.set_notes(core.parse_file_to_notes(result_txt))
                self.result_view.resetTransform()
            except Exception as e:
                self._log(f'!! could not load result: {e}')
            wav = str(Path(result_txt).with_suffix('.wav'))
            self._wavs[kind] = wav if Path(wav).exists() else None
        elif rc != 0:
            QMessageBox.warning(self, f'{kind} failed', f'Return code {rc}. See log.')

    # ---- playback ---------------------------------------------------------
    def play_input(self):
        if not self.notes:
            return
        try:
            _, wav = core.render_notes(self._notes_for_run(), str(self._tmp / 'input_play'))
            self._wavs['input'] = wav
            self._play('input')
        except Exception as e:
            self._log(f'!! input render failed: {e}')

    def _play(self, kind):
        if not _HAS_AUDIO:
            return
        wav = self._wavs.get(kind)
        if not wav or not Path(wav).exists():
            self._log(f'(no {kind} audio yet)')
            return
        self._player.setSource(QUrl.fromLocalFile(wav))
        self._player.play()
        self._log(f'▶ playing {kind}')

    # ---- log --------------------------------------------------------------
    def _log(self, msg):
        self.log.appendPlainText(str(msg))


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        win.load_path(sys.argv[1])
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
