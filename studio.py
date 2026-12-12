#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
artprojector studio
===================

One window for the whole easel: the canvases, the calibration, the projector
or the monitor standing beside the easel, and the references.

    python studio.py

The design is in STUDIO-DESIGN.md. Three things from it decide how this file
is written, and they are worth repeating where they are implemented:

  * There is one coordinate system - millimetres on the canvas, origin at its
    bottom-right corner. Everything else is a *view* of it. You never choose a
    field file; you choose a view, and the view knows its map.

  * "Checked" is an event, not a quality. Nothing here prints a green tick for
    a converged fit. Self-consistency is exactly what survives every failure
    this project is about, so the only word allowed is one with a date on it.

  * The command line stays the ground truth. Every calibration step runs the
    existing CLI, unchanged, and shows the exact command, copy-pasteable. The
    shell scripts keep working against the same files, forever.

Keyboard, and nothing else. There is no pedal and no phone remote: a second
USB keyboard on the taboret is the whole answer, and every function in the
paint room has a single-key binding that needs no modifier and no looking.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# PySide6 first, then cv2. opencv-python ships its own Qt5 and points
# QT_QPA_PLATFORM_PLUGIN_PATH at it on import, which is a loaded gun aimed at
# any Qt6 app in the same process - so the variable goes straight back out
# again. (Qt6 finds its own plugins regardless; this is insurance against a
# future opencv build that is less polite.)
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QProcess, QThread, Signal

import cv2                                                      # noqa: E402
for _k in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    os.environ.pop(_k, None)

import numpy as np                                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import artprojector as ap                                       # noqa: E402
import fieldproj as fp                                          # noqa: E402
import project as pj                                            # noqa: E402
import projcalib as pc                                          # noqa: E402

from core import commands, display, fieldio, staleness          # noqa: E402
from core import alignments as align_mod                        # noqa: E402
from core import camera as cam_mod                              # noqa: E402
from core import compose as cmp_mod                             # noqa: E402
from core import profile as prof                                # noqa: E402

APP = "artprojector studio"

# --------------------------------------------------------------------------
#  look
# --------------------------------------------------------------------------
# A studio is dim and a projector is on. Light chrome beside a dark canvas is
# a lamp in the painter's face, so the whole application is dark - and the
# output surface is pure black, always, because it is pointed at the work.
BG = "#16181c"
BG2 = "#1e2126"
BG3 = "#262a31"
FG = "#d8dce3"
DIM = "#8b93a1"
OK_C = "#6fcf7f"
WARN = "#e4b55c"
BAD = "#e8705f"
ACC = "#6aa7e8"
HATCH = "#3a3f49"

STYLE = f"""
QWidget {{ background: {BG}; color: {FG};
           font-family: "Inter", "Segoe UI", "Helvetica Neue", sans-serif;
           font-size: 13px; }}
QFrame#card {{ background: {BG2}; border: 1px solid {BG3}; border-radius: 10px; }}
QFrame#panel {{ background: {BG2}; border: 1px solid {BG3}; border-radius: 8px; }}
QFrame#card QLabel, QFrame#panel QLabel {{ background: transparent;
                                           border: none; }}
QLabel#h1 {{ font-size: 22px; font-weight: 600; }}
QLabel#h2 {{ font-size: 15px; font-weight: 600; }}
QLabel#dim {{ color: {DIM}; }}
QLabel#warn {{ color: {WARN}; }}
QLabel#bad {{ color: {BAD}; }}
QLabel#ok {{ color: {OK_C}; }}
QPushButton {{ background: {BG3}; border: 1px solid #343a44; border-radius: 6px;
               padding: 7px 14px; }}
QPushButton:hover {{ background: #2f353e; }}
QPushButton:disabled {{ color: #5a606b; background: #202329; }}
QPushButton#primary {{ background: {ACC}; color: #0d1116; font-weight: 600;
                       border: none; }}
QPushButton#primary:hover {{ background: #7fb4ee; }}
QPushButton#tab {{ background: transparent; border: none; border-radius: 0;
                   padding: 10px 16px; color: {DIM}; }}
QPushButton#tab:checked {{ color: {FG}; border-bottom: 2px solid {ACC}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {BG}; border: 1px solid #343a44; border-radius: 6px;
    padding: 5px 8px; }}
QLineEdit#required[empty="true"] {{ border: 1px solid {BAD}; }}
QPlainTextEdit {{ background: #101216; border: 1px solid {BG3};
                  border-radius: 6px; font-family: "JetBrains Mono",
                  "DejaVu Sans Mono", monospace; font-size: 12px; }}
QListWidget {{ background: {BG}; border: 1px solid {BG3}; border-radius: 6px; }}
QListWidget::item:selected {{ background: {BG3}; color: {FG}; }}
QScrollArea {{ border: none; }}
QToolTip {{ background: {BG3}; color: {FG}; border: 1px solid #40464f; }}
"""


# Qt6 keyboard modifiers are a scoped enum and `int()` REFUSES them - it
# raises TypeError, inside a key handler, where Qt swallows the traceback and
# the only symptom is that no key does anything. Both directions go through
# here so there is one place to be wrong.
SHIFT_MASK = int(getattr(Qt.ShiftModifier, "value", Qt.ShiftModifier))


def mods_int(m) -> int:
    """A Qt6 KeyboardModifiers as a plain int."""
    try:
        return int(m.value)
    except AttributeError:
        try:
            return int(m)
        except (TypeError, ValueError):
            return 0


def lbl(text, kind=None, wrap=False):
    w = QtWidgets.QLabel(text)
    if kind:
        w.setObjectName(kind)
    w.setWordWrap(wrap)
    return w


def letterbox(img, w, h):
    """Fit a picture into w x h without cropping it or changing its shape."""
    out = np.zeros((max(1, h), max(1, w), 3), np.uint8)
    ih, iw = img.shape[:2]
    sc = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * sc)), max(1, int(ih * sc))
    fit = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y:y + nh, x:x + nw] = fit
    return out


def bgr_to_qimage(bgr: np.ndarray) -> QtGui.QImage:
    """Wrap a BGR frame as a QImage. The caller keeps the array alive."""
    bgr = np.ascontiguousarray(bgr)
    h, w = bgr.shape[:2]
    if bgr.ndim == 2:
        return QtGui.QImage(bgr.data, w, h, bgr.strides[0],
                            QtGui.QImage.Format_Grayscale8)
    return QtGui.QImage(bgr.data, w, h, bgr.strides[0],
                        QtGui.QImage.Format_BGR888)


# ==========================================================================
#  THE OUTPUT SURFACE
# ==========================================================================
class OutputWindow(QtWidgets.QWidget):
    """A screen with canvas pixels on it and nothing else.

    Rule 5 of the design, implemented rather than promised: this widget has
    **zero child widgets and exactly one paint call**. There is no HUD here,
    no cursor, no frame, no label, no status - not because of discipline but
    because there is nowhere to put one. A HUD on the output is a HUD painted
    onto the painting.

    It also forwards every keypress to the application, so it does not matter
    which of the two windows the window manager handed focus to. That is the
    whole keyboard design: a second keyboard beside the easel talks to
    whichever window has focus, and both windows answer the same.
    """

    keyPressed = Signal(int, int)        # key, modifiers

    def __init__(self, title="projection"):
        super().__init__(None)
        self.setWindowTitle(title)
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setCursor(Qt.BlankCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self._img = None
        self._buf = None
        self._scaled = False
        p = self.palette()
        p.setColor(QtGui.QPalette.Window, QtGui.QColor("#000000"))
        self.setPalette(p)
        self.setAutoFillBackground(True)

    # -- placement ---------------------------------------------------------
    def place(self, screen: display.Screen | None):
        """Put the surface on a named screen and fill it.

        `setScreen` before `showFullScreen` is the portable way and the only
        one that works under native Wayland, where a client may not position
        its own window at all. We ask, then verify - see `verify()`."""
        self.show()                      # a window handle has to exist first
        handle = self.windowHandle()
        if screen is not None and handle is not None:
            for qs in QtGui.QGuiApplication.screens():
                if qs.name() == screen.name:
                    handle.setScreen(qs)
                    self.setGeometry(qs.geometry())
                    break
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def verify(self, screen, spec=None) -> list[str]:
        h = self.windowHandle()
        return display.verify_placement(h, screen, spec) if h else []

    # -- the one paint call ------------------------------------------------
    def show_bgr(self, bgr: np.ndarray | None):
        if bgr is None:
            self._img = self._buf = None
        else:
            self._buf = np.ascontiguousarray(bgr)
            self._img = bgr_to_qimage(self._buf)
        self.update()

    def blank(self):
        self.show_bgr(None)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#000000"))
        if self._img is None:
            return
        iw, ih = self._img.width(), self._img.height()
        w, h = self.width(), self.height()
        if (iw, ih) == (w, h):
            p.drawImage(0, 0, self._img)             # 1:1, the only good case
        else:
            # Resampling here is a silent geometric error, so it is done with
            # a visible policy: centre at native size rather than stretch, and
            # the status bar says the surface is the wrong size.
            p.drawImage((w - iw) // 2, (h - ih) // 2, self._img)

    def keyPressEvent(self, ev):
        self.keyPressed.emit(int(ev.key()), mods_int(ev.modifiers()))

    def closeEvent(self, ev):
        ev.ignore()
        self.hide()


# ==========================================================================
#  THE CANVAS DIAGRAM
# ==========================================================================
class CanvasDiagram(QtWidgets.QWidget):
    """Canvas-millimetre space, drawn to scale. Present in every room.

    Every geometric fact in the application is a statement about this picture:
    the canvas, the printed sheet inside it, the region actually measured, and
    everything outside that region **hatched**. The hatching is not decoration
    - it is the design's rule 3. A measurement that covers a third of the
    canvas is a fact the painter has to be able to see without reading a
    percentage in a status bar, because that number is the one most likely to
    be large and least likely to be read.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(150, 190)
        self.canvas = None
        self.hull = None
        self.proj_hull = None
        self.coverage = None
        self.caption = ""

    def set_canvas(self, canvas):
        self.canvas = canvas
        self.hull = self.proj_hull = self.coverage = None
        if canvas is not None:
            try:
                self.hull = fieldio.hull_mm(canvas.field_path)
                self.coverage = fieldio.coverage(canvas, canvas.field_path)
                self.proj_hull = fieldio.hull_mm(canvas.projfield_path)
            except Exception:
                pass
        self.update()

    # -- mm -> widget px ---------------------------------------------------
    def _tx(self):
        c = self.canvas
        W, H = c.canvas_w_mm, c.canvas_h_mm
        pad = 14
        aw, ah = self.width() - 2 * pad, self.height() - 2 * pad - 16
        s = min(aw / W, ah / H)
        ox = pad + (aw - W * s) / 2
        oy = pad + (ah - H * s) / 2

        def T(x, y):
            # world origin is the BOTTOM-RIGHT corner, x and y negative on the
            # canvas, which is why this looks inside out.
            return QtCore.QPointF(ox + (x + W) * s, oy + (y + H) * s)

        return T, s, ox, oy, W, H

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        if self.canvas is None:
            return
        c = self.canvas
        T, s, ox, oy, W, H = self._tx()
        rect = QtCore.QRectF(T(-W, -H), T(0.0, 0.0))

        # the canvas
        p.fillRect(rect, QtGui.QColor("#20242b"))

        # everything NOT measured, hatched
        if self.hull is not None and len(self.hull) >= 3:
            full = QtGui.QPainterPath()
            full.addRect(rect)
            poly = QtGui.QPolygonF([T(x, y) for x, y in self.hull])
            known = QtGui.QPainterPath()
            known.addPolygon(poly)
            unknown = full.subtracted(known)
            p.setBrush(QtGui.QBrush(QtGui.QColor(HATCH), Qt.BDiagPattern))
            p.setPen(Qt.NoPen)
            p.drawPath(unknown)
            p.setBrush(Qt.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor(ACC), 1, Qt.DashLine))
            p.drawPolygon(poly)
        else:
            p.setBrush(QtGui.QBrush(QtGui.QColor(HATCH), Qt.BDiagPattern))
            p.setPen(Qt.NoPen)
            p.drawRect(rect)
            p.setBrush(Qt.NoBrush)

        # the printed sheet, anchored at the bottom-right corner
        sh = c.sheet_mm
        if sh:
            sw, shh = sh
            ax, ay = c.anchor_x_mm, c.anchor_y_mm
            sheet = QtCore.QRectF(T(-sw + ax, -shh + ay), T(ax, ay))
            p.setPen(QtGui.QPen(QtGui.QColor("#9aa3b2"), 1.4))
            p.drawRect(sheet)

        # the canvas edge, last and brightest
        p.setPen(QtGui.QPen(QtGui.QColor(FG), 1.8))
        p.drawRect(rect)

        # the origin corner - everything is measured from it
        p.setPen(QtGui.QPen(QtGui.QColor(WARN), 2))
        o = T(0.0, 0.0)
        p.drawLine(o + QtCore.QPointF(-9, 0), o)
        p.drawLine(o, o + QtCore.QPointF(0, -9))

        # caption
        p.setPen(QtGui.QColor(DIM))
        f = p.font()
        f.setPointSizeF(8.0)
        p.setFont(f)
        txt = f"{c.canvas_w_in:g}×{c.canvas_h_in:g}″"
        if self.coverage is not None:
            txt += f"   ·   {self.coverage * 100:.0f}% measured"
        elif self.hull is None:
            txt += "   ·   nothing measured"
        p.drawText(QtCore.QRectF(0, self.height() - 16, self.width(), 14),
                   Qt.AlignHCenter, txt)


# ==========================================================================
#  THE CONDUCTOR - running the real CLI, visibly
# ==========================================================================
class Conductor(QtWidgets.QFrame):
    """Runs the existing command-line tools and shows exactly what it ran.

    This is not a stopgap. It is the permanent implementation of rule 7: the
    CLI remains the ground truth, so the thing that calibrates is the thing
    that has always calibrated, with its own windows, its own hotkeys and its
    own HUD numbers - none of which this application is allowed to replace
    with a word."""

    finished = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.proc = None
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 12)

        row = QtWidgets.QHBoxLayout()
        self.cmd = QtWidgets.QLineEdit()
        self.cmd.setReadOnly(True)
        self.cmd.setPlaceholderText("nothing has been run yet")
        self.copy = QtWidgets.QPushButton("Copy")
        self.copy.clicked.connect(self._copy)
        self.stop = QtWidgets.QPushButton("Stop")
        self.stop.clicked.connect(self.kill)
        self.stop.setEnabled(False)
        row.addWidget(lbl("ran:", "dim"))
        row.addWidget(self.cmd, 1)
        row.addWidget(self.copy)
        row.addWidget(self.stop)
        v.addLayout(row)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(4000)
        v.addWidget(self.log, 1)

    def _copy(self):
        QtWidgets.QApplication.clipboard().setText(self.cmd.text())

    def busy(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def run(self, argv, note=""):
        if self.busy():
            self.append("[studio] something is already running; stop it first.")
            return False
        line = commands.display_line(argv)
        self.cmd.setText(line)
        self.log.clear()
        if note:
            self.append(f"# {note}")
        self.append(f"$ {line}\n")
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(commands.cwd()))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyRead.connect(self._read)
        self.proc.finished.connect(self._done)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.start(argv[0], [str(a) for a in argv[1:]])
        self.stop.setEnabled(True)
        return True

    def kill(self):
        if self.busy():
            self.proc.terminate()
            if not self.proc.waitForFinished(1500):
                self.proc.kill()

    def _read(self):
        data = bytes(self.proc.readAll()).decode("utf-8", "replace")
        self.append(data, raw=True)

    def _done(self, code, _status):
        self.append(f"\n[studio] exit {code}")
        self.stop.setEnabled(False)
        self.finished.emit(int(code))

    def append(self, text, raw=False):
        cur = self.log.textCursor()
        cur.movePosition(QtGui.QTextCursor.End)
        cur.insertText(text if raw else text + "\n")
        self.log.setTextCursor(cur)
        self.log.ensureCursorVisible()


# ==========================================================================
#  ROOM: CANVASES
# ==========================================================================
STATE_COLOR = {staleness.OK: OK_C, staleness.OUTDATED: WARN,
               staleness.MISSING: DIM, staleness.CONFLICT: BAD,
               staleness.BLOCKED: BAD}
STATE_WORD = {staleness.OK: "measured", staleness.OUTDATED: "older than the facts",
              staleness.MISSING: "never measured", staleness.CONFLICT: "disagrees",
              staleness.BLOCKED: "blocked"}


class CanvasCard(QtWidgets.QFrame):
    opened = Signal(object)

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.canvas = canvas
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(14, 14, 14, 14)
        h.setSpacing(16)

        diag = CanvasDiagram()
        diag.setFixedSize(130, 170)
        diag.set_canvas(canvas)
        h.addWidget(diag)

        v = QtWidgets.QVBoxLayout()
        v.setSpacing(4)
        v.addWidget(lbl(canvas.title or canvas.name, "h2"))
        v.addWidget(lbl(staleness.headline(canvas), "dim", wrap=True))
        v.addSpacing(6)

        g = staleness.graph(canvas)
        for key in ("template", "field", "projfield"):
            n = g[key]
            row = QtWidgets.QHBoxLayout()
            dot = QtWidgets.QLabel("●")
            dot.setStyleSheet(f"color: {STATE_COLOR.get(n.state, DIM)};")
            row.addWidget(dot)
            row.addWidget(lbl(n.label))
            txt = n.detail if n.state == staleness.OK else STATE_WORD.get(n.state, n.state)
            t = lbl(f"— {txt}", "dim")
            t.setToolTip("\n".join(n.reasons) if n.reasons else n.when)
            row.addWidget(t, 1)
            row.addWidget(lbl(n.when, "dim"))
            v.addLayout(row)

        v.addSpacing(8)
        # The two numbers nothing can ever measure, permanently on the card.
        v.addWidget(lbl(self._assumptions(canvas), "warn", wrap=True))
        v.addStretch(1)
        h.addLayout(v, 1)

        b = QtWidgets.QPushButton("Open")
        b.setObjectName("primary")
        b.clicked.connect(lambda: self.opened.emit(self.canvas))
        bv = QtWidgets.QVBoxLayout()
        bv.addStretch(1)
        bv.addWidget(b)
        h.addLayout(bv)

    @staticmethod
    def _assumptions(c):
        bits = []
        if c.why("anchor_x_mm") == prof.ASSUMED:
            bits.append(f"mounting offset {c.anchor_x_mm:g}/{c.anchor_y_mm:g} mm "
                        f"— assumed flush, never measured")
        if c.why("thickness_mm") == prof.ASSUMED:
            bits.append(f"sheet thickness {c.thickness_mm:g} mm — assumed")
        if not c.print_size:
            bits.append("the printed sheet has never been measured")
        return "   ·   ".join(bits)


class CanvasesRoom(QtWidgets.QWidget):
    opened = Signal(object)
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 20)
        head = QtWidgets.QHBoxLayout()
        head.addWidget(lbl("Canvases", "h1"))
        head.addStretch(1)
        imp = QtWidgets.QPushButton("Import a canvas-*.conf")
        imp.clicked.connect(self._import)
        new = QtWidgets.QPushButton("New canvas")
        new.clicked.connect(self._new)
        head.addWidget(imp)
        head.addWidget(new)
        v.addLayout(head)

        self.area = QtWidgets.QScrollArea()
        self.area.setWidgetResizable(True)
        self.inner = QtWidgets.QWidget()
        self.vbox = QtWidgets.QVBoxLayout(self.inner)
        self.vbox.setSpacing(12)
        self.vbox.addStretch(1)
        self.area.setWidget(self.inner)
        v.addWidget(self.area, 1)
        self.refresh()

    def refresh(self):
        while self.vbox.count():
            it = self.vbox.takeAt(0)
            if it.widget():
                # setParent(None) first: deleteLater() is deferred, and until
                # it runs the widget is still a child of this one and still
                # paints itself at its old geometry, over whatever replaced it.
                # Take the reference BEFORE reparenting - afterwards the
                # layout item no longer has one.
                wgt = it.widget()
                wgt.setParent(None)
                wgt.deleteLater()
        canvases = prof.all_canvases()
        if not canvases:
            self.vbox.addWidget(self._empty())
        for c in canvases:
            card = CanvasCard(c)
            card.opened.connect(self.opened.emit)
            self.vbox.addWidget(card)
        self.vbox.addStretch(1)

    def _empty(self):
        f = QtWidgets.QFrame()
        f.setObjectName("card")
        v = QtWidgets.QVBoxLayout(f)
        v.setContentsMargins(20, 20, 20, 20)
        v.addWidget(lbl("No canvases yet", "h2"))
        confs = prof.discover_confs()
        if confs:
            v.addWidget(lbl(
                "There are shell configs next to this program. They hold the "
                "one thing that cannot be guessed — the printed sheet as you "
                "measured it on the wall — so import them rather than typing "
                "it again.", "dim", wrap=True))
            for p in confs:
                b = QtWidgets.QPushButton(f"Import {p.name}")
                b.clicked.connect(lambda _=False, q=p: self._do_import(q))
                v.addWidget(b)
        else:
            v.addWidget(lbl("Make one with “New canvas”.", "dim"))
        return f

    def _import(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import a canvas conf", str(prof.home()), "conf (*.conf)")
        if fn:
            self._do_import(Path(fn))

    def _do_import(self, path):
        try:
            c = prof.import_conf(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, APP, f"{path.name}: {e}")
            return
        c.save()
        self.refresh()
        self.changed.emit()

    def _new(self):
        name, ok = QtWidgets.QInputDialog.getText(
            self, "New canvas", "What do you call it?  (e.g. “16x20 Metro”)")
        if not ok or not name.strip():
            return
        c = prof.Canvas(name=prof.slug(name), title=name.strip(),
                        field_file=f"field-{prof.slug(name)}.npz",
                        projfield_file=f"projfield-{prof.slug(name)}.npz",
                        overlay_adjust_file=f"field_adjust-{prof.slug(name)}.npz",
                        proj_adjust_file=f"projfield_adjust-{prof.slug(name)}.npz",
                        template_file=f"check-{prof.slug(name)}.png",
                        provenance={"print_size": prof.UNSET})
        c.save()
        self.refresh()
        self.changed.emit()
        self.opened.emit(c)


# ==========================================================================
#  ROOM: SET UP
# ==========================================================================
class SetupRoom(QtWidgets.QWidget):
    """The facts about the canvas, and the four steps that measure it.

    The form is `canvas-16x20.conf` as a form, and it keeps the conf's most
    important property: it is a witness statement. `print_size` has no
    default, because a uniform print scale is absorbed exactly by the
    homography and no residual anywhere downstream can ever notice it - so a
    GUI that helpfully pre-fills the nominal board size ships the one value
    that is silently wrong in the normal case.
    """
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = None
        self._loading = False
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(18)

        # ---- left: the facts --------------------------------------------
        left = QtWidgets.QVBoxLayout()
        left.addWidget(lbl("The facts about this canvas", "h1"))
        left.addWidget(lbl(
            "Nothing in the frame marks the edge of a canvas, and no residual "
            "anywhere can notice a sheet printed 4 % small. These are the "
            "values the software cannot check for you.", "dim", wrap=True))
        left.addSpacing(10)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setSpacing(9)

        self.title = QtWidgets.QLineEdit()
        form.addRow("Name", self.title)

        wh = QtWidgets.QHBoxLayout()
        self.cw = QtWidgets.QDoubleSpinBox(); self.cw.setRange(1, 120); self.cw.setDecimals(3)
        self.ch = QtWidgets.QDoubleSpinBox(); self.ch.setRange(1, 120); self.ch.setDecimals(3)
        wh.addWidget(self.cw); wh.addWidget(lbl("×")); wh.addWidget(self.ch)
        wh.addWidget(lbl("inches", "dim")); wh.addStretch(1)
        form.addRow("The canvas", wh)

        self.board = QtWidgets.QComboBox()
        self.board.addItems(sorted(self._boards()))
        form.addRow("The sheet on it", self.board)

        self.print_size = QtWidgets.QLineEdit()
        self.print_size.setObjectName("required")
        self.print_size.setPlaceholderText("measure it — e.g. 11.5x15.333")
        form.addRow("Measured across\nits border lines", self.print_size)

        self.cell_note = lbl("", "warn", wrap=True)
        form.addRow("", self.cell_note)

        anch = QtWidgets.QHBoxLayout()
        self.ax = QtWidgets.QDoubleSpinBox(); self.ax.setRange(-500, 500); self.ax.setDecimals(1)
        self.ay = QtWidgets.QDoubleSpinBox(); self.ay.setRange(-500, 500); self.ay.setDecimals(1)
        anch.addWidget(self.ax); anch.addWidget(self.ay); anch.addWidget(lbl("mm", "dim"))
        anch.addStretch(1)
        form.addRow("Gap to the\nbottom-right corner", anch)

        self.thick = QtWidgets.QDoubleSpinBox()
        self.thick.setRange(0, 50); self.thick.setDecimals(1); self.thick.setSingleStep(0.2)
        self.thick.setSuffix(" mm")
        form.addRow("The sheet sits\nabove the canvas by", self.thick)

        self.cam = QtWidgets.QSpinBox(); self.cam.setRange(0, 15)
        form.addRow("Camera", self.cam)

        self.screen = QtWidgets.QComboBox()
        form.addRow("Projector screen", self.screen)
        self.easel = QtWidgets.QComboBox()
        form.addRow("Easel monitor", self.easel)

        left.addLayout(form)
        self.blockers = lbl("", "bad", wrap=True)
        left.addWidget(self.blockers)
        left.addSpacing(8)

        brow = QtWidgets.QHBoxLayout()
        save = QtWidgets.QPushButton("Save"); save.setObjectName("primary")
        save.clicked.connect(self.save)
        exp = QtWidgets.QPushButton("Export as canvas-*.conf")
        exp.clicked.connect(self._export)
        brow.addWidget(save); brow.addWidget(exp); brow.addStretch(1)
        left.addLayout(brow)
        left.addStretch(1)
        root.addLayout(left, 3)

        # ---- right: the steps -------------------------------------------
        right = QtWidgets.QVBoxLayout()
        self.diagram = CanvasDiagram()
        self.diagram.setFixedHeight(230)
        right.addWidget(self.diagram)
        right.addWidget(lbl("The four steps", "h2"))
        right.addWidget(lbl(
            "Any of them, in any order. Each says what it makes stale. They "
            "run the command-line tools unchanged — same windows, same keys, "
            "same numbers.", "dim", wrap=True))
        self.stepbox = QtWidgets.QVBoxLayout()
        self.stepbox.setSpacing(8)
        right.addLayout(self.stepbox)
        self.cond = Conductor()
        self._pending = None
        self.cond.finished.connect(self._step_finished)
        right.addWidget(self.cond, 1)
        root.addLayout(right, 4)

        for w in (self.title, self.print_size):
            w.textChanged.connect(self._touch)
        for w in (self.cw, self.ch, self.ax, self.ay, self.thick):
            w.valueChanged.connect(self._touch)
        for w in (self.board, self.screen, self.easel):
            w.currentIndexChanged.connect(self._touch)
        self.cam.valueChanged.connect(self._touch)

    @staticmethod
    def _boards():
        import gridtarget as gt
        return list(gt.BOARDS.keys())

    # -- binding -----------------------------------------------------------
    def set_canvas(self, c):
        self.canvas = c
        self._loading = True
        self.title.setText(c.title or c.name)
        self.cw.setValue(c.canvas_w_in); self.ch.setValue(c.canvas_h_in)
        i = self.board.findText(c.board)
        if i >= 0:
            self.board.setCurrentIndex(i)
        self.print_size.setText(c.print_size or "")
        self.ax.setValue(c.anchor_x_mm); self.ay.setValue(c.anchor_y_mm)
        self.thick.setValue(c.thickness_mm); self.cam.setValue(c.cam)
        self._fill_screens()
        self._loading = False
        self._touch()

    def _fill_screens(self):
        scr = display.screens()
        for box, role in ((self.screen, "projector"), (self.easel, "easel")):
            box.blockSignals(True)
            box.clear()
            box.addItem("— none —", "")
            for s in scr:
                box.addItem(s.label(), s.name)
            want = self.canvas.output_screen(role) if self.canvas else ""
            j = box.findData(want)
            if j < 0 and want:
                # conf files store an index ('PROJ_DISPLAY=1'); resolve it to
                # a name now that we can see the screens, so the binding stops
                # depending on enumeration order.
                got = display.find(want, scr)
                if got is not None:
                    j = box.findData(got.name)
            if j < 0 and want:
                box.addItem(f"{want} (not connected now)", want)
                j = box.count() - 1
            box.setCurrentIndex(max(0, j))
            box.blockSignals(False)

    def _touch(self):
        if self._loading or self.canvas is None:
            return
        try:
            self._touch_inner()
        except Exception as e:
            # This runs on every keystroke in the form. A half-typed value is
            # the normal state of a field being filled in, and it must show
            # as a blocker, never as an exception out of a signal handler.
            self.blockers.setText(f"{type(e).__name__}: {e}")

    def _touch_inner(self):
        c = self._collect()
        self.print_size.setProperty("empty", "true" if not c.print_size else "false")
        self.print_size.style().unpolish(self.print_size)
        self.print_size.style().polish(self.print_size)
        cell = None
        try:
            cell = c.cell_mm
        except Exception as e:
            self.cell_note.setText(str(e))
        if cell:
            dev = (cell[0] / 25.4 - 1.0) * 100.0
            self.cell_note.setText(
                f"→ your cells measure {cell[0]:.2f} × {cell[1]:.2f} mm "
                f"(nominal 25.40, {dev:+.1f} %). Put a ruler on the board's "
                f"100 mm bar before you believe anything downstream.")
        elif not c.print_size:
            self.cell_note.setText(
                "→ required. A printer that scales by 4 % is the normal case, "
                "not the exception, and the error is invisible everywhere "
                "else in this program.")
        self.blockers.setText("\n".join(c.blockers()))
        self.diagram.set_canvas(c)
        self._rebuild_steps(c)

    def _collect(self):
        c = self.canvas
        outs = []
        for box, role in ((self.screen, "projector"), (self.easel, "easel")):
            name = box.currentData()
            if name:
                s = display.find(name)
                outs.append(prof.OutputSlot(
                    role=role, screen=name,
                    width=s.physical_width if s else 0,
                    height=s.physical_height if s else 0))
        pv = dict(c.provenance)
        txt = self.print_size.text().strip()
        if txt and txt != (c.print_size or ""):
            pv["print_size"] = prof.MEASURED
        elif not txt:
            pv["print_size"] = prof.UNSET
        if (self.ax.value(), self.ay.value()) != (c.anchor_x_mm, c.anchor_y_mm):
            pv["anchor_x_mm"] = pv["anchor_y_mm"] = prof.MEASURED
        if self.thick.value() != c.thickness_mm:
            pv["thickness_mm"] = prof.MEASURED
        return c.replace(
            title=self.title.text().strip() or c.name,
            canvas_w_in=self.cw.value(), canvas_h_in=self.ch.value(),
            board=self.board.currentText(), print_size=txt or None,
            anchor_x_mm=self.ax.value(), anchor_y_mm=self.ay.value(),
            thickness_mm=self.thick.value(), cam=self.cam.value(),
            outputs=tuple(outs), provenance=pv)

    def save(self):
        if self.canvas is None:
            return
        self.canvas = self._collect()
        self.canvas.save()
        self.changed.emit()
        self._touch()

    def reload(self):
        if self.canvas is not None and self.canvas.toml_path.exists():
            self.canvas = prof.load(self.canvas.toml_path)
        self._touch()

    def _export(self):
        if self.canvas is None:
            return
        c = self._collect()
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export conf", str(prof.home() / f"canvas-{c.name}.conf"),
            "conf (*.conf)")
        if fn:
            Path(fn).write_text(c.export_sh(), encoding="utf-8")
            self.cond.append(f"[studio] wrote {fn}")

    # -- the steps ---------------------------------------------------------
    def _run_step(self, key, fn, c, note):
        self._pending = key if key in ("template", "field", "projfield") else None
        # What the artifact looked like before the tool ran. A tool that
        # exits 0 has not necessarily written anything: `fieldproj calibrate`
        # exits 0 when you look at the old fit and quit, and stamping that as
        # a measurement is how a fit from yesterday comes to be recorded as
        # taken under today's facts.
        self._pending_mtime = (
            self._artifact_mtime(c, self._pending) if self._pending else 0.0)
        # Steps that open `--cam` need the device; the two that do not are
        # harmless to release for anyway, and releasing unconditionally means
        # there is no list to keep in step with commands.py.
        st = self.window()
        if hasattr(st, "release_camera"):
            st.release_camera(note.split(".")[0][:40] if note else "a command")
        self.cond.run(fn(c), note)

    @staticmethod
    def _artifact_mtime(c, key):
        try:
            return c.path(key).stat().st_mtime
        except (OSError, AttributeError, TypeError):
            return 0.0

    def _step_finished(self, code):
        # Stamp only on success, only for the artifact the step produces, and
        # only if that artifact was actually rewritten. A stamp says "these
        # are the facts this file was measured under"; stamping a file the
        # step left untouched turns the staleness graph from exact into
        # confidently wrong, which is worse than the timestamp guess it
        # replaced.
        pending = getattr(self, "_pending", None)
        if code == 0 and pending and self.canvas:
            if self._artifact_mtime(self.canvas, pending) > \
                    getattr(self, "_pending_mtime", 0.0):
                staleness.stamp(self.canvas, pending)
            else:
                self.cond.append(
                    f"[studio] {pending}: the step wrote nothing, so nothing "
                    f"was stamped - the file still dates from its last "
                    f"actual measurement.")
        done, self._pending = self._pending, None
        self.reload()
        # A finished step usually wrote a new field. The live views are
        # holding the old one, and a view that silently keeps a superseded
        # measurement is the exact failure this application exists to avoid.
        st = self.window()
        if code == 0 and done in ("field", "projfield", "template") and \
                hasattr(st, "reload_views"):
            st.reload_views()

    def _rebuild_steps(self, c):
        while self.stepbox.count():
            it = self.stepbox.takeAt(0)
            if it.widget():
                wgt = it.widget()
                wgt.setParent(None)
                wgt.deleteLater()
        g = staleness.graph(c)
        blocked = bool(c.blockers())
        for key, label, fn, why in commands.STEPS:
            f = QtWidgets.QFrame(); f.setObjectName("panel")
            h = QtWidgets.QHBoxLayout(f)
            h.setContentsMargins(12, 8, 12, 8)
            node = g.get(key if key != "check" else "field")
            dot = QtWidgets.QLabel("●")
            dot.setStyleSheet(f"color: {STATE_COLOR.get(node.state, DIM)};")
            h.addWidget(dot)
            col = QtWidgets.QVBoxLayout(); col.setSpacing(1)
            col.addWidget(lbl(label, "h2"))
            col.addWidget(lbl(why, "dim", wrap=True))
            h.addLayout(col, 1)
            b = QtWidgets.QPushButton("Run")
            b.setEnabled(not blocked)
            if blocked:
                b.setToolTip("\n".join(c.blockers()))
            b.clicked.connect(
                lambda _=False, f_=fn, c_=c, n_=why, k_=key:
                self._run_step(k_, f_, c_, n_))
            h.addWidget(b)
            self.stepbox.addWidget(f)


# ==========================================================================
#  THE LIVE CAMERA
# ==========================================================================
class ImageView(QtWidgets.QLabel):
    """Shows a frame, and turns mouse gestures into viewport changes.

    The gestures are the ones `fieldcalib.py overlay` already has, because
    they are already in the hands: wheel or right-drag zooms at the cursor,
    left-drag pans, Space resets. The arithmetic is overlay's too - the
    viewport is `{z, ox, oy}` in normalized units and goes straight into
    `ap.view_zoom_matrix`, so the zoom is folded into the warp rather than
    applied to the finished picture. That is what makes magnifying actually
    resolve more detail instead of enlarging the pixels it already drew."""

    zoomAt = Signal(float, float, float)      # x, y in image px; factor
    panBy = Signal(float, float)              # dx, dy in image px
    resetView = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMouseTracking(True)
        self._geom = (0, 0, 1.0)              # x0, y0, scale of the drawn image
        self._img_wh = (0, 0)
        self._drag = None
        self._last = None

    def set_frame(self, qimg: QtGui.QImage):
        w, h = max(1, self.width()), max(1, self.height())
        iw, ih = qimg.width(), qimg.height()
        sc = min(w / iw, h / ih)
        pm = QtGui.QPixmap.fromImage(qimg).scaled(
            max(1, int(iw * sc)), max(1, int(ih * sc)),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._geom = ((w - pm.width()) / 2.0, (h - pm.height()) / 2.0, sc)
        self._img_wh = (iw, ih)
        self.setPixmap(pm)

    def _to_image(self, pos):
        x0, y0, sc = self._geom
        if sc <= 0:
            return None
        ix = (pos.x() - x0) / sc
        iy = (pos.y() - y0) / sc
        iw, ih = self._img_wh
        if not (0 <= ix < max(1, iw) and 0 <= iy < max(1, ih)):
            return None
        return ix, iy

    # -- gestures ----------------------------------------------------------
    def wheelEvent(self, ev):
        p = self._to_image(ev.position())
        if p is None:
            return
        d = ev.angleDelta().y()
        if d:
            self.zoomAt.emit(p[0], p[1], 1.2 if d > 0 else 1 / 1.2)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._drag = "pan"
        elif ev.button() == Qt.RightButton:
            self._drag = "zoom"
        elif ev.button() == Qt.MiddleButton:
            self.resetView.emit()
            return
        self._last = ev.position()
        self.setCursor(Qt.ClosedHandCursor if self._drag == "pan"
                       else Qt.SizeVerCursor)

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self.unsetCursor()

    def mouseMoveEvent(self, ev):
        if self._drag is None or self._last is None:
            return
        _x0, _y0, sc = self._geom
        dx = (ev.position().x() - self._last.x()) / max(sc, 1e-9)
        dy = (ev.position().y() - self._last.y()) / max(sc, 1e-9)
        if self._drag == "pan":
            self.panBy.emit(dx, dy)
        else:
            iw, ih = self._img_wh
            self.zoomAt.emit(iw / 2.0, ih / 2.0, 1.0 - dy * 0.004)
        self._last = ev.position()


class CamWarmThread(QThread):
    """The camera->canvas dense map and the canvas->camera lattice.

    Together ~2.4 s at 2592x1944 on this machine, and they are the reason the
    command-line overlay prints "map built (0.77s)" and then runs smoothly:
    everything expensive happens once. On a GUI thread that is 2.4 s of frozen
    application, so it happens here instead, with the panel saying what it is
    doing."""
    done = Signal()
    failed = Signal(str)

    def __init__(self, view, w, h):
        super().__init__()
        self.view, self.w, self.h = view, w, h

    def run(self):
        try:
            self.view.warm(self.w, self.h)
            self.done.emit()
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class CameraPanel(QtWidgets.QWidget):
    """Live camera, with the model drawn into it. The calibration, visible.

    Two uses, and the difference between them is the whole point of the
    `--adjust none` distinction the shell scripts encode as two separate
    files:

      check_mode=True   every hand nudge is forced to zero and the panel says
                        so in its own chrome. This is a CHECK: a saved nudge
                        would hide exactly the error being looked for.
      check_mode=False  the saved nudge is kept, because here the question is
                        where to put a picture, not whether the model is right.
    """

    status = Signal(str)
    viewChanged = Signal()
    framed = Signal()

    def __init__(self, check_mode=False, parent=None):
        super().__init__(parent)
        self.check_mode = check_mode
        self.camera = None
        self.canvas = None
        self.view = None
        self.field = None
        self.geom = None
        self._warm = None
        self._seq = -1
        self._busy = False
        self._shown = None
        self.live = False
        self.fit = True

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        if check_mode:
            self.banner = lbl("", "warn", wrap=True)
            self.banner.setStyleSheet(
                f"background: #3a2f1c; color: {WARN}; border: 1px solid "
                f"#5a4a28; border-radius: 6px; padding: 7px 10px;")
            v.addWidget(self.banner)

        self.image = ImageView()
        self.image.setMinimumHeight(260)
        self.image.setStyleSheet(
            f"background: #000; border: 1px solid {BG3}; border-radius: 8px;")
        self.image.zoomAt.connect(self._zoom_at)
        self.image.panBy.connect(self._pan_by)
        self.image.resetView.connect(self.reset_view)
        v.addWidget(self.image, 1)

        row = QtWidgets.QHBoxLayout()
        self.start_b = QtWidgets.QPushButton("Start the camera")
        self.start_b.clicked.connect(self.toggle)
        row.addWidget(self.start_b)

        self.mode = QtWidgets.QComboBox()
        for m in cmp_mod.MODES:
            self.mode.addItem(cmp_mod.MODE_LABEL[m], m)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        row.addWidget(self.mode, 1)

        self.rect_b = QtWidgets.QPushButton("Corrected")
        self.rect_b.setCheckable(True)
        self.rect_b.setChecked(True)
        self.rect_b.setToolTip(
            "Corrected: the proportions undone, so the canvas looks square.\n"
            "Raw: the trapezoid the camera actually sees.")
        self.rect_b.toggled.connect(self._rect_changed)
        row.addWidget(self.rect_b)

        self.inv_b = QtWidgets.QPushButton("Invert")
        self.inv_b.setCheckable(True)
        self.inv_b.toggled.connect(self._inv_changed)
        row.addWidget(self.inv_b)
        v.addLayout(row)

        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(lbl("strength", "dim"))
        self.alpha = QtWidgets.QSlider(Qt.Horizontal)
        self.alpha.setRange(0, 100)
        self.alpha.setValue(75)
        self.alpha.valueChanged.connect(self._alpha_changed)
        row2.addWidget(self.alpha, 1)
        self.info = lbl("", "dim")
        row2.addWidget(self.info)
        v.addLayout(row2)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

    # -- binding -----------------------------------------------------------
    def attach(self, camera, canvas):
        self.stop()
        self.camera = camera
        self.canvas = canvas
        self.view = None
        self.field = self.geom = None
        if canvas is None:
            return
        try:
            self.field, self.geom = fieldio.load_camera_field(
                canvas.field_path, thickness=canvas.thickness_mm)
        except fieldio.WrongFieldKind as e:
            self.status.emit(str(e))
            self.start_b.setEnabled(False)
            return
        self.start_b.setEnabled(self.field is not None)
        if self.field is None:
            self.image.setText(
                "The camera has never been measured against this canvas.\n"
                "Set up → “Measure the camera”.")
            return
        self.image.setText("")
        self.view = cmp_mod.CameraView(self.field)
        self.view.mode = self.mode.currentData()
        self.view.rectified = self.rect_b.isChecked()
        self.view.alpha = self.alpha.value() / 100.0
        self.view.invert = self.inv_b.isChecked()
        ref = cv2.imread(str(canvas.template_path))
        if ref is None:
            self.status.emit(f"no template yet — Set up → “Draw the model”")
        self.view.set_reference(ref)
        if self.check_mode:
            # Forced, not defaulted. The file on disk is named out loud so
            # that a nudge that exists is never invisible, only inactive.
            self.view.set_adjust(pc.ZERO_ADJ)
            saved = fieldio.load_adjust(str(canvas.path("overlay_adjust")))
            extra = ("" if fieldio.adjust_is_zero(saved) else
                     f"  On disk, {canvas.overlay_adjust_file} holds "
                     f"{fieldio.describe_adjust(saved)} — ignored here.")
            self.banner.setText(
                "CHECK — every hand nudge forced to zero. The drawn markers "
                "must sit on the printed ones." + extra)
        else:
            saved = fieldio.load_adjust(str(canvas.path("overlay_adjust")))
            self.view.set_adjust(saved or pc.ZERO_ADJ)
        self._update_info()

    def set_reference_image(self, img):
        if self.view is not None:
            self.view.set_reference(img)

    # -- the placement -----------------------------------------------------
    def adjust(self):
        return tuple(self.view.adjust) if self.view else tuple(pc.ZERO_ADJ)

    def set_adjust(self, adj):
        if self.view is not None and not self.check_mode:
            self.view.set_adjust(adj)

    def nudge(self, key, mods=0) -> bool:
        """overlay's placement keys, unchanged. False if the key was not one.

        In check mode nothing moves: the view is forced to the measurement
        and a key that silently did nothing would be worse than one that is
        documented to. The caller says so in the banner."""
        if self.view is None or self.check_mode:
            return False
        K = Qt.Key
        shift = bool(int(mods) & SHIFT_MASK)
        a = list(self.view.adjust)
        step, sc, rot = pc.MOVE_MM, pc.SCALE_STEP, pc.ROT_DEG
        if key == K.Key_A:
            a[0] -= step
        elif key == K.Key_D:
            a[0] += step
        elif key == K.Key_W:
            a[1] -= step
        elif key == K.Key_S:
            a[1] += step
        elif key == K.Key_Z:
            a[2] /= sc; a[3] /= sc
        elif key == K.Key_X:
            a[2] *= sc; a[3] *= sc
        elif key == K.Key_BracketLeft:
            a[2] /= sc
        elif key == K.Key_BracketRight:
            a[2] *= sc
        elif key == K.Key_Minus:
            a[3] /= sc
        elif key == K.Key_Equal:
            a[3] *= sc
        elif key == K.Key_Comma:
            a[4] -= rot
        elif key == K.Key_Period:
            a[4] += rot
        elif key == K.Key_I and not shift:
            # lowercase i resets the placement, as in overlay; Shift+I is
            # invert and belongs to the picture, not to where it sits.
            a = list(pc.ZERO_ADJ)
        else:
            return False
        self.view.set_adjust(a)
        self.viewChanged.emit()
        return True

    # -- the viewport ------------------------------------------------------
    def _zoom_at(self, px, py, factor):
        """Zoom about the point under the cursor, as overlay does.

        The arithmetic is overlay's `zoom_at` verbatim: keep the world point
        under the cursor where it is while the magnification changes."""
        v = self.view
        if v is None:
            return
        W, H = max(1, v.view["W"]), max(1, v.view["H"])
        z = v.view["z"]
        nz = max(1.0, min(25.0, z * factor))
        if abs(nz - z) < 1e-9:
            return
        nx = v.view["ox"] + (px / W) / z
        ny = v.view["oy"] + (py / H) / z
        v.set_zoom(nz, nx - (px / W) / nz, ny - (py / H) / nz)
        self.viewChanged.emit()

    def _pan_by(self, dx, dy):
        v = self.view
        if v is None:
            return
        W, H = max(1, v.view["W"]), max(1, v.view["H"])
        z = v.view["z"]
        v.set_zoom(None, v.view["ox"] - dx / (W * z),
                   v.view["oy"] - dy / (H * z))
        self.viewChanged.emit()

    def reset_view(self):
        if self.view is not None:
            self.view.set_zoom(1.0, 0.0, 0.0)
            self.viewChanged.emit()

    def viewport(self) -> dict:
        v = self.view
        return {} if v is None else {"z": round(v.view["z"], 5),
                                     "ox": round(v.view["ox"], 6),
                                     "oy": round(v.view["oy"], 6)}

    def set_viewport(self, vp):
        if self.view is not None and vp:
            self.view.set_zoom(vp.get("z"), vp.get("ox"), vp.get("oy"))
            self.viewChanged.emit()

    # -- controls ----------------------------------------------------------
    def _mode_changed(self):
        if self.view:
            self.view.mode = self.mode.currentData()

    def _rect_changed(self, on):
        self.rect_b.setText("Corrected" if on else "Raw")
        if self.view:
            self.view.set_rectified(on)

    def _inv_changed(self, on):
        if self.view:
            self.view.invert = on

    def _alpha_changed(self, v):
        if self.view:
            self.view.alpha = v / 100.0

    # -- running -----------------------------------------------------------
    def toggle(self):
        self.stop() if self.live else self.start()

    def start(self):
        if self.camera is None or self.view is None or self.canvas is None:
            return
        prof.activate(self.canvas)
        if not self.camera.acquire(self):
            self.image.setText(self.camera.error or "the camera did not open")
            return
        self.live = True
        self.start_b.setText("Stop the camera")
        self.timer.start()
        self.status.emit(f"camera {self.camera.index} running")

    def stop(self):
        """Stop looking, and let the device go if nobody else wants it.

        Stopping a preview has to actually close the camera, because the
        next thing that wants it is usually a calibration run in another
        process, and a held device gets reported there as "camera #0
        delivers no usable frames" - which blames the hardware."""
        self.timer.stop()
        self.live = False
        self._seq = -1
        self.start_b.setText("Start the camera")
        if self._warm is not None:
            self._warm.wait(6000)
            self._warm = None
        if self.camera is not None:
            self.camera.release(self)
        # A frozen last frame looks exactly like a running camera, which is
        # how "Stop" came to look as if it had not worked.
        self._shown = None
        self.image.clear()
        self.image.setText("camera stopped")

    def _tick(self):
        if self.camera is None or self.view is None:
            return
        frame, seq = self.camera.latest()
        if frame is None or seq == self._seq or self._busy:
            if self.camera.error:
                self.info.setText(self.camera.error)
            return
        h, w = frame.shape[:2]
        if not self.view.ready(w, h):
            if self._warm is None:
                self.image.setText(
                    f"building the camera → canvas map for {w}×{h}…")
                prof.activate(self.canvas)
                self._warm = CamWarmThread(self.view, w, h)
                self._warm.done.connect(self._warmed)
                self._warm.failed.connect(
                    lambda m: self.image.setText(m))
                self._warm.start()
            return
        self._seq = seq
        self._busy = True
        try:
            out = self.view.render(frame)
        except Exception as e:
            self.info.setText(f"{type(e).__name__}: {e}")
            self.timer.stop()
            return
        finally:
            self._busy = False
        self._shown = out
        self.image.set_frame(bgr_to_qimage(out))
        self._update_info()
        self.framed.emit()

    def _warmed(self):
        self._warm = None
        self.image.setText("")

    def composed(self):
        """The last composed picture, for a second surface to show."""
        return self._shown

    def _update_info(self):
        if self.view is None:
            return
        cw, ch = (self.camera.size if self.camera else (0, 0))
        fps = self.camera.fps if self.camera else 0.0
        bits = [self.view.note()]
        if cw:
            bits.append(f"{cw}×{ch} · {fps:.0f} fps")
        self.info.setText("   ·   ".join(bits))


# ==========================================================================
#  ROOM: OVERLAY - the way to work when there is no projector
# ==========================================================================
class OverlayRoom(QtWidgets.QWidget):
    """`canvas-16x20-overlay.sh nadya-metro.jpg`, with its hands free.

    This is the main way of working when there is no projector: the live
    camera with the reference laid into it, on this screen or on a monitor
    beside the easel, and you draw by eye.

    Everything the shell script does is here and means the same thing - the
    saved nudge is kept (unlike the check, which forces it to zero), the
    arrows step through a folder, the render modes are the same four. Two
    things are added, and both come from what the script cannot do:

    * **zoom and pan**, folded into the warp rather than applied to the
      finished picture, so magnifying a fragment resolves more of the sensor
      instead of enlarging pixels;
    * **saved alignments**, because one placement is not enough. A photograph
      is not a projective image of a painting: the dress lines up and the
      face is two millimetres out, and which you want depends on what you are
      painting. F1..F8 recall; the list says which is which.
    """

    status = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = None
        self.camera = None
        self.studio = None
        self.refs = []
        self.ref_i = 0
        self.items = []
        self._easel_on = False

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        # ---- left: the reference set -------------------------------------
        left = QtWidgets.QVBoxLayout()
        left.addWidget(lbl("Reference", "h2"))
        self.reflist = QtWidgets.QListWidget()
        self.reflist.currentRowChanged.connect(self._pick_ref)
        left.addWidget(self.reflist, 1)
        left.addWidget(lbl("← → step through the set", "dim"))
        brow = QtWidgets.QHBoxLayout()
        for text, fn in (("File…", self._open_file), ("Folder…", self._open_dir),
                         ("Template", self._open_template)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            brow.addWidget(b)
        left.addLayout(brow)
        left.addSpacing(8)
        self.easel_b = QtWidgets.QPushButton("Send to the easel monitor  (E)")
        self.easel_b.setCheckable(True)
        self.easel_b.toggled.connect(self._easel_toggled)
        left.addWidget(self.easel_b)
        root.addLayout(left, 2)

        # ---- middle: the live view ---------------------------------------
        self.cam = CameraPanel(check_mode=False)
        self.cam.viewChanged.connect(self._refresh_place)
        self.cam.status.connect(self.status.emit)
        root.addWidget(self.cam, 6)

        # ---- right: where the picture sits -------------------------------
        right = QtWidgets.QVBoxLayout()
        right.addWidget(lbl("Where the picture sits", "h2"))
        self.place = lbl("", "dim", wrap=True)
        right.addWidget(self.place)
        right.addWidget(lbl(
            "a d w s move 2 mm · z x scale · [ ] - = one axis · , . rotate · "
            "i back to the measurement · p save", "dim", wrap=True))
        right.addSpacing(10)

        right.addWidget(lbl("Alignments", "h2"))
        right.addWidget(lbl(
            "One placement is rarely enough: the dress lines up and the face "
            "is two millimetres out. Save each one and recall it with its "
            "key. These move the picture, not the model.", "dim", wrap=True))
        self.alist = QtWidgets.QListWidget()
        self.alist.setMaximumHeight(170)
        self.alist.itemActivated.connect(lambda it: self._recall_row(
            self.alist.row(it)))
        self.alist.currentRowChanged.connect(self._recall_row)
        right.addWidget(self.alist)
        arow = QtWidgets.QHBoxLayout()
        sa = QtWidgets.QPushButton("Save this one as…")
        sa.clicked.connect(self._save_alignment)
        da = QtWidgets.QPushButton("Delete")
        da.clicked.connect(self._delete_alignment)
        arow.addWidget(sa); arow.addWidget(da)
        right.addLayout(arow)

        right.addSpacing(10)
        self.diagram = CanvasDiagram()
        self.diagram.setFixedHeight(170)
        right.addWidget(self.diagram)
        right.addStretch(1)
        root.addLayout(right, 3)

    # -- binding -----------------------------------------------------------
    def set_canvas(self, c, camera=None, studio=None):
        self.canvas = c
        self.camera = camera or self.camera
        self.studio = studio or self.studio
        self.diagram.set_canvas(c)
        self.cam.attach(self.camera, c)
        self.items = align_mod.load(c)
        self._fill_alignments()
        self._load_refs(c.ref or c.template_file)
        self._refresh_place()

    # -- the reference set -------------------------------------------------
    def _load_refs(self, path):
        try:
            refs = [r for r in ap.list_reference_images(str(path))
                    if Path(r).exists()]
        except Exception:
            refs = []
        self.refs = refs
        self.reflist.blockSignals(True)
        self.reflist.clear()
        for r in refs:
            self.reflist.addItem(Path(r).name)
        self.reflist.blockSignals(False)
        if refs:
            self.reflist.setCurrentRow(0)

    def _pick_ref(self, i):
        if not (0 <= i < len(self.refs)):
            return
        img = cv2.imread(self.refs[i])
        if img is None:
            self.status.emit(f"could not read {self.refs[i]}")
            return
        self.ref_i = i
        self.cam.set_reference_image(img)
        self.status.emit(f"{Path(self.refs[i]).name}  "
                         f"[{i + 1}/{len(self.refs)}]")

    def step_ref(self, d):
        n = self.ref_i + d
        if 0 <= n < len(self.refs):
            self.reflist.setCurrentRow(n)

    def _open_file(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Reference", str(prof.home()),
            "images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if fn:
            self._remember(fn)

    def _open_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Reference folder", str(prof.home()))
        if d:
            self._remember(d)

    def _open_template(self):
        if self.canvas:
            self._remember(self.canvas.template_file)

    def _remember(self, path):
        try:
            rel = str(Path(path).resolve().relative_to(prof.home()))
        except ValueError:
            rel = str(path)
        self.canvas = self.canvas.replace(ref=rel)
        self.canvas.save()
        self._load_refs(rel)

    # -- alignments --------------------------------------------------------
    def _fill_alignments(self):
        self.alist.blockSignals(True)
        self.alist.clear()
        for i, a in enumerate(self.items):
            txt = f"F{i + 1}   {a.name}   —   {a.describe()}"
            if a.ref and self.refs and Path(a.ref).name != Path(
                    self.refs[self.ref_i]).name:
                txt += f"   (found on {Path(a.ref).name})"
            self.alist.addItem(txt)
        self.alist.blockSignals(False)

    def _save_alignment(self):
        if self.canvas is None:
            return
        cur = self.alist.currentRow()
        suggest = (self.items[cur].name if 0 <= cur < len(self.items)
                   else "")
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Save this alignment",
            "What part of the picture is this for?  (dress, face, the hand)",
            text=suggest)
        if not ok or not name.strip():
            return
        ref = self.refs[self.ref_i] if self.refs else ""
        self.items = align_mod.add(self.canvas, name.strip(),
                                   self.cam.adjust(), self.cam.viewport(), ref)
        self._fill_alignments()
        self.status.emit(f"alignment “{name.strip()}” saved")

    def _delete_alignment(self):
        i = self.alist.currentRow()
        if self.canvas is None or not (0 <= i < len(self.items)):
            return
        self.items = align_mod.remove(self.canvas, self.items[i].name)
        self._fill_alignments()

    def _recall_row(self, i):
        if not (0 <= i < len(self.items)):
            return
        a = self.items[i]
        self.cam.set_adjust(a.adjust)
        if a.view:
            self.cam.set_viewport(a.view)
        self.status.emit(f"“{a.name}” — {a.describe()}")
        self._refresh_place()

    def recall(self, n):
        """F<n>: the nth saved alignment, instantly."""
        if 0 <= n < len(self.items):
            self.alist.setCurrentRow(n)
            self._recall_row(n)
            return True
        return False

    # -- readout -----------------------------------------------------------
    def _refresh_place(self):
        if self.cam.view is None:
            self.place.setText("")
            return
        dx, dy, sx, sy, th = self.cam.adjust()
        z = self.cam.view.view["z"]
        bits = [f"moved {dx:+.1f}, {dy:+.1f} mm"]
        if abs(sx - 1) > 1e-6 or abs(sy - 1) > 1e-6:
            bits.append(f"scaled {sx:.3f} × {sy:.3f}")
        if th:
            bits.append(f"rotated {th:+.2f}°")
        if z > 1.001:
            bits.append(f"zoom {z:.1f}×")
        match = next((a.name for a in self.items
                      if a.same_as(self.cam.adjust())), None)
        self.place.setText("   ·   ".join(bits)
                           + (f"\n= “{match}”" if match else ""))
        if self._easel_on:
            self._push_easel()

    # -- the easel monitor -------------------------------------------------
    def _easel_toggled(self, on):
        if self.studio is None:
            return
        if on:
            if not self.studio.easel_claim(self):
                self.easel_b.setChecked(False)
                return
            self._easel_on = True
            self.cam.start()
            self._push_easel()
        else:
            self._easel_on = False
            self.studio.easel_release(self)

    def _push_easel(self):
        img = self.cam.composed()
        if img is not None and self.studio is not None:
            self.studio.easel_push(self, img)

    def toggle_easel(self):
        self.easel_b.setChecked(not self.easel_b.isChecked())

    def on_frame(self):
        if self._easel_on:
            self._push_easel()

    # -- keys --------------------------------------------------------------
    def handle_key(self, key, mods=0) -> bool:
        K = Qt.Key
        if K.Key_F1 <= key <= K.Key_F8:
            return self.recall(key - K.Key_F1)
        if key in (K.Key_Left, K.Key_Right):
            self.step_ref(1 if key == K.Key_Right else -1)
            return True
        if key == K.Key_E:
            self.toggle_easel()
            return True
        if key == K.Key_Space:
            self.cam.reset_view()
            return True
        if key == K.Key_P and not (int(mods) & SHIFT_MASK):
            self._save_placement()
            return True
        if key == K.Key_M:
            self.cam.mode.setCurrentIndex(
                (self.cam.mode.currentIndex() + 1) % self.cam.mode.count())
            return True
        if key == K.Key_R:
            self.cam.rect_b.setChecked(not self.cam.rect_b.isChecked())
            return True
        if key == K.Key_I and (int(mods) & SHIFT_MASK):
            self.cam.inv_b.setChecked(not self.cam.inv_b.isChecked())
            return True
        if key == K.Key_9:
            self.cam.alpha.setValue(max(0, self.cam.alpha.value() - 5))
            return True
        if key == K.Key_0:
            self.cam.alpha.setValue(min(100, self.cam.alpha.value() + 5))
            return True
        return self.cam.nudge(key, mods)

    def _save_placement(self):
        """`p` - the current placement, into the file the scripts read.

        Deliberately the same `overlay_adjust` file `fieldcalib.py overlay`
        loads, with the same five keys. Saved alignments live beside it and
        do not replace it: this is still "where the picture sits", and the
        shell scripts must keep seeing it."""
        if self.canvas is None:
            return
        dx, dy, sx, sy, th = self.cam.adjust()
        np.savez(str(self.canvas.path("overlay_adjust")),
                 dx=dx, dy=dy, sx=sx, sy=sy, theta=th,
                 alpha=self.cam.alpha.value() / 100.0)
        self.status.emit(f"placement saved to {self.canvas.overlay_adjust_file}"
                         f" — the file the shell scripts read")

    def stop(self):
        self.cam.stop()
        if self._easel_on:
            self.easel_b.setChecked(False)


# ==========================================================================
#  ROOM: PROJECT
# ==========================================================================
class WarmupThread(QThread):
    """The dense projector-pixel -> canvas-mm map. ~0.8 s, once per canvas.

    Off the GUI thread because 0.8 s on it is a visibly frozen application,
    and because the painter presses the key and expects light."""
    done = Signal()

    def __init__(self, pmap):
        super().__init__()
        self.pmap = pmap

    def run(self):
        try:
            self.pmap.world_map()
        except Exception:
            pass
        self.done.emit()


class PaintRoom(QtWidgets.QWidget):
    """Turn the projection on and go and paint.

    The control surface holds every number; the output surface holds none.
    Keys are the CLI's keys, unchanged, because they are muscle memory that
    already exists."""

    status = Signal(str)

    KEYS_HELP = [
        ("SPACE", "flash the projection for 2 s"),
        ("P", "projection on / off"),
        ("E", "the reference on the easel monitor"),
        ("K", "blackout (hold the canvas dark)"),
        ("R / G", "white rectangle / 50 mm grid — the physical checks"),
        ("← →", "previous / next reference"),
        ("I", "invert (white lines on black — far easier to trace by)"),
        ("9 / 0", "dimmer / brighter"),
        ("A D W S", "move the picture 2 mm"),
        ("Z / X", "scale   ·   [ ] - =  one axis   ·   , .  rotate"),
        ("U", "undo the nudge (back to the measurement)"),
        ("ENTER", "save the placement"),
        ("F", "stretch to canvas / keep aspect"),
        ("B", "outline the canvas edge"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = None
        self.pmap = None
        self.spec = None
        self.geom = None
        self.refs = []
        self.ref_i = 0
        self.img = None
        self.base_adj = list(pc.ZERO_ADJ)
        self.base_cor = np.zeros((4, 2))
        self.adj = list(pc.ZERO_ADJ)
        self.gain = 1.0
        self.invert = False
        self.outline = False
        self.blackout = False
        self.fit_mode = "stretch"
        self.mode = "image"              # image | rect | grid
        self.on = False
        self.out = OutputWindow("projection")
        self.out.keyPressed.connect(self._key_from_output)
        # The easel monitor is not a second projector, and it is not owned by
        # this room either: here it shows the reference, in the overlay room
        # it shows the live canvas with the reference on it. One window, one
        # owner at a time - see Studio.easel_claim.
        self.easel_on = False
        self.studio = None
        self.camera = None
        self._warm = None
        self._flash_timer = QtCore.QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._flash_off)
        self._flash_was = None

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(18)

        # ---- left: references -------------------------------------------
        left = QtWidgets.QVBoxLayout()
        left.addWidget(lbl("Reference", "h2"))
        self.reflist = QtWidgets.QListWidget()
        self.reflist.currentRowChanged.connect(self._pick_ref)
        left.addWidget(self.reflist, 1)
        brow = QtWidgets.QHBoxLayout()
        bf = QtWidgets.QPushButton("File…"); bf.clicked.connect(self._open_file)
        bd = QtWidgets.QPushButton("Folder…"); bd.clicked.connect(self._open_dir)
        bt = QtWidgets.QPushButton("Template"); bt.clicked.connect(self._open_template)
        brow.addWidget(bf); brow.addWidget(bd); brow.addWidget(bt)
        left.addLayout(brow)
        left.addSpacing(10)
        left.addWidget(lbl(
            "E puts the reference on the easel monitor. To put your canvas "
            "there with the reference laid onto it, use Overlay.", "dim",
            wrap=True))
        root.addLayout(left, 2)

        # ---- middle: the big switch and the preview ----------------------
        mid = QtWidgets.QVBoxLayout()
        self.title = lbl("", "h1")
        mid.addWidget(self.title)
        self.sub = lbl("", "dim", wrap=True)
        mid.addWidget(self.sub)
        mid.addSpacing(6)

        self.big = QtWidgets.QPushButton("Project  (P)")
        self.big.setObjectName("primary")
        self.big.setMinimumHeight(46)
        self.big.clicked.connect(self.toggle)
        mid.addWidget(self.big)

        self.warnbox = lbl("", "bad", wrap=True)
        mid.addWidget(self.warnbox)
        self.nudgebox = lbl("", "warn", wrap=True)
        mid.addWidget(self.nudgebox)

        self.preview = QtWidgets.QLabel()
        self.preview.setMinimumHeight(220)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet(
            f"background: #000; border: 1px solid {BG3}; border-radius: 8px;")
        mid.addWidget(self.preview, 1)
        mid.addWidget(lbl("what the projector is showing", "dim"))
        root.addLayout(mid, 4)

        # ---- right: keys and numbers -------------------------------------
        right = QtWidgets.QVBoxLayout()
        self.diagram = CanvasDiagram()
        self.diagram.setFixedHeight(210)
        right.addWidget(self.diagram)
        self.numbers = lbl("", "dim", wrap=True)
        right.addWidget(self.numbers)
        right.addSpacing(8)
        right.addWidget(lbl("Keys", "h2"))
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(3)
        for r, (k, t) in enumerate(self.KEYS_HELP):
            a = lbl(k)
            a.setStyleSheet(f"color:{FG}; font-weight:600;")
            grid.addWidget(a, r, 0, Qt.AlignRight)
            grid.addWidget(lbl(t, "dim"), r, 1)
        right.addLayout(grid)
        right.addStretch(1)
        root.addLayout(right, 3)

    # -- binding -----------------------------------------------------------
    def set_canvas(self, c, camera=None, studio=None):
        self.stop_all()
        self.canvas = c
        self.camera = camera or self.camera
        self.studio = studio or self.studio
        self.diagram.set_canvas(c)
        self.title.setText(c.title or c.name)
        self.pmap = self.spec = self.geom = None
        self.warnbox.setText("")
        try:
            prof.activate(c)
        except ValueError as e:
            self.sub.setText(str(e))
            self.big.setEnabled(False)
            return
        try:
            self.pmap, self.geom, self.spec = fieldio.load_projector_field(
                c.projfield_path)
        except fieldio.WrongFieldKind as e:
            self.warnbox.setText(str(e))
        if self.pmap is None:
            self.sub.setText(
                "The projector has never been measured for this canvas "
                "(Set up → “Measure the projector”). The easel monitor "
                "needs no measurement and works now — press E.")
            self.big.setEnabled(False)
        else:
            con = fieldio.conflicts(c, self.geom)
            self.warnbox.setText("\n".join(con))
            self.big.setEnabled(True)
            self.base_adj = list(self.pmap.adj)
            self.base_cor = self.pmap.corners.copy()
            self.adj = list(pj.load_adjust(str(c.path("proj_adjust"))))
            self.sub.setText(self._subtitle())
            self._stop_warm()
            self._warm = WarmupThread(self.pmap)
            self._warm.done.connect(self._render)
            self._warm.start()
        self._load_refs(c.ref or c.template_file)
        self._update_numbers()

    def _stop_warm(self):
        if self._warm is not None:
            self._warm.wait(5000)
            self._warm = None

    def _subtitle(self):
        g = self.geom or {}
        when = str(g.get("when", "")) or "unknown date"
        ho = g.get("holdout_mm")
        q = (f"{ho:.2f} mm between the markers"
             if ho is not None and np.isfinite(ho) else "no holdout check")
        return (f"Projection measured {when} · {q} · frame "
                f"{self.spec['proj_w']}×{self.spec['proj_h']}")

    def _update_numbers(self):
        if self.pmap is None or self.canvas is None:
            self.numbers.setText("")
            return
        c = self.canvas
        try:
            ppm = pc.local_scale(self.pmap, -c.canvas_w_mm / 2, -c.canvas_h_mm / 2)
        except Exception:
            ppm = float("nan")
        cov = fieldio.coverage(c, c.projfield_path)
        rea = fieldio.reach(c, self.pmap, self.spec)
        lines = [
            f"Projector detail: the finest line it can draw cleanly is "
            f"{2.0 / ppm if ppm else float('nan'):.1f} mm "
            f"({ppm:.2f} px/mm, {ppm * 25.4:.0f} dpi on the canvas)",
            f"Measured over {cov * 100:.0f}% of the canvas"
            if cov is not None else "",
        ]
        # Reach is not coverage. Coverage is how much was measured; reach is
        # how much can be lit at all. A projector aimed short leaves a strip
        # of canvas that never receives light, and the fit cannot notice -
        # it is perfectly correct about pixels that are off the frame.
        if rea is not None and rea < 0.995:
            lines.append(f"The projector reaches only {rea * 100:.0f}% of "
                         f"the canvas — the rest gets no light at all")
        sc = display.find(c.output_screen("projector"))
        lines.append(f"Output: {sc.label()}" if sc else
                     "Output: the assigned screen is not connected")
        self.numbers.setText("\n".join(x for x in lines if x))
        self.nudgebox.setText(
            "" if fieldio.adjust_is_zero(self.adj) else
            f"This picture is nudged by hand: "
            f"{fieldio.describe_adjust(self.adj)}.   U resets it.")

    # -- references --------------------------------------------------------
    def _load_refs(self, path):
        try:
            refs = ap.list_reference_images(str(path))
        except Exception:
            refs = []
        refs = [r for r in refs if Path(r).exists()]
        self.refs = refs
        self.reflist.blockSignals(True)
        self.reflist.clear()
        for r in refs:
            self.reflist.addItem(Path(r).name)
        self.reflist.blockSignals(False)
        if refs:
            self.reflist.setCurrentRow(0)
        else:
            self.img = None

    def _pick_ref(self, i):
        if not (0 <= i < len(self.refs)):
            return
        img = cv2.imread(self.refs[i])
        if img is None:
            self.status.emit(f"could not read {self.refs[i]}")
            return
        self.img, self.ref_i = img, i
        self.mode = "image"
        if self.pmap is None:
            self._render_easel()
        else:
            self._render()

    def _open_file(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Reference", str(prof.home()),
            "images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if fn:
            self._remember(fn)

    def _open_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Reference folder", str(prof.home()))
        if d:
            self._remember(d)

    def _open_template(self):
        if self.canvas:
            self._remember(self.canvas.template_file)

    def _remember(self, path):
        try:
            rel = str(Path(path).resolve().relative_to(prof.home()))
        except ValueError:
            rel = str(path)
        self.canvas = self.canvas.replace(ref=rel)
        self.canvas.save()
        self._load_refs(rel)

    # -- rendering ---------------------------------------------------------
    def _compose(self):
        a = [self.base_adj[0] + self.adj[0], self.base_adj[1] + self.adj[1],
             self.base_adj[2] * self.adj[2], self.base_adj[3] * self.adj[3],
             self.base_adj[4] + self.adj[4]]
        self.pmap.set_adjust(a, self.base_cor)

    def _frame(self, live=True):
        """The BGR frame to hand the projector, in projector pixels.

        `live=False` is the control-screen preview, which shows what *would*
        be projected. Blackout still shows as black there, because blackout
        is a state of the picture; "not projecting" is not, and a black
        preview would make it impossible to place a reference before turning
        the light on."""
        if self.pmap is None or self.spec is None:
            return None
        prof.assert_active(self.canvas)
        pw, ph = self.spec["proj_w"], self.spec["proj_h"]
        if self.blackout or (live and not self.on):
            return np.zeros((ph, pw, 3), np.uint8)
        self._compose()
        if self.mode == "rect":
            return fp.canvas_rect_image(self.pmap, self.spec)
        if self.mode == "grid":
            return fp.canvas_test_image(self.pmap, self.spec)
        if self.img is None:
            return np.zeros((ph, pw, 3), np.uint8)
        return fp.image_projection(self.pmap, self.spec, self.img,
                                   self.fit_mode, self.gain, self.invert,
                                   self.outline)

    def _easel_frame(self, w, h):
        """The reference, letterboxed onto the easel monitor.

        Deliberately NOT warped: this screen is not pretending to be the
        canvas, it is a picture to look at while you draw by eye. Invert and
        brightness still apply, because a dim studio and a bright screen is
        the same problem here as it is on the canvas."""
        if self.img is None or self.blackout:
            return np.zeros((max(1, h), max(1, w), 3), np.uint8)
        src = cv2.bitwise_not(self.img) if self.invert else self.img
        if self.gain != 1.0:
            src = cv2.convertScaleAbs(src, alpha=float(self.gain), beta=0)
        return letterbox(src, w, h)

    def _render_easel(self):
        if not self.easel_on or self.studio is None:
            return
        w, h = self.studio.easel_size()
        self.studio.easel_push(self, self._easel_frame(w, h))

    def toggle_easel(self):
        if self.studio is None:
            return
        if self.easel_on:
            self.easel_on = False
            self.studio.easel_release(self)
            return
        if not self.studio.easel_claim(self):
            return
        self.easel_on = True
        self._render_easel()
        self.setFocus()

    def _render(self):
        self._render_easel()
        if self.on:
            live = self._frame(live=True)
            if live is not None:
                self.out.show_bgr(live)
        f = self._frame(live=False)
        if f is None:
            return
        small = cv2.resize(f, (0, 0), fx=0.25, fy=0.25,
                           interpolation=cv2.INTER_AREA)
        qi = bgr_to_qimage(small)
        self._pv = small
        self.preview.setPixmap(QtGui.QPixmap.fromImage(qi).scaled(
            self.preview.width(), self.preview.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._update_numbers()

    # -- on / off ----------------------------------------------------------
    def toggle(self):
        self.stop() if self.on else self.start()

    def start(self):
        if self.pmap is None or self.canvas is None:
            return
        sc = display.find(self.canvas.output_screen("projector"))
        if sc is None:
            scr = display.screens()
            if len(scr) <= 1:
                self.warnbox.setText(
                    "No screen is assigned as the projector, and there is "
                    "only one screen. Set up → Projector screen.")
                return
            sc = scr[-1]
        self.on = True
        self.out.place(sc)
        msgs = self.out.verify(sc, self.spec)
        self.warnbox.setText("\n".join(msgs))
        self.big.setText("Stop projecting  (P)")
        self._render()
        self.setFocus()

    def stop(self):
        self.on = False
        self.out.blank()
        self.out.hide()
        self.big.setText("Project  (P)")

    def stop_all(self):
        self.stop()
        if self.easel_on:
            self.easel_on = False
            if self.studio is not None:
                self.studio.easel_release(self)

    def flash(self, ms=2000):
        """Show the projection for two seconds, then put it back as it was.

        The most-used control in the room, and the reason it exists: twice an
        hour you want to know whether your shoulder has drifted, without
        turning the projection on, finding the mouse, or breaking the state
        you are in. One key, two seconds, gone."""
        if self._flash_was is None:
            self._flash_was = (self.on, self.blackout)
        self.blackout = False
        if not self.on:
            self.start()
        else:
            self._render()
        self._flash_timer.start(ms)

    def _flash_off(self):
        was = self._flash_was
        self._flash_was = None
        if was is None:
            return
        on, blackout = was
        self.blackout = blackout
        if not on:
            self.stop()
        else:
            self._render()

    # -- keys --------------------------------------------------------------
    def _picture_key(self, key) -> bool:
        K = Qt.Key
        if key in (K.Key_Left, K.Key_Right):
            n = self.ref_i + (1 if key == K.Key_Right else -1)
            if 0 <= n < len(self.refs):
                self.reflist.setCurrentRow(n)
        elif key == K.Key_I:
            self.invert = not self.invert
        elif key == K.Key_9:
            self.gain = max(0.05, self.gain - 0.05)
        elif key == K.Key_0:
            self.gain = min(4.0, self.gain + 0.05)
        elif key == K.Key_K:
            self.blackout = not self.blackout
        else:
            return False
        self._render_easel()
        return True

    def _key_from_output(self, key, mods):
        self.handle_key(key, mods)

    def handle_key(self, key, mods=0) -> bool:
        """Every control in this room. Returns True if the key was ours."""
        if key == Qt.Key_E:
            self.toggle_easel()
            return True
        if self.pmap is None:
            # No projector measurement - but the easel monitor and the
            # reference stack do not need one, so the picture keys still work.
            if key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_I, Qt.Key_9,
                       Qt.Key_0, Qt.Key_K):
                return self._picture_key(key)
            return False
        K = Qt.Key
        step = pc.MOVE_MM
        before = (list(self.adj), self.gain, self.invert, self.outline,
                  self.blackout, self.fit_mode, self.mode, self.on)

        if key == K.Key_Space:
            self.flash()
            return True
        elif key == K.Key_P:
            self.toggle(); return True
        elif key == K.Key_E:
            self.toggle_easel(); return True
        elif key == K.Key_K:
            self.blackout = not self.blackout
        elif key == K.Key_R:
            self.mode = "image" if self.mode == "rect" else "rect"
            self.blackout = False
        elif key == K.Key_G:
            self.mode = "image" if self.mode == "grid" else "grid"
            self.blackout = False
        elif key == K.Key_I:
            self.invert = not self.invert
        elif key == K.Key_B:
            self.outline = not self.outline
        elif key == K.Key_F:
            self.fit_mode = "contain" if self.fit_mode == "stretch" else "stretch"
        elif key == K.Key_9:
            self.gain = max(0.05, self.gain - 0.05)
        elif key == K.Key_0:
            self.gain = min(4.0, self.gain + 0.05)
        elif key in (K.Key_Left, K.Key_Right):
            n = self.ref_i + (1 if key == K.Key_Right else -1)
            if 0 <= n < len(self.refs):
                self.reflist.setCurrentRow(n)
            return True
        elif key == K.Key_A:
            self.adj[0] -= step
        elif key == K.Key_D:
            self.adj[0] += step
        elif key == K.Key_W:
            self.adj[1] -= step
        elif key == K.Key_S:
            self.adj[1] += step
        elif key == K.Key_Z:
            self.adj[2] /= pc.SCALE_STEP; self.adj[3] /= pc.SCALE_STEP
        elif key == K.Key_X:
            self.adj[2] *= pc.SCALE_STEP; self.adj[3] *= pc.SCALE_STEP
        elif key == K.Key_BracketLeft:
            self.adj[2] /= pc.SCALE_STEP
        elif key == K.Key_BracketRight:
            self.adj[2] *= pc.SCALE_STEP
        elif key == K.Key_Minus:
            self.adj[3] /= pc.SCALE_STEP
        elif key == K.Key_Equal:
            self.adj[3] *= pc.SCALE_STEP
        elif key == K.Key_Comma:
            self.adj[4] -= pc.ROT_DEG
        elif key == K.Key_Period:
            self.adj[4] += pc.ROT_DEG
        elif key == K.Key_U:
            self.adj = list(pc.ZERO_ADJ)
        elif key in (K.Key_Return, K.Key_Enter):
            pj.save_adjust(str(self.canvas.path("proj_adjust")), self.adj,
                           self.gain)
            self.status.emit(
                f"placement saved to {self.canvas.proj_adjust_file}")
            return True
        else:
            return False

        after = (list(self.adj), self.gain, self.invert, self.outline,
                 self.blackout, self.fit_mode, self.mode, self.on)
        if after != before:
            self._render()
        return True


# ==========================================================================
#  ROOM: CHECK
# ==========================================================================
class CheckRoom(QtWidgets.QWidget):
    """The honesty room.

    "Checked" is an event with a date, never a quality a computation awards
    itself. Four physical acts, each logged. The camera check runs with every
    nudge forced to zero and says so in its own chrome, because a saved nudge
    hides exactly the error a check is looking for."""

    def __init__(self, paint: PaintRoom, parent=None):
        super().__init__(parent)
        self.canvas = None
        self.paint = paint
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(18)

        left = QtWidgets.QVBoxLayout()
        left.addWidget(lbl("Check", "h1"))
        left.addWidget(lbl(
            "Nothing here is a verdict the software awards itself. Every "
            "residual in this program stays beautiful while the millimetres "
            "go wrong — that is what the whole tool is about. These four are "
            "comparisons against a physical object, and they are the only "
            "things allowed to be called checked.", "dim", wrap=True))
        left.addSpacing(10)
        self.rows = QtWidgets.QVBoxLayout()
        self.rows.setSpacing(8)
        left.addLayout(self.rows)
        left.addStretch(1)
        root.addLayout(left, 4)

        self.diagram = CanvasDiagram()
        self.diagram.setFixedHeight(190)
        left.addWidget(self.diagram)
        left.addStretch(1)

        right = QtWidgets.QVBoxLayout()
        self.cam = CameraPanel(check_mode=True)
        right.addWidget(self.cam, 1)
        # Rule 7, in one line rather than a log pane: the same check, as a
        # command, so it can be reproduced in a terminal in ten seconds.
        crow = QtWidgets.QHBoxLayout()
        crow.addWidget(lbl("same check from a terminal:", "dim"))
        self.cmdline = QtWidgets.QLineEdit()
        self.cmdline.setReadOnly(True)
        crow.addWidget(self.cmdline, 1)
        cb = QtWidgets.QPushButton("Copy")
        cb.clicked.connect(lambda: QtWidgets.QApplication.clipboard()
                           .setText(self.cmdline.text()))
        crow.addWidget(cb)
        right.addLayout(crow)
        root.addLayout(right, 5)

    def set_canvas(self, c, camera=None):
        self.canvas = c
        self.diagram.set_canvas(c)
        if camera is not None:
            self.cam.attach(camera, c)
        self.cmdline.setText(commands.display_line(commands.check_camera(c)))
        self._rebuild()

    def _rebuild(self):
        while self.rows.count():
            it = self.rows.takeAt(0)
            if it.widget():
                wgt = it.widget()
                wgt.setParent(None)
                wgt.deleteLater()
        c = self.canvas
        if c is None:
            return
        actions = {
            "ruler": ("Show the 50 mm grid", lambda: self._project("grid"),
                      "Put a ruler on it. Is a square 50 mm? If not, the "
                      "millimetre itself is wrong and the fix is at the "
                      "printer, not here."),
            "rect": ("Light the canvas", lambda: self._project("rect"),
                     "A white rectangle exactly the size of the canvas. It "
                     "either sits on the edge or it does not, and a "
                     "centimetre is obvious across the room."),
            "template": ("Template over the camera", self._run_template,
                         "The drawn model over the live frame, every nudge "
                         "forced to zero. The drawn markers must sit on the "
                         "printed ones."),
            "strip": ("Measure the bare strip", None,
                      self._strip_text(c)),
        }
        for key, label in staleness.CHECKS.items():
            title, fn, why = actions[key]
            f = QtWidgets.QFrame(); f.setObjectName("panel")
            h = QtWidgets.QHBoxLayout(f)
            h.setContentsMargins(12, 10, 12, 10)
            last = staleness.checks_last(c, key)
            dot = QtWidgets.QLabel("●")
            dot.setStyleSheet(f"color: {OK_C if last else DIM};")
            h.addWidget(dot)
            col = QtWidgets.QVBoxLayout(); col.setSpacing(1)
            col.addWidget(lbl(label, "h2"))
            col.addWidget(lbl(why, "dim", wrap=True))
            when = (staleness._ago(last["when"]) if last else "never checked")
            col.addWidget(lbl(when, "dim"))
            h.addLayout(col, 1)
            if fn is not None:
                b = QtWidgets.QPushButton(title)
                b.clicked.connect(lambda _=False, f_=fn: f_())
                h.addWidget(b)
            y = QtWidgets.QPushButton("It is right")
            y.clicked.connect(lambda _=False, k=key: self._pass(k))
            h.addWidget(y)
            self.rows.addWidget(f)

    @staticmethod
    def _strip_text(c):
        sh = c.sheet_mm
        if not sh:
            return "Measure the sheet first."
        left = c.canvas_w_mm - sh[0] + c.anchor_x_mm
        top = c.canvas_h_mm - sh[1] + c.anchor_y_mm
        if left < 1 and top < 1:
            return ("The sheet covers the canvas, so there is no bare strip "
                    "to measure. Use the other three.")
        return (f"There should be {left:.0f} mm of bare canvas down the left "
                f"and {top:.0f} mm along the top. Measure it on the wall "
                f"before believing anything else.")

    def _project(self, mode):
        self.paint.mode = mode
        self.paint.blackout = False
        if not self.paint.on:
            self.paint.start()
        else:
            self.paint._render()

    def _run_template(self):
        """Start the live check here, in the app, rather than in a terminal.

        The command line that does the same thing is on screen beside it and
        stays the ground truth - but a check you have to leave the
        application for is a check that gets skipped."""
        if self.canvas:
            self.cam.start()

    def _pass(self, key):
        if self.canvas:
            staleness.record_check(self.canvas, key, True)
            self._rebuild()


# ==========================================================================
#  THE WINDOW
# ==========================================================================
class Studio(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP)
        self.resize(1480, 920)
        self.canvas = None
        self.awake = None
        self._closing = False
        # One camera for the whole application, opened once and kept. This is
        # the single biggest thing a GUI buys here: the README has to warn
        # that the camera must not move between `calibrate` and `overlay`
        # because those are two processes and the second one reopens the
        # device. One process, one handle, and the warning is about the
        # tripod again instead of about the software.
        self.camera = None

        self.paint = PaintRoom()
        self.setup = SetupRoom()
        self.check = CheckRoom(self.paint)
        self.overlay = OverlayRoom()
        self.canvases = CanvasesRoom()

        # One easel monitor, whichever room is driving it. Two rooms want it
        # for different content - the reference, or the live canvas with the
        # reference on it - and both must not have it at once.
        self.easel_out = OutputWindow("easel")
        self.easel_owner = None

        self.stack = QtWidgets.QStackedWidget()
        self.rooms = [("Canvases", self.canvases), ("Set up", self.setup),
                      ("Check", self.check), ("Overlay", self.overlay),
                      ("Project", self.paint)]
        for _n, w in self.rooms:
            self.stack.addWidget(w)

        bar = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(14, 0, 14, 0)
        bl.setSpacing(0)
        self.tabs = []
        grp = QtWidgets.QButtonGroup(self)
        grp.setExclusive(True)
        for i, (n, _w) in enumerate(self.rooms):
            b = QtWidgets.QPushButton(n)
            b.setObjectName("tab")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, j=i: self.go(j))
            grp.addButton(b)
            bl.addWidget(b)
            self.tabs.append(b)
        bl.addStretch(1)
        self.where = lbl("", "dim")
        bl.addWidget(self.where)

        central = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(central)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(bar)
        sep = QtWidgets.QFrame(); sep.setFrameShape(QtWidgets.QFrame.HLine)
        sep.setStyleSheet(f"color: {BG3};")
        v.addWidget(sep)
        v.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.status = self.statusBar()
        self.status.setStyleSheet(f"color: {DIM};")
        self.paint.status.connect(lambda s: self.status.showMessage(s, 6000))
        self.overlay.status.connect(lambda s: self.status.showMessage(s, 6000))
        self.overlay.cam.framed.connect(self.overlay.on_frame)

        self.canvases.opened.connect(self.open_canvas)
        self.canvases.changed.connect(self._refresh_status)
        self.setup.changed.connect(self._on_profile_changed)

        # A second keyboard lying on the taboret must work whatever happens
        # to have focus. Without this, clicking the reference list once makes
        # `a d w s` type-ahead search instead of moving the picture, and the
        # keyboard appears to die for no visible reason.
        QtWidgets.QApplication.instance().installEventFilter(self)

        self.go(0)
        self._autoload()
        self._refresh_status()

        # A painting session is hours of not touching the keyboard, which is
        # what every idle timer exists to punish - and a suspend re-enumerates
        # the USB camera, which must not happen between calibrate and overlay.
        try:
            self.awake = ap.KeepAwake("studio").start()
        except Exception:
            self.awake = None

    # -- navigation --------------------------------------------------------
    def go(self, i):
        self.stack.setCurrentIndex(i)
        for j, b in enumerate(self.tabs):
            b.setChecked(j == i)

    def open_canvas(self, c):
        self.canvas = c
        if self.camera is not None and self.camera.index != c.cam:
            self.camera.stop()
            self.camera = None
        if self.camera is None:
            self.camera = cam_mod.Camera(c.cam)
        self.setup.set_canvas(c)
        self.check.set_canvas(c, self.camera)
        self.overlay.set_canvas(c, self.camera, self)
        self.paint.set_canvas(c, self.camera, self)
        self.setWindowTitle(f"{APP} — {c.title or c.name}")
        prof.set_last_opened(c.name)
        self._refresh_status()
        # Straight to where the work happens: the projector if it has been
        # measured, otherwise the overlay, which needs only the camera.
        if c.projfield_path.exists():
            self.go(4)
        elif c.field_path.exists():
            self.go(3)
        else:
            self.go(1)

    def _on_profile_changed(self):
        if self.setup.canvas is not None:
            self.canvas = self.setup.canvas
            self.check.set_canvas(self.canvas, self.camera)
            self.canvases.refresh()
            self._refresh_status()

    def _autoload(self):
        cs = prof.all_canvases()
        if not cs:
            for p in prof.discover_confs():
                try:
                    prof.import_conf(p).save()
                except Exception as e:
                    print(f"[studio] {p.name}: {e}")
            cs = prof.all_canvases()
            self.canvases.refresh()
        # Open the app, press one key, go and paint: whatever was open last
        # is open again, so a session starts where the previous one stopped.
        want = prof.last_opened()
        pick = next((c for c in cs if c.name == want), None)
        if pick is None and len(cs) == 1:
            pick = cs[0]
        if pick is not None:
            self.open_canvas(pick)

    def _refresh_status(self):
        scr = display.screens()
        bits = [f"{len(scr)} screen" + ("s" if len(scr) != 1 else "")]
        if self.canvas:
            s = display.find(self.canvas.output_screen("projector"), scr)
            bits.append(f"projector: {s.name}" if s else "projector: unassigned")
            bits.append(f"camera {self.canvas.cam}")
        mir = display.mirrored(scr)
        if mir:
            bits.append(f"!! {mir[0][0].name} and {mir[0][1].name} are mirrored")
        self.where.setText("   ·   ".join(bits))

    def reload_views(self):
        """Re-read the measurements after something rewrote them."""
        if self.canvas is None:
            return
        c = prof.load(self.canvas.toml_path) if self.canvas.toml_path.exists() \
            else self.canvas
        self.canvas = c
        self.check.set_canvas(c, self.camera)
        self.overlay.set_canvas(c, self.camera, self)
        self.paint.set_canvas(c, self.camera, self)
        self.canvases.refresh()
        self._refresh_status()

    # -- handing the camera to another process -----------------------------
    def release_camera(self, why="") -> bool:
        """Close the camera so a subprocess can open it.

        A USB camera belongs to one process at a time. Every calibration step
        is another process opening `--cam 0`, and if this one is still
        holding it the child fails with a message that blames the index and
        the resolution - which is a long way from "the preview is running".
        So the handover is explicit, and it is announced.
        """
        had = []
        for panel in (self.check.cam, self.overlay.cam):
            if panel.live:
                had.append(panel)
                panel.stop()
        if self.camera is not None:
            self.camera.stop()
        if had:
            self.status.showMessage(
                f"camera released{' for ' + why if why else ''} — the preview "
                f"stopped so the command can open it", 8000)
        return bool(had)

    # -- the easel monitor, shared ----------------------------------------
    def easel_screen(self):
        """Which screen is the easel monitor, if any.

        Never the one this window is on: a fullscreen picture over the
        controls is not an easel monitor, it is a lost application."""
        if self.canvas is None:
            return None
        named = display.find(self.canvas.output_screen("easel"))
        if named is not None:
            return named
        here = self.windowHandle()
        mine = here.screen().name() if here and here.screen() else ""
        proj = self.canvas.output_screen("projector") or ""
        pscreen = display.find(proj)
        proj_name = pscreen.name if pscreen else proj
        cands = [s for s in display.screens()
                 if s.name not in (mine, proj_name)]
        return cands[-1] if cands else None

    def easel_claim(self, owner) -> bool:
        sc = self.easel_screen()
        if sc is None:
            self.status.showMessage(
                "There is no second screen to use as an easel monitor. Plug "
                "one in, or assign it in Set up → Easel monitor.", 8000)
            return False
        if self.easel_owner is not None and self.easel_owner is not owner:
            prev = self.easel_owner
            self.easel_owner = None
            for r in (self.paint, self.overlay):
                if r is prev and hasattr(r, "stop"):
                    pass
            if prev is self.paint:
                self.paint.easel_on = False
            elif prev is self.overlay:
                self.overlay.easel_b.setChecked(False)
        self.easel_owner = owner
        self.easel_out.place(sc)
        return True

    def easel_release(self, owner):
        if self.easel_owner is owner:
            self.easel_owner = None
            self.easel_out.blank()
            self.easel_out.hide()

    def easel_size(self):
        return (max(1, self.easel_out.width()), max(1, self.easel_out.height()))

    def easel_push(self, owner, bgr):
        if self.easel_owner is owner and bgr is not None:
            w, h = self.easel_size()
            self.easel_out.show_bgr(letterbox(bgr, w, h))

    # -- keys reach the working rooms from anywhere ------------------------
    # Widgets that are for typing into. Their keys are theirs; everything
    # else belongs to the room.
    TYPING = (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox,
              QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit)

    def _typing(self) -> bool:
        f = QtWidgets.QApplication.focusWidget()
        if isinstance(f, self.TYPING):
            return not getattr(f, "isReadOnly", lambda: False)()
        if isinstance(f, QtWidgets.QComboBox) and f.isEditable():
            return True
        return False

    def _ours(self) -> bool:
        """Is one of our windows the one being typed at?

        Defensive about deleted C++ objects: the filter lives on the
        application, so it outlives any window it asks about unless it is
        removed first - and a RuntimeError raised inside an event filter
        takes the process down."""
        try:
            if self.isActiveWindow():
                return True
            for wnd in (self.easel_out, self.paint.out):
                if wnd is not None and wnd.isActiveWindow():
                    return True
        except RuntimeError:
            return False
        return False

    def eventFilter(self, obj, ev):
        if self._closing:
            return False
        if (ev.type() == QtCore.QEvent.KeyPress
                and QtWidgets.QApplication.activeModalWidget() is None
                and self._ours() and not self._typing()):
            room = self.stack.currentWidget()
            if hasattr(room, "handle_key"):
                try:
                    if room.handle_key(int(ev.key()),
                                       mods_int(ev.modifiers())):
                        return True
                except Exception as e:
                    # A key handler that raises looks exactly like a key that
                    # does nothing, because Qt swallows the traceback. Say so.
                    self.status.showMessage(
                        f"key error: {type(e).__name__}: {e}", 10000)
                    import traceback
                    traceback.print_exc()
                    return True
        return super().eventFilter(obj, ev)


    def keyPressEvent(self, ev):
        room = self.stack.currentWidget()
        if hasattr(room, "handle_key"):
            try:
                handled = room.handle_key(int(ev.key()),
                                          mods_int(ev.modifiers()))
            except Exception as e:
                # A key handler that raises is indistinguishable from a key
                # that does nothing, because Qt swallows the traceback. Say
                # so instead of letting the keyboard quietly go dead.
                self.status.showMessage(f"key error: {type(e).__name__}: {e}",
                                        10000)
                import traceback
                traceback.print_exc()
                handled = True
            if handled:
                ev.accept()
                return
        if ev.key() == Qt.Key_Escape and self.paint.on:
            self.paint.stop()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def closeEvent(self, ev):
        # First, before anything is deleted: the filter lives on the
        # application object and would otherwise keep being called with
        # windows that no longer exist.
        self._closing = True
        try:
            QtWidgets.QApplication.instance().removeEventFilter(self)
        except Exception:
            pass
        self.check.cam.stop()
        self.overlay.stop()
        self.paint.stop_all()
        self.paint._stop_warm()
        if self.camera is not None:
            self.camera.stop()
        self.paint.out.deleteLater()
        self.easel_out.deleteLater()
        if self.awake is not None:
            try:
                self.awake.stop()
            except Exception:
                pass
        super().closeEvent(ev)


def main():
    QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP)
    app.setStyleSheet(STYLE)
    w = Studio()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
