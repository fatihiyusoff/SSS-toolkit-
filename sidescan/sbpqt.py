"""The sub-bottom window: a section picture with the seabed pick on it that can be edited by hand (PySide6 / Qt).

Start it with ``python -m sidescan sbpgui [file.jsf|file.sgy]``. Everything that is not drawing lives in
:mod:`sidescan.sbpsession` and :mod:`sidescan.sbpedit` (tested without a screen); this file only shows it and passes the mouse on.

Mouse (the tool is chosen in the toolbar):
  Draw       press and drag along the seabed; on release the pick follows the line you drew (undo with Ctrl+Z)
  Polyline   click points, finish with a double click or Enter, cancel with Esc
  Restore    drag a range of traces: the automatic pick comes back there
  right or middle button drag = move the picture; wheel = zoom (Shift: time only, Ctrl: traces only)
"Snap" pulls what you draw onto the strongest reflector within the chosen window (in ms) around your line.
"""
from __future__ import annotations

import os
import sys
import tempfile
from typing import Callable, List, Optional, Tuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import sbpedit
from .sbpedit import Viewport, nice_ticks
from .sbpsession import PALETTES, SbpSession, SectionImage, palette_lut

Qt = QtCore.Qt
LEFT, RIGHT, TOP, BOTTOM = 66, 62, 8, 46
BACKGROUND = QtGui.QColor(28, 28, 30)
PICK_COLOR = QtGui.QColor(255, 210, 0)
EDITED_COLOR = QtGui.QColor(0, 220, 255)
AUTO_COLOR = QtGui.QColor(255, 80, 220)
STROKE_COLOR = QtGui.QColor(60, 255, 90)
TEXT_COLOR = QtGui.QColor(220, 220, 220)


def _al(flags) -> int:
    """Alignment flags as the int that ``QPainter.drawText`` takes (PySide6 versions differ in what ``int()`` accepts)."""
    try:
        return int(flags)
    except TypeError:
        return int(flags.value)


def _rgb_table(name: str) -> List[int]:
    lut = palette_lut(name)
    return [0xFF000000 | (int(r) << 16) | (int(g) << 8) | int(b) for r, g, b in lut]


class _Worker(QtCore.QThread):
    """Runs ``fn()`` off the window's thread; ``done(result)`` or ``failed(message)`` arrive back in the window's thread."""

    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn: Callable[[], object], parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):  # noqa: D401 - Qt API
        try:
            self.done.emit(self._fn())
        except Exception as e:  # shown to the user, not swallowed
            self.failed.emit(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------------------------------------------------
class SectionView(QtWidgets.QWidget):
    """The picture, the pick on it, the axes, and the mouse."""

    cursorText = QtCore.Signal(str)
    pickChanged = QtCore.Signal()
    viewChanged = QtCore.Signal()

    TOOLS = ("draw", "polyline", "restore")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session: Optional[SbpSession] = None
        self.image: Optional[SectionImage] = None
        self._qimage: Optional[QtGui.QImage] = None
        self.vp = Viewport((0, 1, 0, 1), 400, 300)
        self.tool = "draw"
        self.snap = False
        self.snap_window_ms = 2.0
        self.show_auto = False
        self._stroke: Optional[List[Tuple[float, float]]] = None
        self._poly: List[Tuple[float, float]] = []
        self._range: Optional[List[float]] = None
        self._pan_last: Optional[QtCore.QPointF] = None
        self._hover: Optional[QtCore.QPointF] = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMinimumSize(420, 260)

    # -- what is shown ---------------------------------------------------------------------------------------------------
    def set_session(self, session: SbpSession, image: SectionImage, palette: str = "gray_r") -> None:
        self.session = session
        self._stroke, self._poly, self._range = None, [], None
        self.set_image(image, palette, keep_view=False)

    def set_image(self, image: SectionImage, palette: str = "gray_r", keep_view: bool = True) -> None:
        self.image = image
        self._qimage = QtGui.QImage(image.pixels.data, image.pixels.shape[1], image.height, image.pixels.shape[1], QtGui.QImage.Format.Format_Indexed8)
        self._qimage.setColorTable(_rgb_table(palette))
        old = (self.vp.x0, self.vp.x1, self.vp.y0, self.vp.y1)
        self.vp.bounds = image.bounds
        self._fit_size()
        if keep_view:
            self.vp.x0, self.vp.x1, self.vp.y0, self.vp.y1 = old
            self.vp.clamp()
        else:
            self.vp.fit()
        self.update()
        self.viewChanged.emit()

    def set_palette(self, palette: str) -> None:
        if self._qimage is not None:
            self._qimage.setColorTable(_rgb_table(palette))
            self.update()

    def fit(self) -> None:
        self.vp.fit()
        self.update()
        self.viewChanged.emit()

    def visible_traces(self) -> Tuple[int, int]:
        """The traces ``(first, last + 1)`` that are in the window now."""
        n = self.session.traces.n_traces if self.session else 0
        return max(0, int(np.ceil(self.vp.x0 - 0.5))), min(n, int(np.floor(self.vp.x1 + 0.5)) + 1)

    # -- geometry --------------------------------------------------------------------------------------------------------------
    def plot_rect(self) -> QtCore.QRect:
        return QtCore.QRect(LEFT, TOP, max(10, self.width() - LEFT - RIGHT), max(10, self.height() - TOP - BOTTOM))

    def _fit_size(self) -> None:
        r = self.plot_rect()
        self.vp.resize(r.width(), r.height())

    def resizeEvent(self, ev):  # noqa: N802
        self._fit_size()
        super().resizeEvent(ev)

    def _to_data(self, pos: QtCore.QPointF) -> Tuple[float, float]:
        r = self.plot_rect()
        tr, tw = self.vp.from_px(pos.x() - r.left(), pos.y() - r.top())
        return float(tr), float(tw)

    def _in_plot(self, pos: QtCore.QPointF) -> bool:
        return self.plot_rect().contains(int(pos.x()), int(pos.y()))

    def _clamp_point(self, tr: float, tw: float) -> Tuple[float, float]:
        bx0, bx1, by0, by1 = self.vp.bounds
        return min(max(tr, 0.0), (self.session.traces.n_traces - 1) if self.session else bx1), min(max(tw, by0), by1)

    # -- drawing -----------------------------------------------------------------------------------------------------------------
    def _points(self, tr_idx: np.ndarray, twt: np.ndarray) -> List[QtCore.QPointF]:
        r = self.plot_rect()
        px, py = self.vp.to_px(tr_idx, twt)
        return [QtCore.QPointF(float(a) + r.left(), float(b) + r.top()) for a, b in zip(np.atleast_1d(px), np.atleast_1d(py))]

    def _path(self, tr_idx: np.ndarray, twt: np.ndarray) -> QtGui.QPolygonF:
        return QtGui.QPolygonF(self._points(tr_idx, twt))

    def _draw_line(self, p: QtGui.QPainter, twt: np.ndarray, i0: int, i1: int, pen: QtGui.QPen, stride: int) -> None:
        idx = np.arange(i0, i1, stride)
        if idx.size == 0:
            return
        ok = np.isfinite(twt[idx])
        p.setPen(pen)
        run: List[int] = []
        for k, good in zip(idx, ok):
            if good:
                run.append(int(k))
            elif run:
                p.drawPolyline(self._path(np.array(run), twt[run]))
                run = []
        if run:
            p.drawPolyline(self._path(np.array(run), twt[run]))

    def paintEvent(self, ev):  # noqa: N802
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), BACKGROUND)
        if self.session is None or self._qimage is None or self.image is None:
            p.setPen(TEXT_COLOR)
            p.drawText(self.rect(), _al(Qt.AlignmentFlag.AlignCenter), "File > Open ...  (a .jsf or .sgy sub-bottom line)")
            return
        im, vp, r = self.image, self.vp, self.plot_rect()
        p.save()
        p.setClipRect(r)
        sx = im.width / (im.x1 - im.x0)
        sy = im.height / (im.y1 - im.y0)
        src = QtCore.QRectF((vp.x0 - im.x0) * sx, (vp.y0 - im.y0) * sy, (vp.x1 - vp.x0) * sx, (vp.y1 - vp.y0) * sy)
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(QtCore.QRectF(r), self._qimage, src)
        ed = self.session.editor
        i0, i1 = self.visible_traces()
        i0, i1 = max(0, i0 - 1), min(ed.n_traces, i1 + 1)
        stride = max(1, (i1 - i0) // max(1, 2 * r.width()))
        if self.show_auto:
            pen = QtGui.QPen(AUTO_COLOR, 1.0, Qt.PenStyle.DashLine)
            self._draw_line(p, ed.auto, i0, i1, pen, stride)
        self._draw_line(p, ed.twt, i0, i1, QtGui.QPen(PICK_COLOR, 1.6), stride)
        for a, b in ed.edited_runs():
            if b > i0 and a < i1:
                self._draw_line(p, ed.twt, max(a, i0), min(b, i1), QtGui.QPen(EDITED_COLOR, 2.2), 1)
        pts = self._stroke if self._stroke else self._poly
        if pts:
            pts_a = np.array(pts)
            pen = QtGui.QPen(STROKE_COLOR, 1.4)
            p.setPen(pen)
            vertices = self._points(pts_a[:, 0], pts_a[:, 1])
            p.drawPolyline(QtGui.QPolygonF(vertices))
            if self._poly and self._hover is not None:
                q = self._to_data(self._hover)
                tail = self._path(np.array([pts_a[-1, 0], q[0]]), np.array([pts_a[-1, 1], q[1]]))
                p.setPen(QtGui.QPen(STROKE_COLOR, 1.0, Qt.PenStyle.DotLine))
                p.drawPolyline(tail)
            if self._poly:
                p.setBrush(STROKE_COLOR)
                for pt in vertices:
                    p.drawEllipse(pt, 3.0, 3.0)
        if self._range is not None:
            a, b = sorted(self._range)
            xa, _ = vp.to_px(a - 0.5, 0)
            xb, _ = vp.to_px(b + 0.5, 0)
            p.fillRect(QtCore.QRectF(float(xa) + r.left(), r.top(), float(xb - xa), r.height()), QtGui.QColor(255, 255, 255, 50))
        p.restore()
        self._draw_axes(p, r)

    def _draw_axes(self, p: QtGui.QPainter, r: QtCore.QRect) -> None:
        vp, ses = self.vp, self.session
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        p.setPen(QtGui.QPen(TEXT_COLOR, 1))
        p.drawRect(r.adjusted(0, 0, -1, -1))
        for ms in nice_ticks(vp.y0 * 1e3, vp.y1 * 1e3, max(3, r.height() // 55)):  # two-way time, left
            y = r.top() + (ms / 1e3 - vp.y0) / (vp.y1 - vp.y0) * r.height()
            p.drawLine(r.left() - 4, int(y), r.left(), int(y))
            p.drawText(QtCore.QRectF(0, y - 8, LEFT - 7, 16), _al(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), f"{ms:g}")
        p.drawText(2, r.top() + 10, "ms")
        v = ses.velocity
        for depth in nice_ticks(vp.y0 * v / 2, vp.y1 * v / 2, max(3, r.height() // 55)):  # depth below the sonar, right
            y = r.top() + (2 * depth / v - vp.y0) / (vp.y1 - vp.y0) * r.height()
            p.drawLine(r.right(), int(y), r.right() + 4, int(y))
            p.drawText(QtCore.QRectF(r.right() + 7, y - 8, RIGHT - 8, 16), _al(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), f"{depth:g}")
        p.drawText(r.right() + 7, r.top() + 10, f"m @{v:g}")
        base = r.bottom() + 1
        for t in nice_ticks(vp.x0, vp.x1, max(3, r.width() // 90)):  # trace numbers, lower row
            x = r.left() + (t - vp.x0) / (vp.x1 - vp.x0) * r.width()
            p.drawLine(int(x), base, int(x), base + 3)
            p.drawText(QtCore.QRectF(x - 40, base + 24, 80, 14), _al(Qt.AlignmentFlag.AlignHCenter), f"{t:g}")
        p.drawText(2, base + 36, "trace")
        d = ses.distance_m
        if d is not None and np.isfinite(d).sum() > 1:  # distance along the line, upper row
            ok = np.isfinite(d)
            idx, dd = np.arange(d.size)[ok], np.maximum.accumulate(d[ok])
            lo, hi = float(np.interp(vp.x0, idx, dd)), float(np.interp(vp.x1, idx, dd))
            for m in nice_ticks(lo, hi, max(3, r.width() // 90)):
                t = float(np.interp(m, dd, idx))
                x = r.left() + (t - vp.x0) / (vp.x1 - vp.x0) * r.width()
                p.drawLine(int(x), base, int(x), base + 6)
                p.drawText(QtCore.QRectF(x - 40, base + 8, 80, 14), _al(Qt.AlignmentFlag.AlignHCenter), f"{m:g}")
            p.drawText(2, base + 18, "m along")

    # -- mouse and keys --------------------------------------------------------------------------------------------------------
    def _cursor_message(self, pos: QtCore.QPointF) -> None:
        if self.session is None:
            return
        tr, tw = self._to_data(pos)
        i = self.session.info_at(tr, tw)
        parts = [f"trace {i['file_trace']}"]
        if "distance_m" in i:
            parts.append(f"{i['distance_m']:.1f} m along")
        parts.append(f"{i['twt_ms']:.2f} ms")
        parts.append(f"{i['depth_m']:.1f} m below the sonar")
        if "pick_ms" in i:
            parts.append(f"pick {i['pick_ms']:.2f} ms / {i['pick_depth_m']:.1f} m below the sonar"
                         + (f" = seabed {i['seabed_depth_m']:.1f} m" if "seabed_depth_m" in i else "") + (" (edited)" if i["edited"] else ""))
        if "altitude_m" in i:
            parts.append(f"altitude {i['altitude_m']:.1f} m")
        self.cursorText.emit("   |   ".join(parts))

    def mousePressEvent(self, ev):  # noqa: N802
        if self.session is None:
            return
        pos = ev.position()
        btn = ev.button()
        self.setFocus()
        if btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_last = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if btn != Qt.MouseButton.LeftButton or not self._in_plot(pos):
            return
        tr, tw = self._clamp_point(*self._to_data(pos))
        if self.tool == "draw":
            self._stroke = [(tr, tw)]
        elif self.tool == "polyline":
            self._poly.append((tr, tw))
        elif self.tool == "restore":
            self._range = [tr, tr]
        self.update()

    def mouseMoveEvent(self, ev):  # noqa: N802
        pos = ev.position()
        self._hover = pos
        if self._pan_last is not None:
            d = pos - self._pan_last
            self._pan_last = pos
            self.vp.pan_px(d.x(), d.y())
            self.update()
            self.viewChanged.emit()
        elif self._stroke is not None:
            tr, tw = self._clamp_point(*self._to_data(pos))
            if (tr, tw) != self._stroke[-1]:
                self._stroke.append((tr, tw))
            self.update()
        elif self._range is not None:
            self._range[1] = self._clamp_point(*self._to_data(pos))[0]
            self.update()
        elif self._poly:
            self.update()
        self._cursor_message(pos)

    def mouseReleaseEvent(self, ev):  # noqa: N802
        if self._pan_last is not None:
            self._pan_last = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            return
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        if self._stroke is not None:
            pts, self._stroke = self._stroke, None
            self._apply_line(pts)
        elif self._range is not None:
            a, b = sorted(self._range)
            self._range = None
            if self.session is not None and self.session.editor.restore_auto(int(round(a)), int(round(b)) + 1):
                self.pickChanged.emit()
        self.update()

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        if self.tool == "polyline" and ev.button() == Qt.MouseButton.LeftButton:
            self.finish_polyline()

    def _apply_line(self, pts: List[Tuple[float, float]]) -> None:
        if self.session is None or not pts:
            return
        try:
            n = self.session.draw(pts, snap=self.snap, window_ms=self.snap_window_ms)
        except Exception as e:  # e.g. a line too large to snap
            QtWidgets.QMessageBox.warning(self, "Sub-bottom", str(e))
            return
        if n:
            self.pickChanged.emit()

    def finish_polyline(self) -> None:
        pts, self._poly = self._poly, []
        self._apply_line(pts)
        self.update()

    def cancel(self) -> None:
        self._stroke, self._poly, self._range = None, [], None
        self.update()

    def zoom_at(self, px: float, py: float, fx: float, fy: float) -> None:
        """Zoom about the plot-area point ``(px, py)`` (pixels from its top-left corner)."""
        self.vp.zoom(px, py, fx, fy)
        self.update()
        self.viewChanged.emit()

    def wheelEvent(self, ev):  # noqa: N802
        if self.session is None:
            return
        f = 1.25 ** (ev.angleDelta().y() / 120.0)
        mods = ev.modifiers()
        r = self.plot_rect()
        pos = ev.position()
        fx = 1.0 if (mods & Qt.KeyboardModifier.ShiftModifier) else f
        fy = 1.0 if (mods & Qt.KeyboardModifier.ControlModifier) else f
        self.zoom_at(pos.x() - r.left(), pos.y() - r.top(), fx, fy)

    def keyPressEvent(self, ev):  # noqa: N802
        k = ev.key()
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_polyline()
        elif k == Qt.Key.Key_Escape:
            self.cancel()
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.vp.pan_px((1 if k == Qt.Key.Key_Right else -1) * self.plot_rect().width() * 0.1, 0)
            self.update()
            self.viewChanged.emit()
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            r = self.plot_rect()
            f = 1.25 if k != Qt.Key.Key_Minus else 0.8
            self.zoom_at(r.width() / 2, r.height() / 2, f, f)
        elif k == Qt.Key.Key_F:
            self.fit()
        else:
            super().keyPressEvent(ev)


# ---------------------------------------------------------------------------------------------------------------------
class _AutoDialog(QtWidgets.QDialog):
    def __init__(self, has_altitude: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Automatic pick")
        form = QtWidgets.QFormLayout(self)
        self.min_ms = QtWidgets.QDoubleSpinBox()
        self.max_ms = QtWidgets.QDoubleSpinBox()
        for w in (self.min_ms, self.max_ms):
            w.setRange(0, 5000)
            w.setDecimals(1)
            w.setSpecialValueText("none")
        self.guide = QtWidgets.QCheckBox("keep the pick near the recorded altitude")
        self.guide.setEnabled(has_altitude)
        self.width_m = QtWidgets.QDoubleSpinBox()
        self.width_m.setRange(0.5, 100)
        self.width_m.setValue(3.0)
        self.width_m.setSuffix(" m")
        form.addRow("earliest time (ms)", self.min_ms)
        form.addRow("latest time (ms)", self.max_ms)
        form.addRow(self.guide)
        form.addRow("allowed distance from the altitude", self.width_m)
        form.addRow(QtWidgets.QLabel("Stretches you edited by hand keep their picks."))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def values(self):
        return (self.min_ms.value() or None, self.max_ms.value() or None, self.guide.isChecked(), self.width_m.value())


class SbpWindow(QtWidgets.QMainWindow):
    def __init__(self, velocity: float = 1500.0, subsystem: int = 0, step: int = 1, max_traces: Optional[int] = None):
        super().__init__()
        self.velocity, self.subsystem, self.step, self.max_traces = velocity, subsystem, step, max_traces
        self.session: Optional[SbpSession] = None
        self._workers: List[_Worker] = []
        self._busy = False
        self.palette = "gray_r"
        self.view = SectionView()
        self.setCentralWidget(self.view)
        self.resize(1250, 780)
        self._build_actions()
        self._build_toolbar()
        self._build_display_dock()
        self.cursor_label = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.view.cursorText.connect(self.cursor_label.setText)
        self.view.pickChanged.connect(self._pick_changed)
        self._autosave = QtCore.QTimer(self)
        self._autosave.setInterval(60_000)
        self._autosave.timeout.connect(self._autosave_now)
        self._autosave.start()
        self._refresh()

    # -- layout --------------------------------------------------------------------------------------------------------------------
    def _act(self, text: str, slot, shortcut: Optional[str] = None, checkable: bool = False, tip: str = "") -> QtGui.QAction:
        a = QtGui.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        a.setCheckable(checkable)
        if tip:
            a.setToolTip(tip)
        a.triggered.connect(slot)
        return a

    def _build_actions(self) -> None:
        self.a_open = self._act("Open...", self.open_dialog, "Ctrl+O")
        self.a_save = self._act("Save pick", self.save, "Ctrl+S", tip="Save the pick beside the data file (<file>.sbppick.json)")
        self.a_csv = self._act("Export CSV...", self.export_csv_dialog, "Ctrl+E")
        self.a_quit = self._act("Quit", self.close, "Ctrl+Q")
        self.a_undo = self._act("Undo", self.undo, "Ctrl+Z")
        self.a_redo = self._act("Redo", self.redo, "Ctrl+Y")
        self.a_smooth = self._act("Smooth view", self.smooth_view, tip="Smooth the pick over the traces that are in the window")
        self.a_fill = self._act("Fill gaps", self.fill_gaps, tip="Fill traces without a pick by a straight line, in the window")
        self.a_snap_view = self._act("Snap view", self.snap_view, tip="Pull the pick in the window onto the strongest reflector near it")
        self.a_restore_view = self._act("Restore view", self.restore_view, tip="Automatic pick back for all traces in the window")
        self.a_auto = self._act("Automatic pick...", self.auto_dialog)
        self.a_fit = self._act("Fit", self.view.fit, "F")
        self.tool_actions = {}
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)
        for name, text, tip in (("draw", "Draw", "Drag along the seabed"), ("polyline", "Polyline", "Click points; double click or Enter to finish"),
                                ("restore", "Restore", "Drag a range of traces to give them the automatic pick back")):
            a = QtGui.QAction(text, self)
            a.setCheckable(True)
            a.setToolTip(tip)
            a.triggered.connect(lambda _c=False, n=name: self._set_tool(n))
            group.addAction(a)
            self.tool_actions[name] = a
        self.tool_actions["draw"].setChecked(True)
        self.a_show_auto = self._act("Show automatic pick", self._toggle_auto, checkable=True)
        menu = self.menuBar()
        m = menu.addMenu("&File")
        for a in (self.a_open, self.a_save, self.a_csv, None, self.a_quit):
            m.addSeparator() if a is None else m.addAction(a)
        m = menu.addMenu("&Edit")
        for a in (self.a_undo, self.a_redo, None, self.a_smooth, self.a_fill, self.a_snap_view, self.a_restore_view, None, self.a_auto):
            m.addSeparator() if a is None else m.addAction(a)
        m = menu.addMenu("&View")
        m.addAction(self.a_fit)
        m.addAction(self.a_show_auto)

    def _build_toolbar(self) -> None:
        tb = self.addToolBar("Pick")
        tb.setMovable(False)
        for a in (self.a_open, self.a_save, self.a_undo, self.a_redo):
            tb.addAction(a)
        tb.addSeparator()
        for a in self.tool_actions.values():
            tb.addAction(a)
        tb.addSeparator()
        self.snap_box = QtWidgets.QCheckBox("Snap to reflector")
        self.snap_box.toggled.connect(lambda v: setattr(self.view, "snap", bool(v)))
        tb.addWidget(self.snap_box)
        self.snap_ms = QtWidgets.QDoubleSpinBox()
        self.snap_ms.setRange(0.1, 50.0)
        self.snap_ms.setValue(2.0)
        self.snap_ms.setSuffix(" ms")
        self.snap_ms.setToolTip("how far from the line you draw the strongest reflector is looked for")
        self.snap_ms.valueChanged.connect(lambda v: setattr(self.view, "snap_window_ms", float(v)))
        tb.addWidget(self.snap_ms)
        tb.addSeparator()
        for a in (self.a_smooth, self.a_fill, self.a_snap_view, self.a_restore_view, self.a_auto, self.a_fit):
            tb.addAction(a)

    def _build_display_dock(self) -> None:
        dock = QtWidgets.QDockWidget("Display", self)
        w = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(w)
        self.gain_box = QtWidgets.QCheckBox("time-varying gain")
        self.gain_box.setChecked(True)
        self.range_db = QtWidgets.QDoubleSpinBox()
        self.range_db.setRange(10, 120)
        self.range_db.setValue(45)
        self.range_db.setSuffix(" dB")
        self.agc_ms = QtWidgets.QDoubleSpinBox()
        self.agc_ms.setRange(0, 500)
        self.agc_ms.setSpecialValueText("off")
        self.agc_ms.setSuffix(" ms")
        self.pal_box = QtWidgets.QComboBox()
        self.pal_box.addItems(list(PALETTES))
        self.pal_box.currentTextChanged.connect(self._palette_changed)
        apply_btn = QtWidgets.QPushButton("Apply")
        apply_btn.clicked.connect(self.rerender)
        form.addRow(self.gain_box)
        form.addRow("range", self.range_db)
        form.addRow("AGC window", self.agc_ms)
        form.addRow("colours", self.pal_box)
        form.addRow(apply_btn)
        dock.setWidget(w)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    # -- state -----------------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        ses = self.session
        have = ses is not None
        self.a_undo.setEnabled(have and ses.editor.can_undo)
        self.a_redo.setEnabled(have and ses.editor.can_redo)
        for a in (self.a_save, self.a_csv, self.a_smooth, self.a_fill, self.a_snap_view, self.a_restore_view, self.a_auto, self.a_fit):
            a.setEnabled(have)
        name = os.path.basename(ses.source) if have and ses.source else "synthetic line"
        self.setWindowTitle(("Sub-bottom pick editor" if not have else f"{'*' if ses.dirty else ''}{name} - sub-bottom pick editor"))

    def _set_tool(self, name: str) -> None:
        self.view.cancel()
        self.view.tool = name

    def _toggle_auto(self, on: bool) -> None:
        self.view.show_auto = bool(on)
        self.view.update()

    def _palette_changed(self, name: str) -> None:
        self.palette = name
        self.view.set_palette(name)

    def _pick_changed(self) -> None:
        self._refresh()
        self.view.update()

    def say(self, text: str) -> None:
        self.statusBar().showMessage(text, 15_000)

    # -- background work ---------------------------------------------------------------------------------------------------------
    def _run(self, fn: Callable[[], object], on_done: Callable[[object], None], message: str) -> None:
        if self._busy:
            self.say("busy - wait for the current job")
            return
        self._busy = True
        self.say(message)
        w = _Worker(fn, self)
        self._workers.append(w)

        def finish(res):
            self._busy = False
            try:
                on_done(res)
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Sub-bottom", f"{type(e).__name__}: {e}")

        def fail(msg):
            self._busy = False
            self.say("failed")
            QtWidgets.QMessageBox.critical(self, "Sub-bottom", msg)

        w.done.connect(finish)
        w.failed.connect(fail)
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)  # only when the thread has really ended
        w.start()

    def _render_args(self) -> dict:
        return dict(gain=self.gain_box.isChecked(), range_db=self.range_db.value(), agc_ms=self.agc_ms.value() or None)

    # -- actions ---------------------------------------------------------------------------------------------------------------------------
    def open_dialog(self) -> None:
        if not self._confirm_discard():
            return
        start = os.path.dirname(self.session.source) if self.session and self.session.source else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a sub-bottom line", start, "Sub-bottom lines (*.jsf *.sgy *.segy);;All files (*)")
        if path:
            self.open_file(path)

    def open_file(self, path: str) -> None:
        kw = dict(subsystem=self.subsystem, step=self.step, max_traces=self.max_traces, velocity=self.velocity)
        args = self._render_args()

        def job():
            s = SbpSession.from_file(path, **kw)
            return s, s.render(**args)

        self._run(job, lambda res: self.load_session(res[0], res[1]), f"reading {os.path.basename(path)} ...")

    def load_session(self, session: SbpSession, image: Optional[SectionImage] = None) -> None:
        """Show an opened line (the picture is made here if it was not given)."""
        image = image if image is not None else session.render(**self._render_args())
        self.session = session
        self.view.set_session(session, image, self.palette)
        self._refresh()
        self.say("; ".join(session.notes) if session.notes else f"{session.traces.n_traces} traces")

    def rerender(self) -> None:
        if self.session is None:
            return
        ses, args = self.session, self._render_args()
        self._run(lambda: ses.render(**args), lambda im: self.view.set_image(im, self.palette, keep_view=True), "making the picture ...")

    def save(self) -> bool:
        if self.session is None:
            return True
        try:
            dest = self.session.save()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Sub-bottom", f"The pick could not be saved: {type(e).__name__}: {e}")
            return False
        self._refresh()
        self.say(f"saved {dest}")
        return True

    def _autosave_now(self) -> None:
        if self.session is not None and self.session.dirty and self.session.sidecar and not self._busy:
            try:
                self.session.save()
                self._refresh()
                self.say("pick saved automatically")
            except Exception as e:
                self.say(f"automatic save failed: {e}")

    def export_csv_dialog(self) -> None:
        if self.session is None:
            return
        base = (self.session.source or "line") + ".pick.csv"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export the pick as CSV", base, "CSV (*.csv)")
        if path:
            try:
                self.session.export_csv(path)
                self.say(f"wrote {path}")
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Sub-bottom", f"{type(e).__name__}: {e}")

    def undo(self) -> None:
        if self.session and self.session.editor.undo():
            self._pick_changed()

    def redo(self) -> None:
        if self.session and self.session.editor.redo():
            self._pick_changed()

    def smooth_view(self) -> None:
        if self.session is None:
            return
        sigma, ok = QtWidgets.QInputDialog.getDouble(self, "Smooth", "Smoothing (traces):", 3.0, 0.5, 200.0, 1)
        if ok:
            a, b = self.view.visible_traces()
            self.say(f"{self.session.editor.smooth(a, b, sigma)} picks changed")
            self._pick_changed()

    def fill_gaps(self) -> None:
        if self.session:
            a, b = self.view.visible_traces()
            self.say(f"{self.session.editor.fill_gaps(a, b)} gaps filled")
            self._pick_changed()

    def snap_view(self) -> None:
        if self.session:
            a, b = self.view.visible_traces()
            try:
                self.say(f"{self.session.snap_range(a, b, self.snap_ms.value())} picks changed")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Sub-bottom", str(e))
            self._pick_changed()

    def restore_view(self) -> None:
        if self.session:
            a, b = self.view.visible_traces()
            self.say(f"{self.session.editor.restore_auto(a, b)} picks restored")
            self._pick_changed()

    def auto_dialog(self) -> None:
        if self.session is None:
            return
        dlg = _AutoDialog(self.session.has_altitude, self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            mn, mx, guide, width = dlg.values()
            ses = self.session
            def done(n):
                self._pick_changed()
                self.say(f"{n} picks changed")

            self._run(lambda: ses.run_auto(mn, mx, guide, width), done, "picking the seabed ...")

    def _confirm_discard(self) -> bool:
        if self.session is None or not self.session.dirty:
            return True
        Btn = QtWidgets.QMessageBox.StandardButton
        ans = QtWidgets.QMessageBox.question(self, "Sub-bottom", "The pick has changes that are not saved. Save them?", Btn.Save | Btn.Discard | Btn.Cancel)
        if ans == Btn.Save:
            return self.save()
        return ans == Btn.Discard

    def closeEvent(self, ev):  # noqa: N802
        if self._busy:
            for w in list(self._workers):
                w.wait(5000)
        if self._confirm_discard():
            ev.accept()
        else:
            ev.ignore()


# ---------------------------------------------------------------------------------------------------------------------
def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])


def launch(path: Optional[str] = None, *, velocity: float = 1500.0, subsystem: int = 0, step: int = 1, max_traces: Optional[int] = None) -> int:
    app = _app()
    win = SbpWindow(velocity=velocity, subsystem=subsystem, step=step, max_traces=max_traces)
    win.show()
    if path:
        win.open_file(path)
    return int(app.exec())


def selftest(path: Optional[str] = None, png: Optional[str] = None, **kw) -> Tuple[bool, List[str]]:
    """Open a window without showing it on the screen, drive it with real mouse events and report what worked. ``path``: a line to open
    (default: a made-up one). Returns ``(all_ok, report lines)``; ``png`` is where a picture of the window is written."""
    from PySide6 import QtTest

    from .sbpsession import synthetic_traces

    lines: List[str] = []
    ok_all = True

    def check(name: str, fn: Callable[[], Optional[str]]) -> None:
        nonlocal ok_all
        try:
            msg = fn()
        except Exception as e:  # report and go on to the next check
            msg = f"raised {type(e).__name__}: {e}"
        if msg:
            ok_all = False
            lines.append(f"FAILED  {name}: {msg}")
        else:
            lines.append(f"ok      {name}")

    app = _app()
    win = SbpWindow(**kw)
    win._autosave.stop()
    state: dict = {}

    def load() -> Optional[str]:
        if path:
            ses = SbpSession.from_file(path, subsystem=kw.get("subsystem", 0), step=kw.get("step", 1), max_traces=kw.get("max_traces"),
                                       velocity=kw.get("velocity", 1500.0), use_sidecar=False)
            ses.source = ""  # the test draws on the line: nothing may be written beside the user's data (no automatic save, no sidecar)
        else:
            tr, truth = synthetic_traces(n_traces=300)
            ses = SbpSession(tr)
            ses.run_auto(max_ms=70)
            state["truth"] = truth
        state["ses"] = ses
        win.load_session(ses)
        win.resize(1200, 700)
        win.show()
        app.processEvents()
        if win.view.image is None:
            return "no picture was made"
        return None

    def shows() -> Optional[str]:
        img = win.view.grab().toImage()
        colours = set()
        for y in range(0, img.height(), 7):
            for x in range(0, img.width(), 7):
                colours.add(img.pixel(x, y))
        if len(colours) < 12:
            return f"the window looks blank ({len(colours)} colours)"
        if png:
            win.grab().save(png)
        return None

    def mouse_draw() -> Optional[str]:
        v, ses = win.view, state["ses"]
        r = v.plot_rect()
        before = int(ses.editor.edited.sum())
        v.tool = "draw"
        t_lo, t_hi = v.vp.y0, v.vp.y1

        def pt(trace: float, twt: float) -> QtCore.QPoint:
            px, py = v.vp.to_px(trace, twt)
            return QtCore.QPoint(int(r.left() + float(px)), int(r.top() + float(py)))

        y = float(np.nanmedian(ses.editor.twt))
        a, b = pt(40, y), pt(80, y)
        QtTest.QTest.mousePress(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
        for k in range(1, 9):
            QtTest.QTest.mouseMove(v, QtCore.QPoint(a.x() + (b.x() - a.x()) * k // 8, a.y()))
        QtTest.QTest.mouseRelease(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b)
        app.processEvents()
        n = int(ses.editor.edited.sum()) - before
        if n < 20:
            return f"a mouse drag changed only {n} picks (expected about 40)"
        if not ses.dirty or not win.a_undo.isEnabled():
            return "the edit did not reach the undo list"
        win.undo()
        if int(ses.editor.edited.sum()) != before:
            return "undo did not take the drag back"
        win.redo()
        return None

    def polyline() -> Optional[str]:
        v, ses = win.view, state["ses"]
        r = v.plot_rect()
        v.tool = "polyline"
        y = float(np.nanmedian(ses.editor.twt))

        def pt(trace: float) -> QtCore.QPoint:
            px, py = v.vp.to_px(trace, y)
            return QtCore.QPoint(int(r.left() + float(px)), int(r.top() + float(py)))

        for t in (150, 170):
            QtTest.QTest.mouseClick(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pt(t))
        QtTest.QTest.keyClick(v, Qt.Key.Key_Return)
        app.processEvents()
        v.tool = "draw"
        if not ses.editor.edited[155:165].all():
            return "click, click, Enter did not draw the line"
        return None

    def zoom_pan() -> Optional[str]:
        v = win.view
        w0 = v.vp.x1 - v.vp.x0
        v.zoom_at(200, 100, 2.0, 2.0)
        if not (v.vp.x1 - v.vp.x0) < 0.6 * w0:
            return "zoom did not narrow the view"
        v.vp.pan_px(30, 0)
        v.fit()
        app.processEvents()
        v.grab()
        return None if abs((v.vp.x1 - v.vp.x0) - w0) < 1e-6 else "Fit did not show the whole line again"

    def snap_edit() -> Optional[str]:
        v, ses = win.view, state["ses"]
        ses.draw([(200, float(np.nanmedian(ses.editor.twt)) + 0.001), (230, float(np.nanmedian(ses.editor.twt)) + 0.001)], snap=True, window_ms=3.0)
        win.fill_gaps()
        win.say("")
        return None

    def save_load() -> Optional[str]:
        ses = state["ses"]
        d = tempfile.mkdtemp(prefix="sbpgui-selftest-")
        out = ses.save(os.path.join(d, "pick.sbppick.json"))
        back = sbpedit.PickEditor.load(out, n_traces=ses.traces.n_traces)
        if not np.allclose(back.twt, ses.editor.twt, equal_nan=True):
            return "the saved pick does not read back the same"
        ses.export_csv(os.path.join(d, "pick.csv"))
        return None

    def rerender() -> Optional[str]:
        im = state["ses"].render(gain=False, range_db=30.0)
        win.view.set_image(im, "viridis", keep_view=True)
        win.view.grab()
        return None

    def cursor_info() -> Optional[str]:
        ses = state["ses"]
        i = ses.info_at(100, 0.04)
        return None if "depth_m" in i else "the cursor information is empty"

    for name, fn in (("open and make the picture", load), ("the picture is drawn", shows), ("draw with the mouse, undo, redo", mouse_draw),
                     ("polyline: click, click, Enter", polyline), ("zoom, pan and fit", zoom_pan), ("draw with snap, fill gaps", snap_edit),
                     ("save the pick, read it back, write the CSV", save_load), ("another palette and range", rerender),
                     ("cursor information", cursor_info)):
        check(name, fn)
        if name.startswith("open") and lines[-1].startswith("FAILED"):
            break
    if "ses" in state:
        state["ses"]._saved_version = state["ses"].editor.version  # so closing does not ask about unsaved work
    win.close()
    app.processEvents()
    return ok_all, lines
