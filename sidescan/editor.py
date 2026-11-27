"""Nav editor logic without any window code (the tkinter layer in gui.py is a thin shell around this).

Workflow, as in a conventional nav editor:

1. *Pick segment*: click two points on the nav line. They become the **anchors** of an edit; the
   line is not moved outside them.
2. *Add vertex*: click on the nav line between the anchors to add a vertex.
3. *Move*: drag any vertex (this works in every mode). The nav line between the anchors bends
   smoothly through the vertices, and the swath of every ping in between follows.
4. *Heading*: an arrow appears at the selected vertex; drag its tip to change the heading there. The
   change is blended smoothly to zero at the anchors and turns the swath about the fish position.

All positions on the screen are UTM metres converted with :class:`sidescan.viewer.View`.
"""
from __future__ import annotations

import datetime as _dt
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import navedit
from . import viewer as V

MODES = ("segment", "vertex", "move", "heading")
HINTS = {
    "segment": "Pick segment: click two points on the nav line (the ends stay fixed).",
    "vertex": "Add vertex: click on the nav line between the green anchors. Drag a vertex to move it.",
    "move": "Move: drag a vertex; right-click a vertex to delete it.",
    "heading": "Heading: click a vertex to select it, then drag the end of its arrow to turn the swath.",
}


def pick_next(hits: Sequence[int], selected: Optional[int]) -> Optional[int]:
    """Cycle through the lines under the pointer: the one after the selected line (in index order), else the topmost.

    ``hits`` is ordered topmost first, as returned by :func:`sidescan.viewer.hit_lines`."""
    if not hits:
        return None
    if selected is None or selected not in hits:
        return hits[0]
    ordered = sorted(hits)
    return ordered[(ordered.index(selected) + 1) % len(ordered)]


def _utc(t: float) -> str:
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%H:%M:%S")


class NavEditorState:
    """Editing state of one line: the unedited track, the edits, and the current tool."""

    HIT_PX = 12.0  # how close (screen pixels) a click must be to the nav line / a vertex

    def __init__(self, ln: "V.LineData", edits: Optional["navedit.NavEditSet"] = None):
        if ln.cache is None:
            raise ValueError("this line has no cached navigation; reprocess it first")
        base = ln.cache["base"]
        self.line = ln
        self.t = np.asarray(base.time, float)
        self._hu = np.degrees(np.unwrap(np.radians(np.asarray(base.heading_deg, float))))
        self.hdrag = False
        self.bE = np.asarray(base.E, float)
        self.bN = np.asarray(base.N, float)
        self.edits = edits.copy() if edits is not None else navedit.NavEditSet(ln.zone, ln.north)
        self.mode = "segment"
        self.pending: Optional[float] = None  # first anchor, waiting for the second
        self.cur: Optional[int] = None  # active edit
        self.sel: Optional[Tuple[int, int]] = None  # (edit, vertex)
        self.dragging = False
        self.changed = False  # edits differ from the last rebuilt mosaic
        self.saved_snapshot = self.edits.to_dict()
        self._undo: List[dict] = []
        self.message = HINTS["segment"]
        self._cache_key = None
        self._cE = self._cN = None

    # -- geometry ---------------------------------------------------------------------------
    def track(self) -> Tuple[np.ndarray, np.ndarray]:
        """Edited track (base + corrections)."""
        key = repr(self.edits.to_dict()["edits"])
        if key != self._cache_key:
            dE, dN = self.edits.correction(self.t)
            self._cE, self._cN = self.bE + dE, self.bN + dN
            self._cache_key = key
        return self._cE, self._cN

    def base_at(self, t: float) -> Tuple[float, float]:
        return float(np.interp(t, self.t, self.bE)), float(np.interp(t, self.t, self.bN))

    def base_heading(self, t: float) -> float:
        """Heading of the unedited track at ``t`` (degrees clockwise from north)."""
        return float(np.interp(t, self.t, self._hu) % 360.0)

    def heading_at(self, t: float) -> float:
        return (self.base_heading(t) + float(self.edits.heading_correction(np.array([t]))[0])) % 360.0

    HEAD_PX = 90.0  # length of the heading arrow on the screen

    def heading_arrow(self, view, w: int, h: int):
        """``(vx, vy, tipx, tipy, bearing)`` of the selected vertex's heading arrow in screen pixels, or None."""
        if self.sel is None:
            return None
        ei, vi = self.sel
        if ei >= len(self.edits.edits) or vi >= len(self.edits.edits[ei].vertices):
            return None
        v = self.edits.edits[ei].vertices[vi]
        bE, bN = self.base_at(v[0])
        vx, vy = (float(a) for a in view.screen(bE + v[1], bN + v[2], w, h))
        b = (self.base_heading(v[0]) + v[3]) % 360.0
        r = np.radians(b)
        return vx, vy, vx + self.HEAD_PX * np.sin(r), vy - self.HEAD_PX * np.cos(r), b

    def nearest(self, view, w: int, h: int, sx: float, sy: float) -> Optional[Tuple[int, float]]:
        """Index of the track sample nearest to a screen point, if within ``HIT_PX``."""
        E, N = self.track()
        px, py = view.screen(E, N, w, h)
        d2 = (px - sx) ** 2 + (py - sy) ** 2
        i = int(np.argmin(d2))
        return (i, float(np.sqrt(d2[i]))) if d2[i] <= self.HIT_PX**2 else None

    def vertex_positions(self) -> List[Tuple[int, int, float, float]]:
        """``(edit, vertex, E, N)`` for every vertex, at its edited position."""
        out = []
        for ei, e in enumerate(self.edits.edits):
            for vi, v in enumerate(e.vertices):
                bE, bN = self.base_at(v[0])
                out.append((ei, vi, bE + v[1], bN + v[2]))
        return out

    def hit_vertex(self, view, w: int, h: int, sx: float, sy: float) -> Optional[Tuple[int, int]]:
        best, bd = None, self.HIT_PX**2
        for ei, vi, E, N in self.vertex_positions():
            px, py = view.screen(E, N, w, h)
            d2 = (float(px) - sx) ** 2 + (float(py) - sy) ** 2
            if d2 <= bd:
                best, bd = (ei, vi), d2
        return best

    # -- history ----------------------------------------------------------------------------
    def _push(self) -> None:
        self._undo.append(self.edits.to_dict())
        del self._undo[:-50]

    def undo(self) -> bool:
        if not self._undo:
            self.message = "Nothing to undo."
            return False
        self.edits = navedit.NavEditSet.from_dict(self._undo.pop())
        if self.cur is not None and self.cur >= len(self.edits.edits):
            self.cur = None
        self.sel = None
        self.pending = None
        self.changed = True
        self.message = "Undone."
        return True

    @property
    def dirty(self) -> bool:
        """Edits differ from what is saved on disk."""
        return self.edits.to_dict() != self.saved_snapshot

    def mark_saved(self) -> None:
        self.saved_snapshot = self.edits.to_dict()

    # -- tools ------------------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.pending = None
        self.message = HINTS[mode]
        if mode == "heading":
            if self.sel is None:  # pick the first vertex of the active (or any) edit so the arrow shows at once
                order = ([self.cur] if self.cur is not None and self.cur < len(self.edits.edits) else []) + list(range(len(self.edits.edits)))
                for ei in order:
                    if self.edits.edits[ei].vertices:
                        self.sel, self.cur = (ei, 0), ei
                        break
            if self.sel is None:
                self.message = "Heading: add a vertex first (tool 2), then come back here."

    def click(self, view, w: int, h: int, sx: float, sy: float) -> str:
        """A click that was not a drag; acts according to the mode."""
        hit = self.nearest(view, w, h, sx, sy)
        if self.mode == "segment":
            if hit is None:
                self.message = "Click on the nav line (the thin yellow line)."
                return self.message
            t = float(self.t[hit[0]])
            if self.pending is None:
                inside = self.edits.find(t)
                if inside is not None:
                    self.cur, self.sel = inside, None
                    self.mode = "vertex"
                    self.message = "Existing edit selected. Click to add vertices, or drag one."
                    return self.message
                self.pending = t
                self.message = f"First anchor at {_utc(t)}. Click the second anchor."
                return self.message
            t0, t1 = self.pending, t
            self.pending = None
            try:
                self._push()
                self.cur = self.edits.add_edit(t0, t1)
            except ValueError as e:
                self._undo.pop()
                self.message = str(e)
                return self.message
            self.sel = None
            self.mode = "vertex"
            e = self.edits.edits[self.cur]
            self.message = f"Segment {_utc(e.t0)} - {_utc(e.t1)}. Click on the line between the anchors to add a vertex."
            return self.message
        if self.mode == "vertex":
            if hit is None:
                self.message = "Click on the nav line."
                return self.message
            t = float(self.t[hit[0]])
            ei = self.edits.find(t)
            if ei is None:
                self.message = "That point is outside every segment. Pick a segment first."
                return self.message
            e = self.edits.edits[ei]
            if not (e.t0 + 1.0 <= t <= e.t1 - 1.0):
                self.message = "Too close to an anchor; click further inside the segment."
                return self.message
            self._push()
            vi = e.add_vertex(t)
            self.cur, self.sel = ei, (ei, vi)
            self.changed = True
            self.mode = "move"
            self.message = "Vertex added. Drag it to move the data."
            return self.message
        if self.mode == "heading":
            v = self.hit_vertex(view, w, h, sx, sy)
            if v is None:
                self.message = "Click a vertex to select it; its arrow then appears."
            else:
                self.sel, self.cur = v, v[0]
                self.message = f"Vertex selected. Drag the end of the arrow to turn the swath (now {self.heading_at(self.edits.edits[v[0]].vertices[v[1]][0]):.1f} deg)."
            return self.message
        self.message = HINTS["move"]
        return self.message

    def press(self, view, w: int, h: int, sx: float, sy: float) -> bool:
        """Start dragging if a vertex (or, in heading mode, the heading arrow) is under the pointer. Returns True if consumed."""
        if self.mode == "heading":
            a = self.heading_arrow(view, w, h)
            if a is None:
                return False
            vx, vy, tx, ty, _ = a
            dx, dy = tx - vx, ty - vy
            L2 = dx * dx + dy * dy
            u = 0.0 if L2 == 0 else min(1.0, max(0.0, ((sx - vx) * dx + (sy - vy) * dy) / L2))
            if (sx - (vx + u * dx)) ** 2 + (sy - (vy + u * dy)) ** 2 > (self.HIT_PX + 2) ** 2 or u < 0.25:
                return False
            self._push()
            self.hdrag = self.dragging = True
            self.cur = self.sel[0]
            return True
        v = self.hit_vertex(view, w, h, sx, sy)
        if v is None:
            return False
        self._push()
        self.sel, self.cur, self.dragging = v, v[0], True
        return True

    def drag(self, view, w: int, h: int, sx: float, sy: float) -> None:
        if not (self.dragging and self.sel):
            return
        ei, vi = self.sel
        e = self.edits.edits[ei]
        if self.hdrag:
            a = self.heading_arrow(view, w, h)
            vx, vy = a[0], a[1]
            if (sx - vx) ** 2 + (sy - vy) ** 2 < 8.0**2:
                return  # too close to the vertex to define a direction
            bearing = float(np.degrees(np.arctan2(sx - vx, -(sy - vy))) % 360.0)
            d = (bearing - self.base_heading(e.vertices[vi][0]) + 180.0) % 360.0 - 180.0
            e.set_vertex_heading(vi, d)
            self.changed = True
            return
        x, y = view.world(sx, sy, w, h)
        bE, bN = self.base_at(e.vertices[vi][0])
        e.move_vertex(vi, x - bE, y - bN)
        self.changed = True

    def release(self) -> bool:
        """End a drag; returns True if a vertex was moved (a re-render is due)."""
        was = self.dragging
        heading, self.hdrag = self.hdrag, False
        self.dragging = False
        if was and heading:
            ei, vi = self.sel
            v = self.edits.edits[ei].vertices[vi]
            self.message = f"Heading at {_utc(v[0])}: {self.heading_at(v[0]):.1f} deg ({v[3]:+.1f} deg from the filtered heading)."
        elif was:
            ei, vi = self.sel
            v = self.edits.edits[ei].vertices[vi]
            self.message = f"Vertex at {_utc(v[0])}: shifted {v[1]:+.1f} m east, {v[2]:+.1f} m north."
        return was

    def delete_vertex(self, ei: int, vi: int) -> None:
        self._push()
        self.edits.edits[ei].remove_vertex(vi)
        self.sel = None
        self.changed = True
        self.message = "Vertex deleted."

    def reset_active(self) -> None:
        """Remove every vertex of the active edit (the anchors stay)."""
        if self.cur is None or self.cur >= len(self.edits.edits):
            self.message = "No active segment."
            return
        self._push()
        self.edits.edits[self.cur].vertices = []
        self.sel = None
        self.changed = True
        self.message = "Vertices removed from the segment."

    def delete_active(self) -> None:
        """Remove the active edit altogether."""
        if self.cur is None or self.cur >= len(self.edits.edits):
            self.message = "No active segment."
            return
        self._push()
        self.edits.remove_edit(self.cur)
        self.cur = self.sel = None
        self.changed = True
        self.message = "Segment removed."

    # -- drawing ----------------------------------------------------------------------------
    def render(self, lines: Sequence["V.LineData"], view, w: int, h: int, *, grid: bool = False, **overview):
        """The map with every visible line plus the nav-editing overlay, as a PIL image. ``overview`` (mode, opacity,
        swipe, ...) goes to :func:`sidescan.viewer.render_overview`; the edited line is its selected line."""
        from PIL import ImageDraw

        names = [ln.path for ln in lines]
        sel = names.index(self.line.path) if self.line.path in names else None
        overview.setdefault("tracks", False)
        overview.setdefault("labels", False)
        im = V.render_overview(lines, view, w, h, selected=sel, grid=grid, **overview)
        d = ImageDraw.Draw(im)
        E, N = self.track()
        px, py = view.screen(E, N, w, h)
        pts = list(zip(px.tolist(), py.tolist()))
        step = max(1, len(pts) // 3000)
        d.line(pts[::step], fill=(255, 235, 60), width=1)
        # where the edit moved the line, show the original too
        moved = np.hypot(E - self.bE, N - self.bN) > 0.05
        if moved.any():
            bx, by = view.screen(self.bE, self.bN, w, h)
            seg = []
            for i in range(len(pts)):
                if moved[i]:
                    seg.append((float(bx[i]), float(by[i])))
                elif seg:
                    d.line(seg[:: max(1, len(seg) // 600)], fill=(255, 90, 90), width=1)
                    seg = []
            if seg:
                d.line(seg[:: max(1, len(seg) // 600)], fill=(255, 90, 90), width=1)
        # time ticks
        span = float(self.t[-1] - self.t[0])
        tick = V._nice_length(max(span / 12.0, 1.0))
        t_first = np.ceil(self.t[0] / tick) * tick
        for tt in np.arange(t_first, self.t[-1], tick):
            i = int(np.searchsorted(self.t, tt))
            if 0 <= i < len(pts):
                x, y = pts[i]
                d.ellipse([x - 2, y - 2, x + 2, y + 2], outline=(255, 235, 60))
                d.text((x + 5, y - 11), _utc(tt), fill=(255, 235, 60))
        # edits
        for ei, e in enumerate(self.edits.edits):
            i0, i1 = int(np.searchsorted(self.t, e.t0)), int(np.searchsorted(self.t, e.t1))
            seg = pts[i0 : i1 + 1]
            if len(seg) >= 2:
                d.line(seg[:: max(1, len(seg) // 800)], fill=(0, 230, 255) if ei == self.cur else (0, 150, 190), width=3)
            for tt in (e.t0, e.t1):
                x, y = (float(a) for a in view.screen(*self.base_at(tt), w, h))
                d.rectangle([x - 5, y - 5, x + 5, y + 5], fill=(60, 220, 90), outline=(0, 0, 0))
        if self.pending is not None:
            x, y = (float(a) for a in view.screen(*self.base_at(self.pending), w, h))
            d.rectangle([x - 6, y - 6, x + 6, y + 6], fill=(255, 60, 220), outline=(0, 0, 0))
        for ei, vi, ve, vn in self.vertex_positions():
            x, y = (float(a) for a in view.screen(ve, vn, w, h))
            active = self.sel == (ei, vi)
            r = 7 if active else 5
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 70, 70) if active else (255, 150, 30), outline=(255, 255, 255))
        if self.mode == "heading":
            a = self.heading_arrow(view, w, h)
            if a is not None:
                vx, vy, tx, ty, b = a
                ei, vi = self.sel
                v = self.edits.edits[ei].vertices[vi]
                ob = np.radians(self.base_heading(v[0]))                      # the filtered heading, for reference
                d.line([(vx, vy), (vx + self.HEAD_PX * np.sin(ob), vy - self.HEAD_PX * np.cos(ob))], fill=(255, 90, 90), width=1)
                d.line([(vx, vy), (tx, ty)], fill=(255, 60, 220), width=3)
                r = np.radians(b)
                for sgn in (-1, 1):  # arrow head
                    ang = r + np.pi + sgn * 0.45
                    d.line([(tx, ty), (tx + 14 * np.sin(ang), ty - 14 * np.cos(ang))], fill=(255, 60, 220), width=3)
                d.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], outline=(255, 255, 255), fill=(255, 60, 220))
                d.text((tx + 10, ty - 6), f"{b:.1f} deg  ({v[3]:+.1f})", fill=(255, 200, 250))
        d.text((8, 6), f"{self.line.name}  -  {self.mode.upper()}  -  {self.message}", fill=(255, 255, 255))
        return im

    def summary(self) -> str:
        n = sum(len(e.vertices) for e in self.edits.edits)
        big = max((e.max_shift() for e in self.edits.edits), default=0.0)
        hd = max((e.max_heading() for e in self.edits.edits), default=0.0)
        return f"{len(self.edits.edits)} segment(s), {n} vertex(es), largest shift {big:.1f} m, largest heading change {hd:.1f} deg"


class MapController:
    """Everything the main map does besides drawing widgets: view, overlap mode, swipe, and in-place nav editing.

    The tkinter layer only forwards mouse events here and shows the PIL image returned by :meth:`render`.
    """

    GRAB_PX = 12.0  # while editing, the swipe divider is only grabbed this close to it
    AUTO_PX = 6.0   # automatic swipe: how far the pointer must have moved (recently) before the side follows it

    def __init__(self):
        self.view = V.View()
        self.mode = "cover"
        self.opacity = 0.5
        self.raise_selected = True
        self.swipe_on = False
        self.swipe_orient = "r"  # edge the swipe comes from: l, r, t or b
        self.swipe_auto = False  # True: the edge follows the direction of the drag (swipe_orient then holds the current one)
        self._acc = (0.0, 0.0)  # recent pointer movement, for the automatic side
        self.swipe_pos: Optional[float] = None
        self.bg = (28, 30, 34)  # map background colour
        self.scale = None  # palettes.ColorScale; None = plain grey, each line on its own scale
        self.lut = None    # 256 x 3 colour table for ``scale``
        self.state: Optional[NavEditorState] = None
        self.original: Optional["V.LineData"] = None
        self._kind: Optional[str] = None
        self._press_xy = (0.0, 0.0)
        self._last = (0.0, 0.0)
        self._moved = False

    # -- settings ---------------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in V.OVERLAP_MODES:
            raise ValueError(mode)
        self.mode = mode

    def set_opacity(self, pct: float) -> None:
        self.opacity = float(min(1.0, max(0.0, pct / 100.0)))

    def swipe_tuple(self, w: int, h: int) -> Optional[Tuple[str, float]]:
        if not self.swipe_on:
            return None
        size = w if V.swipe_axis(self.swipe_orient)[0] == "x" else h
        pos = self.swipe_pos if self.swipe_pos is not None else size / 2.0
        return self.swipe_orient, float(pos)

    def set_color_scale(self, scale, lut) -> None:
        """Colour range, gamma and palette used for the map (``scale`` is a ColorScale, ``lut`` its 256 x 3 table)."""
        self.scale, self.lut = scale, lut

    def overview_kwargs(self, w: int, h: int) -> dict:
        return dict(mode=self.mode, opacity=self.opacity, raise_selected=self.raise_selected, swipe=self.swipe_tuple(w, h),
                    scale=self.scale, lut=self.lut, bg=self.bg)

    # -- nav editing in the main view -------------------------------------------------------
    @property
    def editing(self) -> bool:
        return self.state is not None

    def begin_edit(self, ln: "V.LineData") -> "NavEditorState":
        self.state = NavEditorState(ln, ln.edits)
        self.original = ln
        return self.state

    def rebuild(self) -> "V.LineData":
        """Re-render the edited line from its cache; returns the new LineData."""
        st = self.state
        st.line = V.rebuild_line(st.line, st.edits)
        st.changed = False
        return st.line

    def save(self) -> str:
        """Write (or remove) the sidecar file; returns its path."""
        st = self.state
        side = navedit.sidecar_path(st.line.path)
        if st.edits.is_empty:
            if os.path.exists(side):
                os.remove(side)
            st.line.edits = None
        else:
            st.edits.save(side)
            st.line.edits = st.edits.copy()
        st.mark_saved()
        return side

    def end_edit(self, keep: bool) -> "V.LineData":
        """Leave edit mode. ``keep`` False restores the line as it was when editing began (edits not saved are dropped)."""
        ln = self.state.line if keep else self.original
        self.state = self.original = None
        self._kind = None
        return ln

    # -- drawing ----------------------------------------------------------------------------
    def render(self, lines: Sequence["V.LineData"], selected: Optional[int], w: int, h: int, *, tracks: bool = True,
               labels: bool = True, grid: bool = False, raw: Sequence["V.RawTrack"] = (), swath: bool = False):
        ov = self.overview_kwargs(w, h)
        ov["raw_tracks"] = raw
        ov["swath"] = swath
        if self.state is not None:
            return self.state.render(lines, self.view, w, h, grid=grid, tracks=tracks, labels=False, **ov)
        return V.render_overview(lines, self.view, w, h, selected=selected, tracks=tracks, labels=labels, grid=grid, **ov)

    # -- mouse ------------------------------------------------------------------------------
    def _near_divider(self, x: float, y: float, w: int, h: int) -> bool:
        sw = self.swipe_tuple(w, h)
        if sw is None:
            return False
        return abs((x if V.swipe_axis(sw[0])[0] == "x" else y) - sw[1]) <= self.GRAB_PX

    def _set_divider(self, x: float, y: float, w: int, h: int) -> None:
        horiz = V.swipe_axis(self.swipe_orient)[0] == "x"
        self.swipe_pos = float(min(max(x if horiz else y, 0), w if horiz else h))

    def _auto_side(self, dx: float, dy: float) -> None:
        """Automatic swipe: the edge the swipe comes from is the one the pointer is moving away from (drag right = from the left edge,
        drag up = from the bottom edge, ...). The movement is a leaky sum of the last few steps, so a still pointer keeps the side, a
        little jitter does not flip it and a reversal of a few pixels does."""
        ax, ay = self._acc
        ax, ay = ax * 0.75 + dx, ay * 0.75 + dy
        self._acc = (ax, ay)
        if max(abs(ax), abs(ay)) < self.AUTO_PX:
            return
        if abs(ax) >= 1.5 * abs(ay):
            self.swipe_orient = "l" if ax > 0 else "r"
        elif abs(ay) >= 1.5 * abs(ax):
            self.swipe_orient = "t" if ay > 0 else "b"

    def press(self, x: float, y: float, w: int, h: int, *, pan: bool = False) -> str:
        """Left button down. Returns what a drag will do: ``"vertex"``, ``"swipe"`` or ``"pan"``."""
        self._press_xy = self._last = (x, y)
        self._moved = False
        self._acc = (0.0, 0.0)
        if pan:
            self._kind = "pan"
        elif self.state is not None and self.state.press(self.view, w, h, x, y):
            self._kind = "vertex"
        elif self.swipe_on and (self.state is None or self._near_divider(x, y, w, h)):
            self._kind = "swipe"
            self._set_divider(x, y, w, h)
        else:
            self._kind = "pan"
        return self._kind

    def drag(self, x: float, y: float, w: int, h: int) -> Optional[str]:
        """Left button moved. Returns the kind of change made (for live re-render), or None."""
        if self._kind is None:
            return None
        if abs(x - self._press_xy[0]) + abs(y - self._press_xy[1]) > 4:
            self._moved = True
        out = None
        if self._kind == "vertex":
            self.state.drag(self.view, w, h, x, y)
            out = "vertex"
        elif self._kind == "swipe":
            if self.swipe_auto:
                self._auto_side(x - self._last[0], y - self._last[1])
            self._set_divider(x, y, w, h)
            out = "swipe"
        elif self._moved:
            self.view.pan(x - self._last[0], y - self._last[1])
            out = "pan"
        self._last = (x, y)
        return out

    def release(self, x: float, y: float, w: int, h: int) -> str:
        """Left button up. Returns ``"vertex"`` (a re-render is due), ``"edit"`` (an editing click was handled),
        ``"click"`` (a plain click: select a line), or ``"none"``."""
        kind, self._kind = self._kind, None
        if kind == "vertex":
            return "vertex" if self.state.release() else "none"
        if kind in ("swipe", None) or self._moved:
            return "none"
        if self.state is not None:
            self.state.click(self.view, w, h, x, y)
            return "edit"
        return "click"

    def right_click(self, x: float, y: float, w: int, h: int) -> str:
        """Right button: in edit mode deletes the vertex under the pointer (``"vertex"``); otherwise ``"popup"``."""
        if self.state is not None:
            v = self.state.hit_vertex(self.view, w, h, x, y)
            if v is not None:
                self.state.delete_vertex(*v)
                return "vertex"
        return "popup"

    def wheel(self, x: float, y: float, w: int, h: int, direction: int) -> None:
        self.view.zoom_at(x, y, 1.25 if direction > 0 else 0.8, w, h)
