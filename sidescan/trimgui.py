"""Tk side of trim / split: the dialog on the selected line. The logic is in :mod:`sidescan.trim` (tested without a display)."""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np

from . import trim as TR


class TrimController:
    def __init__(self, app):
        self.app = app

    # -- actions (no widgets) -------------------------------------------------------------------
    def span(self, path: str) -> TR.LineSpan:
        return TR.scan_span(path)

    def view_range(self, path: str) -> Optional[Tuple[int, int]]:
        """First and last ping on screen in the open waterfall of ``path`` (None if there is none)."""
        for w in reversed(getattr(self.app, "windows", [])):
            wd = getattr(w, "wd", None)
            if getattr(w, "path", None) != path or wd is None or getattr(w, "raw_mode", False):
                continue
            try:
                w_, h_ = w._size()
                from . import viewer as V

                r0 = max(0.0, float(w.view.row0))
                r1 = min(float(wd.n_pings - 1), r0 + (h_ - V.MARGIN_TOP) * w.view.ppr)
            except Exception:  # noqa: BLE001  (window gone)
                continue
            pn = np.asarray(wd.ping_number)
            return int(pn[int(round(r0))]), int(pn[int(round(r1))])
        return None

    def apply(self, path: str, first: str, last: str, remove_between: bool = False) -> str:
        """Keep ``first..last`` (pings or HH:MM:SS), or with ``remove_between`` cut that stretch out of the line. Saves the sidecar
        and queues the line for processing again. Returns the message for the log."""
        span = self.span(path)
        a, b = TR.parse_range(f"{first}-{last}", span)
        ts = TR.load_for(path) or TR.TrimSet()
        if remove_between:
            ts.cut(a, b, (span.first, span.last))
        else:
            if a > span.last or b < span.first:
                raise TR.TrimError(f"no ping of the line is left: it runs from {span.first} to {span.last}")
            ts = TR.TrimSet([(max(a, span.first), min(b, span.last))])
        TR.save_for(path, ts)
        self._changed(path)
        return f"{os.path.basename(path)}: {ts.describe()} ({int(ts.mask(span.pings).sum())} of {span.n_pings} pings)"

    def remove(self, path: str) -> str:
        had = TR.clear(path)
        if had:
            self._changed(path)
        return f"{os.path.basename(path)}: " + ("trim removed, whole line again" if had else "there was no trim")

    def split(self, path: str, text: str, out_dir: Optional[str] = None) -> List[str]:
        span = self.span(path)
        cuts = [TR.parse_cut(t, span) for t in text.replace(",", " ").split()]
        if not cuts:
            raise TR.TrimError("give at least one ping number or time to cut at")
        outs = TR.split_file(path, cuts, out_dir=out_dir)
        self.app._log(f"{os.path.basename(path)}: split into {len(outs)} file(s): " + ", ".join(os.path.basename(o) for o in outs))
        self.app.import_paths(outs)
        return outs

    def join(self, paths: List[str], out: Optional[str] = None, overwrite: bool = False) -> "TR.JoinReport":
        """Join the parts into one file and add it to the list (the parts stay where they are)."""
        rep = TR.join_files(paths, out, overwrite=overwrite)
        self.app._log(rep.describe())
        self.app.import_paths([rep.out])
        return rep

    def join_dialog(self) -> None:
        """Process > Join ticked lines: the ticked files (or the parts found by name next to the selected one) become one file."""
        a = self.app
        from tkinter import filedialog

        files = [p for p in a._ticked() if a.kind.get(p) == "file"]
        if len(files) < 2 and a.selected:
            sel = a.selected
            folder = os.path.dirname(sel)
            near = [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if n.lower().endswith((".jsf", ".xtf"))]
            files = next((g for g in TR.group_parts(near) if sel in g), files)
        if len(files) < 2:
            a._log("Tick the parts of the line (two or more files), or select one part whose other parts are in the same folder.")
            return
        try:
            out = filedialog.asksaveasfilename(parent=a.root, title="Join %d files into" % len(files), initialfile=os.path.basename(TR.joined_name(files)),
                                               initialdir=os.path.dirname(files[0]), defaultextension=os.path.splitext(files[0])[1])
        except Exception:  # noqa: BLE001
            out = ""
        if not out:
            return
        try:
            self.join(files, out, overwrite=True)  # the save dialog already asked about replacing
        except (TR.TrimError, ValueError, OSError) as e:
            a._log(f"Cannot join: {e}")

    def _changed(self, path: str) -> None:
        a = self.app
        a._scan([path])  # the raw overview follows the trim
        if path in a.results:
            a.process_paths([path])
        if any(getattr(w, "path", None) == path for w in getattr(a, "windows", [])):
            a._log(f"{os.path.basename(path)}: close and reopen its waterfall / bottom track windows to see the trimmed line.")

    # -- dialog -------------------------------------------------------------------------------------
    def dialog(self) -> None:
        a = self.app
        path = a.selected
        if not path or a.kind.get(path) != "file":
            a._log("Select a line first.")
            return
        tk, ttk = a.tk, a.ttk
        try:
            span = self.span(path)
        except TR.TrimError as e:
            a._log(f"Cannot read {os.path.basename(path)}: {e}")
            return
        ts = TR.load_for(path)
        a_, b_ = (ts.keep[0][0], ts.keep[-1][1]) if ts else (span.first, span.last)
        dlg = tk.Toplevel(a.root)
        dlg.title("Trim / split - " + os.path.basename(path))
        dlg.transient(a.root)
        f = ttk.Frame(dlg, padding=12)
        f.pack(fill="both", expand=True)
        from .trim import LineSpan  # noqa: F401  (documentation of the type)

        t_txt = "" if not np.isfinite(span.t0) else f"  ({_hms(span.t0)} - {_hms(span.t1)} UTC)"
        ttk.Label(f, justify="left", text=f"Line: pings {span.first} - {span.last}, {span.n_pings} pings{t_txt}\nNow: "
                  + (ts.describe() if ts else "no trim (whole line)")).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        first, last = tk.StringVar(value=str(a_)), tk.StringVar(value=str(b_))
        ttk.Label(f, text="From (ping or HH:MM:SS)").grid(row=1, column=0, sticky="w")
        ttk.Entry(f, textvariable=first, width=14).grid(row=1, column=1, padx=6)
        ttk.Label(f, text="to").grid(row=1, column=2)
        ttk.Entry(f, textvariable=last, width=14).grid(row=1, column=3, padx=6)
        msg = tk.StringVar(value="")

        def from_view():
            r = self.view_range(path)
            if r is None:
                msg.set("Open the line's waterfall first, then use its view.")
                return
            first.set(str(r[0]))
            last.set(str(r[1]))
            msg.set("")

        def run(fn):
            try:
                text = fn()
            except (TR.TrimError, ValueError) as e:
                msg.set(str(e))
                return
            a._log(text if isinstance(text, str) else "")
            dlg.destroy()

        btn = ttk.Frame(f)
        btn.grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))
        ttk.Button(btn, text="Use waterfall view", command=from_view).pack(side="left", padx=2)
        ttk.Button(btn, text="Keep this range", command=lambda: run(lambda: self.apply(path, first.get(), last.get()))).pack(side="left", padx=2)
        ttk.Button(btn, text="Cut this range out", command=lambda: run(lambda: self.apply(path, first.get(), last.get(), True))).pack(side="left", padx=2)
        ttk.Button(btn, text="Remove trim", command=lambda: run(lambda: self.remove(path))).pack(side="left", padx=2)
        ttk.Separator(f).grid(row=3, column=0, columnspan=4, sticky="ew", pady=10)
        cuts = tk.StringVar(value="")
        ttk.Label(f, text="Split: cut before").grid(row=4, column=0, sticky="w")
        ttk.Entry(f, textvariable=cuts, width=40).grid(row=4, column=1, columnspan=3, padx=6, sticky="w")
        ttk.Label(f, foreground="#555", wraplength=460, justify="left",
                  text="Pings or times, separated by spaces. Writes <name>_part1, _part2, ... beside the file (the original stays) and adds them to the list. "
                       "Trimming only hides pings and can be undone; splitting writes new files.").grid(row=5, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Button(f, text="Split into files", command=lambda: run(lambda: f"{len(self.split(path, cuts.get()))} part(s) added")).grid(row=6, column=0, sticky="w", pady=(6, 0))
        ttk.Label(f, textvariable=msg, foreground="#b00", wraplength=460, justify="left").grid(row=7, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Button(f, text="Close", command=dlg.destroy).grid(row=8, column=3, sticky="e", pady=(8, 0))


def _hms(t: float) -> str:
    import datetime as _dt

    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%H:%M:%S")
