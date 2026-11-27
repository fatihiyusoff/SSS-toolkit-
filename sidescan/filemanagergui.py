"""Tk side of the File Manager window (File > File Manager…): a table of every loaded file and, for the one picked, what it is and
how it was processed. The content is made by :mod:`sidescan.filemanager` (tested without a display)."""
from __future__ import annotations

import os
from typing import Dict, Optional

from . import filemanager as FM


class FileManagerController:
    def __init__(self, app) -> None:
        self.app = app
        self.win = None
        self.tree = None
        self.det = None
        self.hint = None
        self._recs: Dict[str, FM.FileRecord] = {}
        self._pending = False

    # ------------------------------------------------------------------ window
    def open(self) -> None:
        tk, ttk = self.app.tk, self.app.ttk
        if self.win is not None:
            try:
                self.win.lift()
                self.refresh()
                return
            except Exception:  # noqa: BLE001  (closed)
                self.win = None
        top = self.win = tk.Toplevel(self.app.root)
        top.title("File Manager")
        top.geometry("1240x680")
        top.protocol("WM_DELETE_WINDOW", self.close)
        pw = ttk.PanedWindow(top, orient="vertical")
        pw.pack(fill="both", expand=True, padx=6, pady=(6, 0))
        upper = ttk.Frame(pw)
        lower = ttk.Frame(pw)
        pw.add(upper, weight=3)
        pw.add(lower, weight=2)
        cols = tuple(k for k, _, _ in FM.COLUMNS)
        self.tree = ttk.Treeview(upper, columns=cols, show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="File")
        self.tree.column("#0", width=260, stretch=False)
        for k, text, wd in FM.COLUMNS:
            self.tree.heading(k, text=text)
            self.tree.column(k, width=wd, stretch=(k == "diff"), anchor="e" if k in ("pings", "size", "pixel") else "w")
        sb = ttk.Scrollbar(upper, orient="vertical", command=self.tree.yview)
        sbx = ttk.Scrollbar(upper, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sb.set, xscrollcommand=sbx.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        sbx.grid(row=1, column=0, sticky="ew")
        upper.rowconfigure(0, weight=1)
        upper.columnconfigure(0, weight=1)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._picked())
        self.tree.bind("<Double-1>", lambda e: self.show_on_map())
        self.det = ttk.Treeview(lower, columns=("value",), show="tree headings", selectmode="browse")
        self.det.heading("#0", text="Detail")
        self.det.heading("value", text="Value")
        self.det.column("#0", width=300, stretch=False)
        self.det.column("value", width=800, stretch=True)
        sb2 = ttk.Scrollbar(lower, orient="vertical", command=self.det.yview)
        self.det.configure(yscrollcommand=sb2.set)
        self.det.grid(row=0, column=0, sticky="nsew")
        sb2.grid(row=0, column=1, sticky="ns")
        lower.rowconfigure(0, weight=1)
        lower.columnconfigure(0, weight=1)
        bar = ttk.Frame(top)
        bar.pack(fill="x", padx=6, pady=(4, 2))
        for text, cmd in (("Show on map", self.show_on_map), ("Use these settings in the panel", self.use_settings),
                          ("Process again with these settings", self.process_with_these), ("Process again with the panel settings", self.process_with_panel),
                          ("Open folder", self.open_folder), ("Remove from the list", self.remove)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=2)
        ttk.Button(bar, text="Export table (CSV)…", command=self.export_csv).pack(side="right", padx=2)
        self.hint = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.hint, foreground="#888", wraplength=1180).pack(fill="x", padx=8, pady=(0, 6))
        self.refresh()

    def close(self) -> None:
        if self.win is not None:
            try:
                self.win.destroy()
            except Exception:  # noqa: BLE001
                pass
        self.win = self.tree = self.det = None

    # ------------------------------------------------------------------ content
    def _current(self) -> Optional[dict]:
        st = self.app._settings(quiet=True)
        return FM.settings_dict(st) if st is not None else None

    def records(self):
        a = self.app
        return FM.build_records(a.paths, results=a.results, raws=a.raws, state=a.state, status_text=a.status_text, checked=a.checked)

    def refresh_soon(self) -> None:
        """Called whenever a file's state changes; the table is redrawn once, when the window is idle."""
        if self.win is None or self._pending:
            return
        self._pending = True
        self.app.root.after_idle(self._refresh_now)

    def _refresh_now(self) -> None:
        self._pending = False
        if self.win is not None:
            self.refresh()

    def refresh(self) -> None:
        if self.win is None or self.tree is None:
            return
        try:
            keep = self.tree.selection()
            cur = self._current()
            recs = self.records()
            self._recs = {r.path: r for r in recs}
            self.tree.delete(*self.tree.get_children())
            for r in recs:
                row = FM.table_row(r, cur)
                self.tree.insert("", "end", iid=r.path, text=r.name, values=tuple(row[k] for k, _, _ in FM.COLUMNS))
            want = self.app.selected if self.app.selected in self._recs else (keep[0] if keep and keep[0] in self._recs else None)
            if want:
                self.tree.selection_set(want)
                self.tree.see(want)
            self._picked()
        except Exception:  # noqa: BLE001  (window closed while refreshing)
            self.win = self.tree = self.det = None

    def _path(self) -> Optional[str]:
        sel = self.tree.selection() if self.tree is not None else ()
        return sel[0] if sel and sel[0] in self._recs else None

    def _picked(self) -> None:
        if self.det is None:
            return
        self.det.delete(*self.det.get_children())
        p = self._path()
        if p is None:
            return
        rec = self._recs[p]
        for i, (title, rows) in enumerate(FM.details(rec)):
            node = self.det.insert("", "end", iid=f"s{i}", text=title, open=True)
            for j, (k, v) in enumerate(rows):
                self.det.insert(node, "end", iid=f"s{i}r{j}", text=k, values=(v,))
        if rec.line is not None and rec.settings is None:
            self.hint.set("This line was processed by an older version, so its settings were not recorded. Process it again to record them.")
        else:
            self.hint.set("")

    # ------------------------------------------------------------------ actions
    def show_on_map(self) -> None:
        p = self._path()
        if p:
            self.app._select(p)
            if p in self.app.results:
                self.app.zoom_selected()

    def _stored(self):
        p = self._path()
        if not p:
            return None, None
        st = FM.settings_from_dict(self._recs[p].settings)
        if st is None:
            self.hint.set("No settings were recorded for this file (it is raw, or was processed by an older version).")
        return p, st

    def use_settings(self) -> bool:
        p, st = self._stored()
        if st is None:
            return False
        self.app.apply_settings_strings(FM.settings_to_strings(st))
        self.hint.set(f"The settings panel now holds the settings of {os.path.basename(p)}.")
        self.refresh_soon()
        return True

    def process_with_these(self) -> None:
        p, st = self._stored()
        if st is not None and self.use_settings():
            self.app.process_paths([p])

    def process_with_panel(self) -> None:
        p = self._path()
        if p:
            self.app.process_paths([p])

    def open_folder(self) -> None:
        p = self._path()
        if p:
            self.app.open_folder_of(os.path.dirname(p))

    def remove(self) -> None:
        p = self._path()
        if p:
            self.app.remove_paths([p])
            self.refresh_soon()

    def export_csv(self) -> None:
        from tkinter import filedialog

        f = filedialog.asksaveasfilename(parent=self.win, title="Export the file table", defaultextension=".csv",
                                         filetypes=[("CSV", "*.csv")], initialfile="file_manager.csv")
        if not f:
            return
        try:
            with open(f, "w", encoding="utf-8-sig", newline="") as fh:
                fh.write(FM.table_csv(self.records(), self._current()))
            self.hint.set(f"Table written to {f}")
        except OSError as e:
            self.hint.set(f"Could not write the file: {e}")
