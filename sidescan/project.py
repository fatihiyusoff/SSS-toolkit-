"""Project folder: the recordings of a survey converted once, with everything derived from them kept beside them.

::

    <project>/project.json        which source file each container came from (name, size, time, SHA-256)
    <project>/data/<line>.ssd     lossless compressed copy of each imported JSF/XTF file (see :mod:`sidescan.store`)
    <project>/data/<line>.ssd.bottom.json, .navedit.json    bottom track and nav edits of that line
    <project>/cache/              processed waterfalls and lines (:mod:`sidescan.cache`), safe to delete

The original recording is never changed or moved: it can be kept, archived or deleted afterwards, because the container
restores it bit for bit (``sidescan restore``). Without a project the program only links the original files and keeps
the sidecars beside them.
"""
import json
import os
import time
from typing import Callable, Dict, List, Optional

from . import cache as _cache
from . import store

FILE = "project.json"
Progress = Optional[Callable[[str], None]]


class Project:
    def __init__(self, folder: str):
        self.folder = os.path.abspath(folder)
        self.data_dir = os.path.join(self.folder, "data")
        self.cache_dir = os.path.join(self.folder, "cache")
        self.meta: Dict[str, object] = {"version": 1, "created": time.time(), "sources": {}}

    # -- open / create -----------------------------------------------------------------------
    @classmethod
    def open(cls, folder: str, create: bool = True) -> "Project":
        p = cls(folder)
        meta_path = os.path.join(p.folder, FILE)
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                p.meta = json.load(f)
            p.meta.setdefault("sources", {})
        elif not create:
            raise FileNotFoundError(f"{folder} is not a project folder (no {FILE})")
        os.makedirs(p.data_dir, exist_ok=True)
        os.makedirs(p.cache_dir, exist_ok=True)
        p.save()
        return p

    def save(self) -> None:
        tmp = os.path.join(self.folder, FILE + ".tmp")
        with open(tmp, "w") as f:
            json.dump(self.meta, f, indent=1)
        os.replace(tmp, os.path.join(self.folder, FILE))

    @property
    def name(self) -> str:
        return os.path.basename(self.folder)

    def cache(self) -> "_cache.DiskCache":
        return _cache.DiskCache(self.cache_dir)

    def containers(self) -> List[str]:
        """Every container of the project, by name."""
        if not os.path.isdir(self.data_dir):
            return []
        return [os.path.join(self.data_dir, n) for n in sorted(os.listdir(self.data_dir), key=str.lower) if n.endswith(store.EXT)]

    # -- import --------------------------------------------------------------------------------
    def _target(self, src: str) -> str:
        """Container path for a source file: its name, plus a number if another source already uses that name."""
        base = os.path.splitext(os.path.basename(src))[0]
        srcs: Dict[str, dict] = self.meta["sources"]  # type: ignore[assignment]
        n = 0
        while True:
            name = base + (f"_{n}" if n else "") + store.EXT
            rec = srcs.get(name)
            if rec is None and not os.path.exists(os.path.join(self.data_dir, name)):
                return os.path.join(self.data_dir, name)
            if rec is not None and rec.get("path") == os.path.abspath(src):
                return os.path.join(self.data_dir, name)
            n += 1

    def ingest(self, src: str, progress: Progress = None, level: int = store.LEVEL) -> str:
        """Convert a JSF/XTF file into the project and return the container's path. A file that was converted before and has
        not changed is not converted again; a file that already is a container of this project is returned as it is."""
        src = os.path.abspath(src)
        if os.path.dirname(src) == self.data_dir and src.endswith(store.EXT):
            return src
        if store.is_container(src):  # a container from elsewhere: copy it in (it is already converted)
            import shutil

            dst = self._target(src)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
            return dst
        dst = self._target(src)
        srcs: Dict[str, dict] = self.meta["sources"]  # type: ignore[assignment]
        rec = srcs.get(os.path.basename(dst))
        st = os.stat(src)
        if rec and os.path.exists(dst) and rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns:
            return dst
        r = store.convert(src, dst, level=level, verify=True, progress=progress)
        srcs[os.path.basename(dst)] = {
            "path": src, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": r["sha256"],
            "stored_bytes": r["stored_bytes"], "converted": time.time(),
        }
        self.save()
        return dst

    def source_of(self, container: str) -> Optional[str]:
        rec = self.meta["sources"].get(os.path.basename(container))  # type: ignore[union-attr]
        return rec.get("path") if rec else None

    def usage(self) -> Dict[str, int]:
        data = sum(os.path.getsize(c) for c in self.containers())
        return {"containers": len(self.containers()), "data_bytes": data, "cache_bytes": self.cache().size()}
