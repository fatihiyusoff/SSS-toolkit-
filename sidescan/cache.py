"""Disk cache of processed results, so a file is processed once and then opens at once.

Reading a 500 MB JSF takes about a second; what takes long is the processing (bottom pick, gain, destripe,
slant-range correction, image). The cache keeps the *result* of that work: the waterfall image of a file for each view
(slant / ground range) and the processed line of the map. An entry is found again only when everything that decides
the result is the same: the source file (size and modification time), the processing settings, the bottom track and
nav-edit files beside it, and the version of the processing code (:data:`VERSION`). Anything else is a miss and the
file is processed again, so a cache can make things faster but never different.

Entries are plain ``.npy`` arrays plus a small JSON (a pickle for a processed line), written to a temporary folder and
renamed, so an interrupted run leaves no half-written entry. The waterfall picture is read back memory-mapped: opening
a cached waterfall touches only the part on screen. The oldest entries are removed when the cache grows past its limit.
"""
import dataclasses
import hashlib
import json
import os
import pickle
import threading
import shutil
import time
from typing import Optional

import numpy as np

VERSION = 9  # bump when a change in the processing changes its output
DEFAULT_LIMIT_BYTES = 6 * 10 ** 9

# settings that do not change a waterfall picture (they only matter for the navigation / the mosaic)
_NOT_IN_WATERFALL = ("overview_px", "position_source", "nav_file", "nav_offset", "nav_columns", "nav_crs", "nav_method", "nav_window", "usbl_sigma", "nav_accel", "use_nav_edits", "heading_constraint",
                     "heading_source", "heading_mode", "heading_offset", "heading_smooth", "offset_fwd", "offset_stbd", "latency", "layback", "pitch", "fast_preview")

_ARRAYS = ("img", "range_m", "ping_number", "time", "lat", "lon", "heading", "altitude", "kp", "bottom_port", "bottom_stbd")
_SCALARS = ("name", "stream", "range_type", "spacing_m", "bin_m", "streams", "db_lo", "db_hi")


def _stat_sig(path: str) -> str:
    try:
        st = os.stat(path)
    except OSError:
        return "missing"
    return f"{st.st_size}:{st.st_mtime_ns}"


def file_signature(path: str) -> str:
    """Identity of a source file and of the sidecar files that change how it is processed."""
    ab = os.path.abspath(path)
    parts = [os.path.basename(ab), _stat_sig(ab)]
    for ext in (".bottom.json", ".navedit.json", ".navsmooth.json", ".trim.json"):
        side = ab + ext
        if os.path.exists(side):
            with open(side, "rb") as f:
                parts.append(ext + hashlib.sha1(f.read()).hexdigest())
    return "|".join(parts)


def settings_signature(st, *, waterfall: bool) -> str:
    d = dataclasses.asdict(st)
    if not waterfall and d.get("position_source") == "file" and d.get("nav_file"):  # editing the navigation file must not hit the cache
        from .navfile import split_paths

        d["nav_file_sig"] = [os.path.abspath(p) + ":" + _stat_sig(p) for p in split_paths(d["nav_file"])]
    if waterfall:
        for k in _NOT_IN_WATERFALL:
            d.pop(k, None)
    return json.dumps(d, sort_keys=True, default=repr)


def make_key(kind: str, path: str, st, *extra, waterfall: bool = True) -> str:
    raw = json.dumps([kind, VERSION, file_signature(path), settings_signature(st, waterfall=waterfall), [repr(e) for e in extra]])
    return kind + "-" + hashlib.sha1(raw.encode()).hexdigest()[:24]


class DiskCache:
    def __init__(self, folder: str, limit_bytes: int = DEFAULT_LIMIT_BYTES):
        self.folder = folder
        self.limit = int(limit_bytes)
        self.hits = 0
        self.misses = 0
        os.makedirs(folder, exist_ok=True)

    def _dir(self, key: str) -> str:
        return os.path.join(self.folder, key)

    def has(self, key: str) -> bool:
        return os.path.exists(os.path.join(self._dir(key), "done"))

    def _touch(self, key: str) -> None:
        try:
            os.utime(os.path.join(self._dir(key), "done"), None)
        except OSError:
            pass

    def _commit(self, key: str, tmp: str) -> None:
        with open(os.path.join(tmp, "done"), "w") as f:
            f.write(str(time.time()))
        dst = self._dir(key)
        if os.path.isdir(dst):
            shutil.rmtree(dst, ignore_errors=True)
        os.rename(tmp, dst)
        self.prune(keep=key)

    def _tmp(self, key: str) -> str:
        # unique per thread as well as process: two threads storing the same key at once must not share a temporary folder
        tmp = self._dir(key) + f".tmp{os.getpid()}-{threading.get_ident()}"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        return tmp

    # -- waterfalls ------------------------------------------------------------------------
    def get_waterfall(self, key: str):
        from .viewer import WaterfallData

        if not self.has(key):
            self.misses += 1
            return None
        d = self._dir(key)
        try:
            with open(os.path.join(d, "meta.json")) as f:
                meta = json.load(f)
            arrays = {}
            for name in _ARRAYS:
                p = os.path.join(d, name + ".npy")
                arrays[name] = np.load(p, mmap_mode="r" if name == "img" else None) if os.path.exists(p) else None
            wd = WaterfallData(**{k: meta[k] for k in _SCALARS}, **arrays)
        except (OSError, ValueError, KeyError):
            self.misses += 1
            return None
        self.hits += 1
        self._touch(key)
        return wd

    def put_waterfall(self, key: str, wd) -> None:
        tmp = self._tmp(key)
        try:
            for name in _ARRAYS:
                a = getattr(wd, name)
                if a is not None:
                    np.save(os.path.join(tmp, name + ".npy"), np.ascontiguousarray(a), allow_pickle=False)
            with open(os.path.join(tmp, "meta.json"), "w") as f:
                json.dump({k: getattr(wd, k) for k in _SCALARS}, f)
            self._commit(key, tmp)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)  # a full disk must never break processing

    # -- any picklable result (a processed line) -------------------------------------------
    def get_object(self, key: str):
        if not self.has(key):
            self.misses += 1
            return None
        try:
            with open(os.path.join(self._dir(key), "obj.pkl"), "rb") as f:
                obj = pickle.load(f)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ImportError):
            self.misses += 1
            return None
        self.hits += 1
        self._touch(key)
        return obj

    def put_object(self, key: str, obj) -> None:
        tmp = self._tmp(key)
        try:
            with open(os.path.join(tmp, "obj.pkl"), "wb") as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            self._commit(key, tmp)
        except (OSError, pickle.PickleError):
            shutil.rmtree(tmp, ignore_errors=True)

    # -- housekeeping ----------------------------------------------------------------------
    def entries(self):
        out = []
        for n in os.listdir(self.folder):
            d = os.path.join(self.folder, n)
            done = os.path.join(d, "done")
            if os.path.isfile(done):
                size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
                out.append((os.path.getmtime(done), n, size))
        return sorted(out)

    def size(self) -> int:
        return sum(e[2] for e in self.entries())

    def prune(self, keep: Optional[str] = None) -> int:
        """Remove the least recently used entries until the cache fits its limit. Returns how many were removed."""
        ents = self.entries()
        total = sum(e[2] for e in ents)
        n = 0
        for _t, name, size in ents:
            if total <= self.limit:
                break
            if name == keep:
                continue
            shutil.rmtree(self._dir(name), ignore_errors=True)
            total -= size
            n += 1
        return n

    def clear(self) -> None:
        for n in os.listdir(self.folder):
            shutil.rmtree(os.path.join(self.folder, n), ignore_errors=True)


_default: Optional[DiskCache] = None


def set_default(c: Optional[DiskCache]) -> None:
    """The cache used by :func:`sidescan.viewer.load_waterfall` and ``process_line`` (None = no caching)."""
    global _default
    _default = c


def default() -> Optional[DiskCache]:
    return _default
