"""Project data container (``.ssd``): a lossless, compressed copy of a JSF or XTF file.

SonarWiz converts a recording into its own file once and works on that. This is the same idea, with one difference that
matters for survey data: nothing is converted. The container holds *every byte* of the original, compressed, so the
original file can be written back bit for bit (:func:`restore`) and a SHA-256 of the original is kept in the container and
checked after every conversion.

What size to expect: sonar samples are noise, so lossless compression is modest. On a real 500 MB JSF line it is about
1.8 x (see ``README``). A much smaller file needs a *lossy* format, which would no longer be the original data.

Layout::

    8 bytes   magic  b"SSTKSTO1"
    8 bytes   offset of the index (little endian)      8 bytes   length of the index
    chunks    zlib streams, one after the other
    index     zlib-compressed JSON: source name, size, SHA-256, format and the table of chunks

A chunk is a run of whole JSF messages (about 4 MB, or one big message). In a sonar message (type 80) the two bytes of
every sample are stored as two planes (all low bytes, then all high bytes), which compresses about 12 % better; the
headers stay where they are. Anything that is not a clean run of JSF messages (an XTF file, garbage between messages)
is stored as plain zlib chunks. Chunks are decoded on demand, so :class:`StoredFile` can be read like the original file
(``read`` / ``seek`` / ``tell`` at the original offsets); the JSF and XTF readers open a container transparently.
"""
import bisect
import hashlib
import json
import mmap
import os
import struct
import time
import zlib
from typing import Callable, Dict, List, Optional

import numpy as np

MAGIC = b"SSTKSTO1"
EXT = ".ssd"
CHUNK_BYTES = 4 * 1024 * 1024
LEVEL = 3
_HEAD = struct.Struct("<8sQQ")  # magic, index offset, index length
_MSG = struct.Struct("<HBBHBBBBHi")  # the 16-byte JSF message header
_MARKER = 0x1601
_MAX_MESSAGE = 64 * 1024 * 1024
_SONAR = 80
_SONAR_HDR = 240

PLAIN, JSF = 0, 1  # chunk modes

Progress = Optional[Callable[[str], None]]


def is_container(path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(8) == MAGIC
    except (OSError, TypeError):
        return False


def _kind(head: bytes) -> str:
    if head[:2] == b"\x01\x16":
        return "jsf"
    if head[:1] == b"\x7b":
        return "xtf"
    return "raw"


# ---- encoding -------------------------------------------------------------------------------
def _plan(mm, n: int, chunk_bytes: int) -> List[tuple]:
    """Cut the file into ``(start, end, mode)`` runs: whole JSF messages (about ``chunk_bytes`` each) and, where the framing is
    broken, plain bytes up to the next marker."""
    plan: List[tuple] = []
    pos = 0
    start = 0  # start of the open run of good messages
    while pos < n:
        ok = False
        if pos + 16 <= n:
            marker, _v, _s, _t, _c, _sub, _ch, _q, _r, size = _MSG.unpack_from(mm, pos)
            ok = marker == _MARKER and 0 <= size <= _MAX_MESSAGE and pos + 16 + size <= n
        if ok:
            pos += 16 + size
            if pos - start >= chunk_bytes:
                plan.append((start, pos, JSF))
                start = pos
            continue
        if pos > start:
            plan.append((start, pos, JSF))
        nxt = mm.find(b"\x01\x16", pos + 1)
        end = n if nxt < 0 else nxt
        plan.append((pos, end, PLAIN))  # lost sync: these bytes are kept as they are
        pos = start = end
    if pos > start:
        plan.append((start, pos, JSF))
    return plan


def _split_plain(plan: List[tuple], chunk_bytes: int) -> List[tuple]:
    out = []
    for a, b, mode in plan:
        if mode == PLAIN and b - a > chunk_bytes:
            out.extend((s, min(s + chunk_bytes, b), PLAIN) for s in range(a, b, chunk_bytes))
        else:
            out.append((a, b, mode))
    return out


def _shuffle_jsf(buf: np.ndarray) -> bytes:
    """Transform a run of whole JSF messages: the samples of sonar messages go to two byte planes."""
    out = bytearray(buf.size)
    p = 0
    n = buf.size
    while p < n:
        _m, _v, _s, mtype, _c, _sub, _ch, _q, _r, size = _MSG.unpack_from(buf, p)
        out[p:p + 16] = buf[p:p + 16].tobytes()
        b0 = p + 16
        e = b0 + size
        if mtype == _SONAR and size >= _SONAR_HDR and (size - _SONAR_HDR) % 2 == 0:
            out[b0:b0 + _SONAR_HDR] = buf[b0:b0 + _SONAR_HDR].tobytes()
            s = buf[b0 + _SONAR_HDR:e]
            half = s.size // 2
            out[b0 + _SONAR_HDR:b0 + _SONAR_HDR + half] = s[0::2].tobytes()
            out[b0 + _SONAR_HDR + half:e] = s[1::2].tobytes()
        else:
            out[b0:e] = buf[b0:e].tobytes()
        p = e
    return bytes(out)


def _unshuffle_jsf(data: bytes) -> bytes:
    buf = np.frombuffer(data, np.uint8)
    out = bytearray(len(data))
    p = 0
    n = len(data)
    while p < n:
        _m, _v, _s, mtype, _c, _sub, _ch, _q, _r, size = _MSG.unpack_from(data, p)
        out[p:p + 16] = data[p:p + 16]
        b0 = p + 16
        e = b0 + size
        if mtype == _SONAR and size >= _SONAR_HDR and (size - _SONAR_HDR) % 2 == 0:
            out[b0:b0 + _SONAR_HDR] = data[b0:b0 + _SONAR_HDR]
            s0 = b0 + _SONAR_HDR
            half = (e - s0) // 2
            mid = np.empty(e - s0, np.uint8)
            mid[0::2] = buf[s0:s0 + half]
            mid[1::2] = buf[s0 + half:e]
            out[s0:e] = mid.tobytes()
        else:
            out[b0:e] = data[b0:e]
        p = e
    return bytes(out)


def convert(src: str, dst: Optional[str] = None, *, level: int = LEVEL, chunk_bytes: int = CHUNK_BYTES, verify: bool = True,
            progress: Progress = None) -> Dict[str, object]:
    """Write the container of ``src`` (a JSF or XTF file) to ``dst`` (default: ``src`` with the extension ``.ssd``).

    With ``verify`` the container is read back and its SHA-256 compared with the original's before the file is put in
    place, so a container that exists is always a bit-exact copy. Returns a dict with the sizes and the time taken."""
    if is_container(src):
        raise ValueError(f"{src} is already a container")
    dst = dst or os.path.splitext(src)[0] + EXT
    say = progress or (lambda s: None)
    t0 = time.time()
    n = os.path.getsize(src)
    tmp = dst + ".part"
    sha = hashlib.sha256()
    chunks: List[list] = []
    with open(src, "rb") as fsrc:
        head = fsrc.read(8)
        kind = _kind(head)
        if n == 0:
            raise ValueError(f"{src} is empty")
        mm = mmap.mmap(fsrc.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            plan = _split_plain(_plan(mm, n, chunk_bytes), chunk_bytes) if kind == "jsf" else \
                [(s, min(s + chunk_bytes, n), PLAIN) for s in range(0, n, chunk_bytes)]
            buf = np.frombuffer(mm, np.uint8)
            with open(tmp, "wb") as out:
                out.write(b"\0" * _HEAD.size)
                for i, (a, b, mode) in enumerate(plan):
                    raw = buf[a:b]
                    sha.update(raw)
                    payload = _shuffle_jsf(raw) if mode == JSF else raw.tobytes()
                    z = zlib.compress(payload, level)
                    chunks.append([a, out.tell(), len(z), b - a, mode])
                    out.write(z)
                    if i % 8 == 0:
                        say(f"{os.path.basename(src)}: {100.0 * b / n:.0f} %")
                index = {
                    "version": 1, "kind": kind, "name": os.path.basename(src), "size": n, "mtime": os.path.getmtime(src),
                    "sha256": sha.hexdigest(), "codec": "zlib", "level": level, "created": time.time(), "chunks": chunks,
                }
                z = zlib.compress(json.dumps(index).encode(), 6)
                ioff = out.tell()
                out.write(z)
                out.seek(0)
                out.write(_HEAD.pack(MAGIC, ioff, len(z)))
            raw = None
            del buf
        finally:
            mm.close()
    try:
        if verify:
            say(f"{os.path.basename(src)}: checking the copy…")
            with StoredFile(tmp) as sf:
                h = hashlib.sha256()
                while True:
                    blk = sf.read(8 * 1024 * 1024)
                    if not blk:
                        break
                    h.update(blk)
            if h.hexdigest() != index["sha256"]:
                raise IOError(f"verification failed for {src}: the container does not reproduce the original")
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    size = os.path.getsize(dst)
    return {"src": src, "dst": dst, "kind": kind, "original_bytes": n, "stored_bytes": size, "ratio": n / size,
            "seconds": time.time() - t0, "sha256": index["sha256"], "verified": bool(verify)}


def restore(path: str, dst: str, progress: Progress = None) -> str:
    """Write the original file back from a container (bit-exact; its SHA-256 is checked). Returns the SHA-256."""
    h = hashlib.sha256()
    tmp = dst + ".part"
    try:
        with StoredFile(path) as sf, open(tmp, "wb") as out:
            done = 0
            while True:
                blk = sf.read(8 * 1024 * 1024)
                if not blk:
                    break
                h.update(blk)
                out.write(blk)
                done += len(blk)
                if progress:
                    progress(f"{100.0 * done / max(sf.size, 1):.0f} %")
            want = sf.info["sha256"]
        if h.hexdigest() != want:
            raise IOError(f"{path}: the restored data does not match the stored SHA-256")
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return h.hexdigest()


# ---- reading ----------------------------------------------------------------------------------
class StoredFile:
    """Read-only file object over a container, at the offsets of the original file."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self._f = open(self.path, "rb")
        magic, ioff, ilen = _HEAD.unpack(self._f.read(_HEAD.size))
        if magic != MAGIC:
            self._f.close()
            raise ValueError(f"{self.path}: not a sidescan container")
        self._f.seek(ioff)
        self.info = json.loads(zlib.decompress(self._f.read(ilen)))
        self.size = int(self.info["size"])
        self._chunks = self.info["chunks"]
        self._starts = [c[0] for c in self._chunks]
        self._pos = 0
        self._cache: Dict[int, bytes] = {}

    # -- file protocol --
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, off: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self.size}[whence]
        self._pos = max(0, base + int(off))
        return self._pos

    def _chunk(self, i: int) -> bytes:
        c = self._cache.get(i)
        if c is None:
            start, off, clen, rlen, mode = self._chunks[i]
            self._f.seek(off)
            data = zlib.decompress(self._f.read(clen))
            c = _unshuffle_jsf(data) if mode == JSF else data
            if len(c) != rlen:
                raise IOError(f"{self.path}: chunk {i} is damaged")
            if len(self._cache) >= 2:  # sequential reading needs the current chunk; a back-step the previous one
                self._cache.pop(min(self._cache))
            self._cache[i] = c
        return c

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0 or self._pos + n > self.size:
            n = self.size - self._pos
        if n <= 0:
            return b""
        out = []
        pos, end = self._pos, self._pos + n
        while pos < end:
            i = bisect.bisect_right(self._starts, pos) - 1
            c = self._chunk(i)
            a = pos - self._chunks[i][0]
            b = min(len(c), a + (end - pos))
            out.append(c[a:b])
            pos += b - a
        self._pos = end
        return out[0] if len(out) == 1 else b"".join(out)

    def close(self) -> None:
        self._f.close()
        self._cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_binary(path):
    """``open(path, "rb")`` that also opens a container as the original file."""
    f = open(path, "rb")
    if f.read(8) == MAGIC:
        f.close()
        return StoredFile(path)
    f.seek(0)
    return f


def inner_format(path) -> str:
    """``"jsf"`` / ``"xtf"`` of the file stored in a container."""
    with StoredFile(path) as sf:
        return sf.info["kind"]


def describe(path) -> Dict[str, object]:
    with StoredFile(path) as sf:
        i = dict(sf.info)
    i.pop("chunks", None)
    i["stored_bytes"] = os.path.getsize(path)
    i["ratio"] = i["size"] / i["stored_bytes"]
    return i
