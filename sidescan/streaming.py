"""Reading a line without holding it in memory as 4-byte samples.

A JSF file stores a sample in 2 bytes; the pings the readers return hold them as float32, and the old path kept all of them
(both frequencies) in a list while the waterfalls were built: about twice the file size, on top of the waterfalls. Here the
file is read twice instead:

1. a **header pass** (:func:`open_source`): only the 240-byte header of every ping is read, which is quick even for a large
   file, and gives the streams, the frequencies, the positions and the range of every ping;
2. a **data pass** (:meth:`PingSource.read_stream`): only the pings of the chosen stream are read in full, and
   :func:`sidescan.processing.build_waterfalls_stream` resamples each one straight into its row of the waterfall.

The result is identical to ``build_waterfalls(list(read_pings(path)))`` (checked bit for bit in the tests); only the memory
is different.
"""
from __future__ import annotations

import os
import queue
import re
import struct
import threading
from dataclasses import dataclass, replace
from typing import Iterator, List, Optional

import numpy as np

from .model import Ping


@dataclass
class PingSource:
    """A file read as headers now and data on demand. ``heads`` are pings whose samples are a zero placeholder."""

    path: str
    heads: List[Ping]

    def read_stream(self, stream: str) -> "StreamReader":
        """The full pings of one stream, in file order, honouring the line's trim file (as the header pass did).

        The result is iterable (it yields the pings one by one, as a generator would) and, for a JSF file, also knows how to fill the
        row blocks of a :class:`sidescan.processing.WaterfallPlan` directly (:meth:`StreamReader.fill_blocks`), which is what
        ``plan.fill`` uses: the same numbers without a Python object per ping."""
        return StreamReader(self, stream)


class StreamReader:
    """The pings of one stream of a :class:`PingSource`: an iterable of :class:`Ping` (the slow, general path) that can also decode
    whole row blocks at a time (:meth:`fill_blocks`)."""

    def __init__(self, source: PingSource, stream: str):
        self.source = source
        self.stream = stream
        self._it = None

    def __iter__(self) -> Iterator[Ping]:  # (single use, like the generator this replaces)
        if self._it is None:
            self._it = self._pings()
        return self._it

    def __next__(self) -> Ping:
        return next(iter(self))

    def _pings(self) -> Iterator[Ping]:
        from . import detect_format
        from .trim import read_pings

        path, stream = self.source.path, self.stream
        m = re.fullmatch(r"sub(\d+)", stream)
        if m and detect_format(path) == "jsf":
            yield from read_pings(path, subsystems=[int(m.group(1))])  # the other frequency is not even read from disk
            return
        for p in read_pings(path):
            if p.stream == stream:
                yield p

    def fill_blocks(self, plan, chunk_rows: int):
        """``plan.fill(...)`` for a JSF stream without building a :class:`Ping` per message: the generator of ``(a, b, blocks)``, or
        None when this file / plan cannot take the fast path (the caller then goes through the pings). Same blocks, bit for bit."""
        state = _prepare(self.source, self.stream, plan)
        if state is None:
            return None
        return _fill_fast(self.source, plan, state, max(1, int(chunk_rows)))


def open_source(path: str) -> PingSource:
    """Read the headers of a file (JSF: header only; XTF: parsed and the samples dropped as they go)."""
    from . import detect_format
    from .trim import read_pings

    sig = _signature(path)
    if detect_format(path) == "jsf":
        heads = list(read_pings(path, headers_only=True))
    else:
        heads = [replace(p, samples=np.broadcast_to(np.float32(0.0), (p.n_samples,))) for p in read_pings(path)]
    src = PingSource(path, heads)
    src._sig = sig  # what the file looked like when the headers were read: the fast data pass is used only while it still does
    return src


# ----------------------------------------------------------------------------------------
# the fast data pass (JSF): row blocks decoded straight from large reads of the file
# ----------------------------------------------------------------------------------------
_RUN_MAX = 32 << 20  # bytes of the file in one read
_RUN_GAP = 256 << 10  # messages of other subsystems / types up to this size between two wanted ones are read along rather than seeked over
_PREFETCH_MAX_BYTES = 64 << 20  # a row block that takes more of the file than this is not read ahead on a thread
_MSG_HDR = struct.Struct("<HBBHBBBBHi")


def _stat_sig(path: str):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _signature(path: str):
    """(data file, trim sidecar) size and modification time: when they change the header pass is out of date."""
    from .trim import sidecar_path

    try:
        return (_stat_sig(path), _stat_sig(sidecar_path(path)))
    except Exception:  # pragma: no cover
        return None


class _Cols:
    """The columns of one stream's port/starboard pings, in file order (index = the ``k`` of ``plan.where``)."""

    __slots__ = ("sub", "chan", "off", "ns", "fmt", "wt", "pn", "side", "i0", "nbytes", "heads", "rs", "st")


def _base_columns(src: PingSource, stream: str) -> Optional[_Cols]:
    """What the fast data pass needs of the headers of ``stream`` (made once per source and stream)."""
    key = (id(src.heads), len(src.heads))
    cache = getattr(src, "_fast_cols", None)
    if cache is None or cache[0] != key:
        cache = src._fast_cols = (key, {})
    if stream in cache[1]:
        return cache[1][stream]
    m = re.fullmatch(r"sub(\d+)", stream)
    heads = [p for p in src.heads if p.side in ("port", "stbd") and p.stream == stream]
    c = None
    if m and heads and heads[0].meta.get("format") == "jsf":
        n = len(heads)
        c = _Cols()
        c.sub = int(m.group(1))
        c.heads = heads
        c.chan = np.fromiter((p.meta["channel"] for p in heads), np.int64, n)
        c.off = np.fromiter((p.meta["file_offset"] for p in heads), np.int64, n)
        c.ns = np.fromiter((p.samples.shape[0] for p in heads), np.int64, n)
        c.fmt = np.fromiter((p.meta["data_format"] for p in heads), np.int64, n)
        c.wt = np.fromiter((p.meta["weighting"] for p in heads), np.int64, n)
        c.pn = np.fromiter((p.ping_number for p in heads), np.int64, n)
        c.side = np.fromiter((p.side == "stbd" for p in heads), np.int8, n)
        c.rs = np.fromiter((p.range_start_m for p in heads), np.float64, n)
        c.st = np.fromiter((p.range_step_m for p in heads), np.float64, n)
        if not np.isin(c.fmt, (0, 1, 2, 9)).all() or (c.ns < 0).any():
            c = None
        else:
            c.nbytes = np.where((c.fmt == 0) | (c.fmt == 2), 2 * c.ns, 4 * c.ns)
    cache[1][stream] = c
    return c


class _State:
    """Everything the fast data pass works from for one source / stream / plan."""

    __slots__ = ("c", "row", "inc", "rows_inc", "pay_end", "i0")


def _prepare(src: PingSource, stream: str, plan) -> Optional[_State]:
    """The state for the fast data pass of ``plan``, or None when it cannot be used (not a JSF file on disk, a file that changed since
    the header pass, a stream that is not a JSF subsystem, or a plan that was not made from these headers)."""
    from . import jsf

    sig = getattr(src, "_sig", None)
    if sig is None or stream != plan.stream or os.environ.get("SIDESCAN_SLOW_READ"):
        return None
    c = _base_columns(src, stream)
    if c is None or c.off.size != plan.n_heads:
        return None
    if jsf.plain_file(src.path) is None or _signature(src.path) != sig:
        return None
    cached = getattr(plan, "_fast_state", None)
    if cached is not None and cached[0] is src and cached[1] == stream and cached[2] is c:
        return cached[3]
    if plan.expect != list(zip(c.pn.tolist(), ["stbd" if v else "port" for v in c.side.tolist()], c.ns.tolist())):
        return None  # (the plan was not made from these headers: take the general path, which has its own checks)
    st = _State()
    st.c = c
    st.row = np.full(c.off.size, -1, np.int64)
    side_chk = np.zeros(c.off.size, np.int8)
    for k, (i, side) in plan.where.items():
        st.row[k] = i
        side_chk[k] = 1 if side == "stbd" else 0
    if (side_chk[st.row >= 0] != c.side[st.row >= 0]).any():
        return None
    st.inc = np.flatnonzero(st.row >= 0)
    st.rows_inc = st.row[st.inc]
    st.pay_end = c.off + 256 + c.nbytes
    # where on the range grid each ping lands when it can be copied as it is (the rule of processing._resample); -1: it needs the interpolation
    rel = (c.rs - plan.r0) / plan.step
    ratio = c.st / plan.step
    with np.errstate(invalid="ignore"):
        plain = (np.abs(ratio - 1.0) < 1e-5) & (np.abs(rel - np.rint(rel)) < 1e-3) & (rel > -1e-3)
    st.i0 = np.where(plain, np.maximum(np.rint(np.where(plain, rel, 0.0)), 0), -1).astype(np.int64)
    plan._fast_state = (src, stream, c, st)
    return st


def _readinto(f, mv: memoryview) -> bool:
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])
        if not k:
            return False
        got += k
    return True


def _fill_fast(src: PingSource, plan, st: _State, chunk_rows: int):
    n, n_bins = plan.n, plan.n_bins
    c, row, inc, rows_inc, pay_end = st.c, st.row, st.inc, st.rows_inc, st.pay_end
    bad = ValueError("the file changed between the two reading passes")

    def loaded(ahead: bool):
        """The raw bytes of each row block, as ``(a, b, ks, runs)``: this is the part that waits for the disk. ``runs`` is a list when the
        block is read ahead on a thread, otherwise a generator (a whole line in one block is read run by run, never all at once)."""
        with open(src.path, "rb", buffering=0) as f:
            a = 0
            while True:
                b = min(a + chunk_rows, n)
                lo, hi = int(np.searchsorted(rows_inc, a, "left")), int(np.searchsorted(rows_inc, b, "left"))
                ks = inc[lo:hi]
                runs = _load_runs(f, c.off[ks], pay_end[ks], bad)
                yield a, b, ks, (list(runs) if ahead else runs)
                if b >= n:
                    return
                a = b

    def blocks(source):
        from .processing import _resample

        for a, b, ks, runs in source:
            blk = {s: np.full((b - a, n_bins), np.nan, np.float32) for s in ("port", "stbd")}
            _decode_runs(c, st.i0, ks, runs, row, a, blk, plan, bad, _resample)
            yield a, b, blk

    # the next block is read from the disk on a thread while the caller works on this one (the thread only waits for the disk: it
    # decodes nothing, so it does not compete with the caller for the interpreter)
    raw_block = chunk_rows * 2 * (256 + float(c.nbytes.mean())) * 2  # bytes of the file in a block (other subsystems read along: up to twice)
    if raw_block <= _PREFETCH_MAX_BYTES and plan.n > chunk_rows:
        return blocks(_prefetch(loaded(True), 1))
    return blocks(loaded(False))


def _load_runs(f, starts: np.ndarray, ends: np.ndarray, bad):
    """Read the bytes of the messages that start at ``starts`` (they end at ``ends``, header and samples) in as few reads as possible:
    messages that lie close together (other subsystems between them are read along) come from one read of at most ``_RUN_MAX`` bytes.
    Yields ``(i, j, r0, buffer)``: messages ``i:j`` are in ``buffer``, which holds the file from byte ``r0``."""
    m = starts.size
    if m == 0:
        return
    breaks = np.flatnonzero(starts[1:] - ends[:-1] > _RUN_GAP)  # a run ends after message index breaks[j]
    i = 0
    while i < m:
        j = max(int(np.searchsorted(ends, starts[i] + _RUN_MAX, "right")), i + 1)
        nb = int(np.searchsorted(breaks, i, "left"))
        if nb < breaks.size:
            j = min(j, int(breaks[nb]) + 1)
        r0, r1 = int(starts[i]), int(ends[j - 1])
        buf = np.empty(r1 - r0, np.uint8)
        f.seek(r0)
        if not _readinto(f, memoryview(buf)):
            raise bad
        yield i, j, r0, buf
        i = j


_CHK_COLS = np.array([0, 1, 4, 5, 7, 8, 12, 13, 14, 15, 24, 25, 26, 27], np.int64)  # marker, type, subsystem, channel, size, ping number


def _decode_runs(c: _Cols, i0_all: np.ndarray, ks: np.ndarray, runs: list, row: np.ndarray, a: int, blk: dict, plan, bad, resample) -> None:
    """Write the samples of the messages ``ks`` (read as ``runs``) into the rows of ``blk`` (which starts at row ``a``)."""
    if ks.size == 0:
        return
    n_bins = plan.n_bins
    starts = c.off[ks]
    m = ks.size
    # per-message values as Python lists (indexing a NumPy array one element at a time is slow)
    ns_l, fmt_l, wt_l, i0_l = c.ns[ks].tolist(), c.fmt[ks].tolist(), c.wt[ks].tolist(), i0_all[ks].tolist()
    row_l = (row[ks] - a).tolist()
    side_l = c.side[ks].tolist()
    ports, stbds = blk["port"], blk["stbd"]
    # what the message headers must say (the file is the one the headers came from): marker 0x1601, type 80, the subsystem, the channel,
    # and the ping number; the size is checked below
    want = np.zeros((m, _CHK_COLS.size), np.uint8)
    want[:, 0], want[:, 1], want[:, 2], want[:, 3] = 0x01, 0x16, 80, 0
    want[:, 4] = c.sub
    want[:, 5] = c.chan[ks]
    want[:, 10:14] = c.pn[ks].astype("<u4").view(np.uint8).reshape(m, 4)
    per = np.where((c.fmt[ks] == 0) | (c.fmt[ks] == 2), 2, 4)  # bytes of a sample: a message may end up to one sample short of a whole one
    for i, j, r0, buf in runs:
        rel = starts[i:j] - r0
        got = buf[rel[:, None] + _CHK_COLS[None, :]]
        miss = got != want[i:j]
        if miss[:, :6].any() or miss[:, 10:].any():
            raise bad
        sz = got[:, 6:10].copy().view("<i4").reshape(-1)
        d = sz - (240 + c.nbytes[ks[i:j]])  # the message may carry a few bytes after the samples (never fewer than the header pass saw)
        if (d < 0).any() or (d >= per[i:j]).any():
            raise bad
        raw = memoryview(buf)
        rel_l = rel.tolist()
        for q in range(i, j):
            nsamp = ns_l[q]
            if nsamp == 0:
                continue
            fmt = fmt_l[q]
            w = wt_l[q]
            at = rel_l[q - i] + 256
            dst_all = stbds if side_l[q] else ports
            i0 = i0_l[q]
            if i0 >= 0:
                cnt = min(nsamp, n_bins - i0)
                if cnt <= 0:
                    continue
                dst = dst_all[row_l[q], i0 : i0 + cnt]
                if fmt == 0 or fmt == 2:
                    srcv = np.frombuffer(raw, "<u2" if fmt == 0 else "<i2", cnt, at)
                    if w:
                        np.multiply(srcv, np.float32(2.0 ** (-w)), out=dst, dtype=np.float32)
                    else:
                        dst[...] = srcv
                else:
                    dst[...] = _decode_iq(raw, at, nsamp, w)[:cnt]
            else:  # the ping has its own range grid: resample it as processing._resample does
                head = c.heads[int(ks[q])]
                if fmt == 0 or fmt == 2:
                    arr = np.frombuffer(raw, "<u2" if fmt == 0 else "<i2", nsamp, at).astype(np.float32)
                    if w:
                        arr *= np.float32(2.0 ** (-w))
                else:
                    arr = _decode_iq(raw, at, nsamp, w)
                dst_all[row_l[q]] = resample(replace(head, samples=arr), plan.r0, plan.step, n_bins)


def _decode_iq(raw, at: int, nsamp: int, w: int) -> np.ndarray:
    iq = np.frombuffer(raw, "<i2", nsamp * 2, at).reshape(-1, 2).astype(np.float32)
    arr = np.hypot(iq[:, 0], iq[:, 1])
    if w:
        arr *= np.float32(2.0 ** (-w))
    return arr


class _Failed:
    def __init__(self, exc):
        self.exc = exc


def _prefetch(it, depth: int = 2):
    """``it`` run on a thread, at most ``depth`` items ahead of the consumer; the items come out in the same order, errors are re-raised
    in the consumer, and the thread is stopped when the consumer stops early."""
    q: "queue.Queue" = queue.Queue(maxsize=depth)
    stop = threading.Event()
    done = object()

    def put(x) -> bool:
        while not stop.is_set():
            try:
                q.put(x, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def work():
        try:
            for item in it:
                if not put(item):
                    return
            put(done)
        except BaseException as e:  # noqa: BLE001 - handed to the consumer
            put(_Failed(e))
        finally:
            it.close()

    t = threading.Thread(target=work, name="sidescan-read-ahead", daemon=True)
    t.start()
    try:
        while True:
            x = q.get()
            if x is done:
                return
            if isinstance(x, _Failed):
                raise x.exc
            yield x
    finally:
        stop.set()
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
        t.join()
