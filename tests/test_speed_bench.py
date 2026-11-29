"""Timing of the stages this speed work touched, before (the verbatim old code in ``test_speed_ref_*.py``) and after.

    python tests/test_speed_bench.py                      # 30000 pings x 4000 samples per side, about 6 minutes, ~2.5 GB
    python tests/test_speed_bench.py --pings 6000 --samples 2000 --threads 1 2

Each time is the minimum of 3 runs (other programs on the machine only add time). The synthetic line is a seabed with a nadir
return, speckle and a slowly changing altitude; it says how long the arithmetic takes, not how a real line looks. Under pytest only
a tiny run is made, to keep the script working."""
from __future__ import annotations

import argparse
import gc
import sys
import time

import numpy as np

import test_speed_ref_bottom as RB
import test_speed_ref_gain as RG
import test_speed_ref_nav as RN
import test_speed_ref_proc as RP

from sidescan import bottom as B
from sidescan import gain as G
from sidescan import kernels as K
from sidescan import nav
from sidescan import processing as P


def make_line(n: int, nb: int, rmax: float = 150.0, seed: int = 1, side: str = "port"):
    rng = np.random.default_rng(seed + (0 if side == "port" else 7))
    step = rmax / nb
    r = (np.arange(nb) + 1) * step
    k = np.arange(n)
    alt = 12.0 + 3.0 * np.sin(2 * np.pi * k / 4000.0) + 0.5 * np.sin(k / 37.0)
    data = np.empty((n, nb), np.float32)
    for a in range(0, n, 2000):
        b = min(n, a + 2000)
        h, rr = alt[a:b, None], r[None, :]
        wc = rr < h
        sp = rng.gamma(3.0, 1 / 3.0, size=(b - a, nb)).astype(np.float32)
        seabed = 50.0 * (h / np.maximum(rr, h)) ** 1.5 * sp
        nadir = np.where(wc, 0.0, 80.0 * np.exp(-(rr - h) / 0.8))
        data[a:b] = np.where(wc, 0.0, seabed) + nadir + 0.3 * np.abs(rng.standard_normal((b - a, nb)))
    z = np.zeros(n)
    return P.Waterfall(data, r, "slant", side, "s", k + 1, 1.7e9 + 0.5 * k, 3.1 + 1.1e-5 * 0.5 * k * 2.5, np.full(n, 101.6), np.full(n, 5.0),
                       alt + rng.normal(0, 0.05, n), z)


def best(fn, rep=3):
    t_best, res = 1e30, None
    for _ in range(rep):
        gc.collect()
        t0 = time.perf_counter()
        res = fn()
        t_best = min(t_best, time.perf_counter() - t0)
    return t_best, res


def same(a, b):
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


def run(n: int, nb: int, threads, bin_factor: int = 5, rep: int = 3, out=print) -> list:
    rows = []

    def row(stage, shape, t_old, t_new, th, ident):
        rows.append((stage, shape, th, t_old, t_new, ident))
        out(f"| {stage:<34} | {shape:<12} | {th:>2} | {t_old:8.2f} | {t_new:8.2f} | {t_old / max(t_new, 1e-9):5.1f}x | {'identical' if ident else 'DIFFERENT'} |")

    out("| stage | data | threads | before s | after s | speed-up | result |")
    out("|---|---|--:|--:|--:|--:|---|")
    w = make_line(n, nb)
    for th in threads:
        K.set_row_workers(th)
        shape = f"{n}x{nb}"
        t0, a = best(lambda: RP.detect_bottom(w, w.altitude), rep)
        t1, b = best(lambda: P.detect_bottom(w, w.altitude), rep)
        row("bottom pick (rise), one side", shape, t0, t1, th, same(a, b))
        t0, a = best(lambda: RP.detect_bottom(w), rep)
        t1, b = best(lambda: P.detect_bottom(w), rep)
        row("bottom pick, no header prior", shape, t0, t1, th, same(a, b))
        base = P.detect_bottom(w, w.altitude)
        t0, a = best(lambda: RB.detect_threshold(w, base), rep)
        t1, b = best(lambda: B.detect_threshold(w, base), rep)
        row("bottom pick (threshold algorithm)", shape, t0, t1, th, same(a, b))
    alt = P.detect_bottom(w, w.altitude)
    g_full = P.slant_to_ground(w, alt)
    del w
    gc.collect()
    for tag, g in (("full resolution", g_full), (f"bins x{bin_factor} (mosaic)", P.decimate_range(g_full, bin_factor))):
        shape = f"{g.data.shape[0]}x{g.data.shape[1]}"
        for th in threads:
            K.set_row_workers(th)
            t0, a = best(lambda: RP.destripe(g, 61), rep)
            t1, b = best(lambda: P.destripe(g, 61), rep)
            row(f"destripe [{tag}]", shape, t0, t1, th, same(a.data, b.data))
            t0, a = best(lambda: RG.egn(g, 1500, 2.0, local_limit_db=6.0), rep)
            t1, b = best(lambda: G.egn(g, 1500, 2.0, local_limit_db=6.0), rep)
            row(f"EGN [{tag}]", shape, t0, t1, th, same(a.data, b.data))
            e = b
            del a
            t0, a = best(lambda: RG.angle_flatten(e, alt), rep)
            t1, b = best(lambda: G.angle_flatten(e, alt), rep)
            row(f"angle flatten [{tag}]", shape, t0, t1, th, same(a.data, b.data))
            del a, b, e
            spec = G.ConditionSpec(nadir_pct=30.0, nadir_fill=True)
            t0, a = best(lambda: RG.apply_nadir(g, g, alt, alt, spec), rep)
            t1, b = best(lambda: G.apply_nadir(g, g, alt, alt, spec), rep)
            row(f"nadir fill [{tag}]", shape, t0, t1, th, same(a[0].data, b[0].data))
            del a, b
            gc.collect()
    return rows


def run_nav(pings: int, rep: int = 3, out=print) -> list:
    rng = np.random.default_rng(3)
    dt, fdt = 0.5, 1.0
    t = 1.7e9 + dt * np.arange(pings)
    hd = np.radians(30.0 + 8 * np.sin(np.arange(pings) / 3000.0))
    E, N = 500000 + np.cumsum(2.5 * dt * np.sin(hd)), 350000 + np.cumsum(2.5 * dt * np.cos(hd))
    nf = int(pings * dt / fdt)
    tf = t[0] + fdt * np.arange(nf)
    wander = lambda: np.cumsum(np.cumsum(rng.normal(0, 0.05, nf))) * 0.1 + rng.normal(0, 0.8, nf)  # noqa: E731
    En, Nn = np.interp(tf, t, E) + wander(), np.interp(tf, t, N) + wander()
    idx = np.clip(np.searchsorted(tf, t, side="right") - 1, 0, nf - 1)
    Ep, Np, h = En[idx], Nn[idx], np.degrees(hd) % 360
    K.set_engine("numpy")
    t0, a = best(lambda: RN.filter_fixes(t, Ep, Np, heading_deg=h, zone=48), rep)
    t1, b = best(lambda: nav.filter_fixes(t, Ep, Np, heading_deg=h, zone=48), rep)
    ident = all(np.array_equal(getattr(a, f), getattr(b, f)) for f in ("E", "N", "vE", "vN", "sigE", "sigN", "fix_weight"))
    out(f"| nav filter_fixes (Kalman + RTS, numpy) | {pings} pings, {int(a.t.size)} steps | - | {t0:8.2f} | {t1:8.2f} | {t0 / t1:5.1f}x | {'identical' if ident else 'DIFFERENT'} |")
    return [("nav", t0, t1, ident)]


def test_bench_runs_small():
    rows = run(300, 600, [1, 2], bin_factor=3, rep=1, out=lambda *_: None)
    assert rows and all(r[5] for r in rows)
    assert all(r[3] for r in run_nav(200, rep=1, out=lambda *_: None))
    K.set_row_workers(None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pings", type=int, default=30000)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--rep", type=int, default=3)
    ap.add_argument("--skip-nav", action="store_true")
    a = ap.parse_args()
    run(a.pings, a.samples, a.threads, rep=a.rep)
    if not a.skip_nav:
        run_nav(a.pings, rep=a.rep)
    sys.exit(0)
