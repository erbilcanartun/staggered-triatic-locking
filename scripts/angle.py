"""Dominant sink angle and the angular exponent at the two canted–AN3 edges.

The full circle recursion is continued on local profiles when the main peak is narrow
and close to 60 degrees. The accumulated width converts a local peak position back to
an angular displacement. Run this module to write results/angle_beta.txt at T=0.10 and 0.30.
"""
import math
from multiprocessing import Pool

import numpy as np

from .boundary_scaling import refine
from .lockin import NGRID, Lock, circle_sample
from .mkflow import bare, step as grid_step
from .paths import RESULTS_DIR

TOL = 1e-9 # radians
LOCAL3 = None


def sink(J, K, n=NGRID, nit=60):
    """(label, sink angle in degrees or None, last change of the angle in degrees or None).
    Labels as in lockin.phase: D, F, AN, C, L3 (the phase AN3), ?."""
    global LOCAL3
    lu, _ = bare(J, K, n)
    h = 2 * math.pi / n
    prev = None
    for _ in range(nit):
        lu, _ = grid_step(lu)
        mn = lu.min()
        if mn > math.log(0.7):
            return "D", None, None
        if mn > -80:
            continue
        half = lu[: n // 2 + 1]
        j = int(np.argmax(half))
        if j < 3:
            if lu[n // 2] < -40 and lu[n // 3] < -40:
                return "F", 0.0, 0.0
            continue
        if j > n // 2 - 3:
            if lu[n // 6] > math.log(0.9):
                return "L3", 60.0, 0.0
            continue
        dx, _, curv = refine(half, j, h)
        if not curv > 0:
            continue
        pos, sig = j * h + dx, 1 / math.sqrt(curv)
        if sig < 4 * h: # grid exhausted
            if prev is None:
                return "?", math.degrees(pos), None
            return "C", math.degrees(pos), math.degrees(pos - prev)
        if lu[0] > -40:
            continue
        a90, a60 = abs(pos - math.pi / 2) / sig, abs(pos - math.pi / 3) / sig
        if a90 < 1e-3:
            return "AN", 90.0, 0.0
        if a60 < 5 and prev is None:
            if sig < 0.03 and lu[0] < -300 and lu[n // 3] < -300:
                if LOCAL3 is None:
                    LOCAL3 = Lock(1, 3)
                y = LOCAL3.x * sig
                G = {1: np.maximum(circle_sample(lu, math.pi / 3 + y), -300.0),
                     3: np.maximum(circle_sample(lu, math.pi + y), -300.0)}
                G[3] = 0.5 * (G[3] + G[3][::-1])
                scale, off = sig, None
                for _ in range(400):
                    G, x, low, sc, main = LOCAL3.step(G)
                    scale *= sc
                    if low > 0.9 and abs(x) < 0.05:
                        return "L3", 60.0, 0.0
                    if abs(x) > 3 and main > 0.999:
                        new = x * scale
                        if off is not None and (abs(new - off) < TOL or abs(x) > 14):
                            return "C", 60.0 + math.degrees(new), math.degrees(new - off)
                        off = new
                return "?", None, None
            continue
        if a90 > 6:
            if prev is not None and abs(pos - prev) < TOL:
                return "C", math.degrees(pos), math.degrees(pos - prev)
            prev = pos
    return "?", None, None


def at(phi, T):
    r = math.radians(phi)
    return sink(math.cos(r) / T, math.sin(r) / T)


def _at(a):
    return at(*a)


PHIS = np.round(np.arange(-80.0, -15.0 + 1e-9, 0.25), 3)
TS = np.round(np.arange(0.02, 0.40 + 1e-9, 0.01), 3)


def _edge(T, inside, outside):
    while abs(outside - inside) > 1e-12:
        mid = 0.5 * (inside + outside)
        if at(mid, T)[0] == "L3":
            inside = mid
        else:
            outside = mid
    return 0.5 * (inside + outside)


def part_beta():
    """Prediction from the critical profiles of the local recursion: width factor
    0.58204, eigenvalue 1.845, beta = ln(1/0.58204) / ln(1.845)."""
    expect = math.log(1 / 0.58204) / math.log(1.845)
    L = [f"expected beta = {expect:.4f}"]
    stored = {round(float(t), 3): (float(a), float(b)) for t, a, b in
              (ln.split(",") for ln in (RESULTS_DIR / "plane_l3.csv").read_text().splitlines()[1:])}
    ds = [10 ** (-k / 2) for k in range(4, 19)]          # 1e-2 ... 1e-9 degrees
    with Pool(8) as pool:
        for T in (0.30, 0.10):
            lo, hi = stored[T]
            mid = 0.5 * (lo + hi)
            for name, e, sg in (("lower", _edge(T, mid, lo - 1e-4), -1), ("upper", _edge(T, mid, hi + 1e-4), 1)):
                res = pool.map(_at, [(e + sg * d, T) for d in ds])
                L.append(f"T = {T}, {name} edge at phi = {e:.12f}")
                last = None
                for d, (lab, ang, _) in zip(ds, res):
                    if lab != "C":
                        L.append(f"   distance {d:.2e}: {lab}")
                        last = None
                        continue
                    v = abs(ang - 60)
                    sl = "" if last is None else f"{math.log(v / last[1]) / math.log(d / last[0]):.4f}"
                    L.append(f"   distance {d:.2e}: |t* - 60| = {v:.4e}   local exponent {sl}")
                    last = (d, v)
    return L


if __name__ == "__main__":
    report = "\n".join(part_beta()) + "\n"
    (RESULTS_DIR / "angle_beta.txt").write_text(report)
    print(report, end="")
