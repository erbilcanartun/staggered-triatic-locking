"""Phase diagram in the plane (J, K) = (cos phi, sin phi)/T for J >= 0, T = 1/sqrt(J^2 + K^2).

Each point is classified by the full recursion on the angle grid,
continued by the local recursion near 60 degrees (lockin.phase); for K >= 0 the nematic and the
ferromagnetic sink are told apart by the weight at 180 degrees. Along each row of fixed T the
boundaries between the cells of the scan are bisected, and the edges of L3 are located separately
because L3 is narrower than a cell at most temperatures.

Negative J is not scanned: with b odd the flow of (-J, K) is the flow of (J, K) with the weight
shifted by 180 degrees, so the diagram is mirrored with F <-> A, canted angle t* <-> 180 - t*,
L3 <-> its mirror.

Output: results/plane.csv (T, phi, phase), results/plane_boundaries.csv (T, below, above, phi),
results/plane_l3.csv (T, lower edge, upper edge), results/plane.txt (coarse text map).

Run from the repository root:  python -m scripts.scan      (about 10 minutes, 8 processes)
                               python -m scripts.scan extra    (tops of the ordered phases and
                               the canted boundaries below T = 0.02, for the figure: plane_tops.csv, plane_low.csv)
"""
import math
from multiprocessing import Pool

import numpy as np

from . import lockin
from .mkflow import bare, step
from .paths import RESULTS_DIR

PHIS = np.round(np.arange(-90.0, 90.0 + 1e-9, 0.5), 3)
TS = np.round(np.arange(0.02, 1.42 + 1e-9, 0.01), 3)
SYM = {"D": ".", "F": "F", "N": "N", "AN": "a", "C": "c", "L3": "3", "?": "?"}


def phase(phi, T, n=lockin.NGRID, nit=80):
    J, K = math.cos(math.radians(phi)) / T, math.sin(math.radians(phi)) / T
    if K < 0:
        return lockin.phase(J, K)[0]
    lu, _ = bare(J, K, n)
    for _ in range(nit):
        lu, _ = step(lu)
        if lu.min() > math.log(0.7):
            return "D"
        if lu.min() < -80:
            if lu[n // 2] > math.log(0.9):
                return "N"
            if lu[n // 2] < -40:
                return "F"
    return "?"


def row(T):
    labs = [phase(p, T) for p in PHIS]
    found = []

    def split(a, b, la, lb, depth=0):
        while b - a > 1e-6:
            mid = 0.5 * (a + b)
            lm = phase(mid, T)
            if lm == la:
                a = mid
            elif lm == lb:
                b = mid
            elif depth < 3:
                split(a, mid, la, lm, depth + 1)
                split(mid, b, lm, lb, depth + 1)
                return
            else:
                break
        found.append((la, lb, 0.5 * (a + b)))

    for i in range(len(PHIS) - 1):
        if labs[i] != labs[i + 1]:
            split(PHIS[i], PHIS[i + 1], labs[i], labs[i + 1])
    found.sort(key=lambda v: v[2])
    merged = []
    for item in found:                                   # an unresolved sliver narrower than 1e-3
        if merged and merged[-1][1] == "?" and item[0] == "?" and item[2] - merged[-1][2] < 1e-3:
            merged[-1] = (merged[-1][0], item[1], 0.5 * (merged[-1][2] + item[2]))
        else:
            merged.append(item)
    l3 = lockin.plateau(T) if T <= 0.3962 else None
    return T, labs, merged, l3


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    with Pool(8) as pool:
        rows = pool.map(row, TS, chunksize=2)
    with (RESULTS_DIR / "plane.csv").open("w") as f:
        f.write("T,phi_deg,phase\n")
        for T, labs, _, _ in rows:
            for p, lab in zip(PHIS, labs):
                f.write(f"{T:.3f},{p:.1f},{lab}\n")
    with (RESULTS_DIR / "plane_boundaries.csv").open("w") as f:
        f.write("T,below,above,phi_deg\n")
        for T, _, found, _ in rows:
            for a, b, v in found:
                f.write(f"{T:.3f},{a},{b},{v:.6f}\n")
    with (RESULTS_DIR / "plane_l3.csv").open("w") as f:
        f.write("T,lower_deg,upper_deg\n")
        for T, _, _, l3 in rows:
            if l3:
                f.write(f"{T:.3f},{l3[0]:.7f},{l3[1]:.7f}\n")
    count = {}
    for _, labs, _, _ in rows:
        for lab in labs:
            count[lab] = count.get(lab, 0) + 1
    lines = [f"{len(TS)} temperatures from {TS[0]} to {TS[-1]}, {len(PHIS)} angles from -90 to 90 degrees",
             "cells per phase: " + ", ".join(f"{k} {v}" for k, v in sorted(count.items())),
             "rows with L3 edges located: " + str(sum(1 for r in rows if r[3])),
             "", "text map, every 2.5 degrees (columns) and every 0.05 in T (rows, hot at the top)",
             "symbols: . disordered, F ferromagnetic, N nematic, a antinematic, c canted, 3 L3, ? undecided"]
    for T, labs, _, _ in rows[::-1]:
        if round(T * 100) % 5 == 0:
            lines.append(f"{T:5.2f} " + "".join(SYM[v] for v in labs[::5]))
    lines += ["", "boundaries along phi at selected temperatures (degrees)"]
    for T, _, found, l3 in rows:
        if round(T * 100) in (5, 10, 20, 30, 36, 38, 39, 40, 50, 80, 120, 135):
            lines.append(f"T = {T:.2f}: " + "; ".join(f"{a}|{b} {v:.4f}" for a, b, v in found)
                         + (f"; L3 from {l3[0]:.4f} to {l3[1]:.4f}" if l3 else ""))
    (RESULTS_DIR / "plane.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def top(phi):
    """Highest temperature with an ordered phase at this phi (bisected to 1e-6) and that phase."""
    lo, hi = 0.8, 2.0
    below = phase(phi, lo)
    while hi - lo > 1e-6:
        mid = 0.5 * (lo + hi)
        lab = phase(phi, mid)
        if lab == "D":
            hi = mid
        else:
            lo, below = mid, lab
    return phi, 0.5 * (lo + hi), below


def low(T):
    """AN-canted and canted-F boundaries in phi at a temperature below the scan."""
    out = []
    for a, b, la in ((-89.9, -40.0, "AN"), (-26.0, -5.0, "C")):
        while b - a > 1e-6:
            mid = 0.5 * (a + b)
            if phase(mid, T) == la:
                a = mid
            else:
                b = mid
        out.append(0.5 * (a + b))
    return T, out[0], out[1]


def extra():
    """Data for the figure where the rows of the scan are too coarse: the nearly horizontal tops of
    the ordered phases, bisected in T at fixed phi, and the two canted boundaries below T = 0.02."""
    cols = [float(p) for p in list(range(-89, -59)) + list(range(0, 90))]
    with Pool(8) as pool:
        tops = pool.map(top, cols, chunksize=4)
        lows = pool.map(low, [0.0025, 0.005, 0.01, 0.015])
    with (RESULTS_DIR / "plane_tops.csv").open("w") as f:
        f.write("phi_deg,T_top,below\n")
        for phi, T, lab in tops:
            f.write(f"{phi:.1f},{T:.6f},{lab}\n")
    with (RESULTS_DIR / "plane_low.csv").open("w") as f:
        f.write("T,AN_C_deg,C_F_deg\n")
        for T, a, b in lows:
            f.write(f"{T:.4f},{a:.6f},{b:.6f}\n")
    best = max(tops, key=lambda v: v[1])
    print(f"highest ordered point: phi = {best[0]}, T = {best[1]:.6f} ({best[2]})")
    for T, a, b in lows:
        print(f"T = {T}: AN|C {a:.4f}, C|F {b:.4f}")


if __name__ == "__main__":
    import sys
    extra() if sys.argv[1:] == ["extra"] else main()
