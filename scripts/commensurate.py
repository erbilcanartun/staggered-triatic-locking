"""Which commensurate angles lock? Diamond lattices with b = 3 and m parallel paths.

At a bond angle t0 = 180 p/q degrees (p/q in lowest terms) the peaks of a canted weight sit at
the odd multiples k t0, and two of them coincide when their heights k differ by a multiple of
2q. For zero-width peaks the recursion acts on the weights w_k of the q odd residues modulo 2q:

    w'_k = [ sum over k1 + k2 + k3 = k (mod 2q) of w_k1 w_k2 w_k3 ]^m ,  normalized to maximum 1.

The bare model starts from w = 1 at k = +-1. "Locked" means that all q residues reach weight 1
(only the harmonics that are multiples of q survive); q = 2 is the antinematic phase and q = 3
is AN3, where this recursion is the Potts map of potts_margin.py.

Parts:
  reduced  limiting comb at m = 9 for q = 2 ... 12; the largest m for which the two bare peaks
           flow to the equal comb, m_c(q); growth per step of a detuning of the peaks from the
           commensurate angle, in units of the peak width
  cross    full angular recursion, m = 9: the sink angle t*(phi) through commensurate values
  mono     full angular recursion, m = 9: t*(phi) on fine cuts at fixed T
  frac     non-integer m: locking threshold at 45 degrees in the local recursion, and the
           45-degree plateau of the full angular recursion below m_c(4)

Run from the repository root:  python -m scripts.commensurate [reduced|cross|mono|frac|all]
"""
import math
import sys
from multiprocessing import Pool

import numpy as np

from .angle import at
from .boundary_scaling import refine
from .lockin import NGRID, Lock
from .mkflow import bare, main_peaks
from .paths import RESULTS_DIR


# ---------------------------------------------------------------------------------------------
# zero-width recursion on the odd residues modulo 2q

def comb(q, m, nit=400000, tol=1e-15):
    """Limiting weights on the residues 0 ... 2q-1 (even ones are zero) and the number of steps;
    steps = nit means not converged."""
    w = np.zeros(2 * q)
    w[1] = w[-1] = 1.0
    for i in range(nit):
        v = np.fft.ifft(np.fft.fft(w) ** 3).real
        v[::2] = 0.0
        v = np.clip(0.5 * (v + np.roll(v[::-1], 1)), 0.0, None)
        new = (v / v.max()) ** m
        if np.max(np.abs(new - w)) < tol:
            return new, i + 1
        w = new
    return w, nit


def locked(q, m):
    w, n = comb(q, m)
    return w[1::2].min() > 0.5, n


def m_critical(q, lo=3.0, hi=30.0, tol=1e-7):
    """Largest m for which the two bare peaks flow to the equal comb, and the largest number of
    steps used in the bisection."""
    worst = 0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        ok, n = locked(q, mid)
        worst = max(worst, n)
        if ok:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), worst


def detuning(w, q, m, b=3):
    """Largest growth factor per step of mirror-odd shifts of the peaks, in units of the peak
    width. A path with residues (a, b, c) carries the sum of their shifts; for equal narrow
    Gaussians the new peak sits at the weighted mean. The width shrinks by sqrt(b/m) per step."""
    f = np.fft.fft(w)
    pair = np.fft.ifft(f ** (b - 1)).real                # weight of the other b-1 bonds
    total = np.fft.ifft(f ** b).real
    reps = [r for r in range(1, q, 2) if total[r] > 0]   # residue q is its own mirror image
    mat = np.zeros((len(reps), len(reps)))
    for col, r in enumerate(reps):
        s = np.zeros(2 * q)
        s[r], s[-r] = 1.0, -1.0
        mat[:, col] = b * np.fft.ifft(np.fft.fft(w * s) * np.fft.fft(pair)).real[reps] / total[reps]
    return math.sqrt(m / b) * max(abs(np.linalg.eigvals(mat))) if reps else 0.0


def part_reduced():
    L = ["Zero-width recursion on the odd residues modulo 2q (b = 3). Start: weight 1 at +-1.",
         "",
         "m = 9: limiting comb and growth per step of a detuning (in peak widths; > 1: no lock-in)",
         "   q  angles (deg)        peaks of weight 1   largest other weight   steps   detuning"]
    for q in range(2, 13):
        w, n = comb(q, 9.0)
        odd = np.sort(w[1::2])[::-1]
        ones = int((odd > 0.999999).sum())
        rest = odd[ones] if ones < q else float("nan")
        angles = ", ".join(f"{180 * p / q:.4g}" for p in range(1, q // 2 + 1) if math.gcd(p, q) == 1)
        L.append(f"  {q:2d}  {angles:18s} {ones:8d} of {q:<2d}      {rest:14.6e}   {n:7d}   {detuning(w, q, 9.0):9.6f}")
    L += ["", "Largest m for which the two bare peaks flow to the equal comb (m_c), d_c = 1 + ln m_c / ln 3",
          "   q    m_c          d_c        most steps in the bisection (limit 400000)"]
    for q in range(3, 9):
        mc, n = m_critical(q)
        L.append(f"  {q:2d}  {mc:10.6f}  {1 + math.log(mc) / math.log(3):9.6f}   {n}")
    L += ["  q = 2: the two residues receive 4 paths each at the first step: equal comb for every m.",
          "", "Detuning growth on the q = 3 comb with 180-degree weight w: sqrt(m/3) (1-w)^2 / (1+w+w^2)"]
    for wv in (0.0, 0.0306, 0.172, 1.0):
        w = np.zeros(6)
        w[1] = w[5] = 1.0
        w[3] = wv
        L.append(f"   w = {wv:6.4f}: matrix {detuning(w, 3, 9.0):.6f}, formula "
                 f"{math.sqrt(3) * (1 - wv) ** 2 / (1 + wv + wv * wv):.6f}")
    return L


# ---------------------------------------------------------------------------------------------
# full angular recursion, m = 9

def _at(a):
    return at(*a)


def _angle(phi, T):
    lab, ang, _ = at(phi, T)
    return ang if lab == "C" else (90.0 if lab == "AN" else (0.0 if lab == "F" else None))


def crossing(T, target, lo=-80.0, hi=-15.0):
    """phi at which the sink angle equals `target` (it falls as phi grows)."""
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        ang = _angle(mid, T)
        if ang is None:
            return None
        if ang > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


TARGETS = ((45.0, "1/4"), (36.0, "1/5"), (72.0, "2/5"), (30.0, "1/6"), (360 / 7, "2/7"),
           (540 / 7, "3/7"), (67.5, "3/8"), (80.0, "4/9"), (54.0, "3/10"))


def part_cross():
    L = ["Full recursion, b = 3, m = 9. phi_c: the sink angle t* equals the commensurate value.",
         "Then (t* - target)/delta at phi_c + delta, delta = -1e-2 ... -1e-7 | +1e-7 ... +1e-2 degrees.",
         "A plateau would give zeros near the centre; a smooth crossing gives a constant slope."]
    ds = [s * 10.0 ** (-k) for s, ks in ((-1, range(2, 8)), (1, range(7, 1, -1))) for k in ks]
    for T in (0.10, 0.30):
        L.append(f"T = {T:.2f}")
        for target, name in TARGETS:
            pc = crossing(T, target)
            if pc is None:
                L.append(f"   {target:8.4f} ({name}): not crossed")
                continue
            vals = [(_angle(pc + d, T) - target) / d for d in ds]
            L.append(f"   {target:8.4f} ({name}): phi_c = {pc:.9f}, slopes "
                     + " ".join(f"{v:.5f}" for v in vals[:6]) + " | " + " ".join(f"{v:.5f}" for v in vals[6:]))
    return L


def part_mono(step=0.002):
    L = [f"Full recursion, b = 3, m = 9: sink angle on cuts at fixed T, phi from -80 to -15 in steps of {step} degrees.",
         "Differences of t* between neighbouring canted points (degrees); all must be negative."]
    phis = np.round(np.arange(-80.0, -15.0 + 1e-9, step), 6)
    with Pool(8) as pool:
        for T in (0.05, 0.10, 0.20, 0.30, 0.36):
            res = pool.map(_at, [(float(p), T) for p in phis], chunksize=64)
            count = {}
            for lab, _, _ in res:
                count[lab] = count.get(lab, 0) + 1
            diffs = [(res[i + 1][1] - res[i][1], phis[i]) for i in range(len(phis) - 1)
                     if res[i][0] == "C" and res[i + 1][0] == "C"]
            worst = max(diffs)
            canted = [p for p, r in zip(phis, res) if r[0] == "C"]
            l3 = [p for p, r in zip(phis, res) if r[0] == "L3"]
            L.append(f"T = {T:.2f}: labels " + ", ".join(f"{k} {v}" for k, v in sorted(count.items()))
                     + f"; canted from {min(canted):.3f} to {max(canted):.3f}"
                     + (f"; AN3 from {min(l3):.3f} to {max(l3):.3f}" if l3 else "; AN3 narrower than the step")
                     + f"; pairs {len(diffs)}, not decreasing {sum(d >= 0 for d, _ in diffs)},"
                     f" smallest decrease {-worst[0]:.3e} at phi = {worst[1]:.3f}")
    return L


# ---------------------------------------------------------------------------------------------
# full angular recursion with a non-integer number of paths

def grid_step(lu, m):
    n = lu.size
    c = np.fft.rfft(np.exp(lu)).real / n
    lv = np.log(np.clip(np.fft.irfft(c ** 3, n=n) * n, 1e-300, None))
    lw = m * (lv - lv.max())
    lw = 0.5 * (lw + np.roll(lw[::-1], 1))               # u(t) = u(-t)
    return lw - lw.max()


def sink_m(phi, T, m, nit=400, n=NGRID):
    """Peaks (angle >= 0, height) of the weight with m paths, taken when the main peak is six
    grid spacings wide (narrower peaks stick to grid points) or after nit steps."""
    lu, _ = bare(math.cos(math.radians(phi)) / T, math.sin(math.radians(phi)) / T, n)
    h = 2 * math.pi / n
    for _ in range(nit):
        lu = grid_step(lu, m)
        half = lu[: n // 2 + 1]
        j = int(np.argmax(half))
        if 3 <= j <= n // 2 - 3 and lu.min() < -80:
            curv = refine(half, j, h)[2]
            if curv > 0 and 1 / math.sqrt(curv) < 6 * h:
                break
    return [p for p in main_peaks(lu, 1e-9) if p[0] >= -1e-6]


def locked45(phi, T, m):
    pk = sink_m(phi, T, m)
    return len(pk) == 2 and abs(pk[0][0] - 45) < 1e-3 and abs(pk[1][0] - 135) < 1e-3 and min(p[1] for p in pk) > 0.9


def threshold(q, m, floor=1e-10, nit=1500):
    """Largest offset from 180/q degrees, in peak widths, from which a Gaussian peak locks in the
    local recursion; 0.0 if an offset of `floor` already runs to the canted sink."""
    loc = Lock(1, q, mexp=m)
    if loc.run(loc.gauss(floor), nit)[0] != "L":
        return 0.0
    lo, hi = floor, 2.0
    while hi - lo > 1e-6 * hi:
        mid = math.sqrt(lo * hi) if lo < 1e-3 else 0.5 * (lo + hi)
        if loc.run(loc.gauss(mid), nit)[0] == "L":
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def part_frac(T=0.01):
    L = ["Reduced recursion: 45 degrees locks for m < m_c(4) = 3.8526, 60 degrees for m < 9.2511.",
         "",
         "Local recursion (narrow peaks, lockin.Lock): largest offset x_c from the commensurate angle,",
         "in peak widths, from which a Gaussian peak locks; 0 means that an offset of 1e-10 runs to the canted sink.",
         "   angle      m      x_c"]
    for q, ms in ((4, (3.5, 3.7, 3.8, 3.9, 4.0, 9.0)), (5, (9.0,)), (3, (9.0,))):
        for m in ms:
            L.append(f"   {180 / q:5.1f}  {m:5.2f}   {threshold(q, m):.6e}")
    L += ["", f"Full recursion with m parallel paths, b = 3, T = {T}, {NGRID} angles, stopped when the main",
          "peak is six grid spacings wide. Peaks (angle/height) along phi; an edge found here is a lower",
          "bound on the plateau, because slow points near an edge are not yet decided at the stop."]
    for m in (3.5, 3.7, 4.0):
        L.append(f"m = {m}:")
        phis = np.round(np.arange(-21.0, -17.9, 0.25), 3)
        inside = []
        for p in phis:
            pk = sink_m(float(p), T, m)
            if locked45(float(p), T, m):
                inside.append(float(p))
            L.append(f"   {p:8.3f}  " + " ".join(f"{a:.4f}/{h:.3g}" for a, h in pk[:5]))
        if inside:
            edges = []
            for x, y in ((min(inside), min(inside) - 0.25), (max(inside), max(inside) + 0.25)):
                while abs(y - x) > 1e-4:
                    mid = 0.5 * (x + y)
                    if locked45(mid, T, m):
                        x = mid
                    else:
                        y = mid
                edges.append(0.5 * (x + y))
            L.append(f"   four equal peaks at +-45 and +-135 degrees for phi from {edges[0]:.4f} to {edges[1]:.4f}"
                     f" (width {edges[1] - edges[0]:.4f} degrees)")
        else:
            L.append("   no point with four equal peaks on this grid of phi")
    return L


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, fn in (("reduced", part_reduced), ("cross", part_cross), ("mono", part_mono), ("frac", part_frac)):
        if what in (name, "all"):
            text = "\n".join(fn())
            (RESULTS_DIR / f"commensurate_{name}.txt").write_text(text + "\n")
            print(f"== {name} ==\n{text}\n")
