"""Width of the AN3 band against the number of parallel paths m (b = 3), with local continuation.

The full angular recursion (decimation, then bond moving, continuous m = 3**(d-1)) is continued by
the local recursion of lockin.Lock with exponent m once the peaks are narrow, exactly as in
lockin.plateau for m = 9. Reduced map for zero-width peaks: potts_margin.py (m_c = 9.251091).

Parts:
  xc      low-temperature threshold x_c(m): a Gaussian main peak starting within x_c widths of 60
          degrees locks. Fixed shape on the separatrix is not followed here; the number of steps to
          lock and the threshold are reported. Bisection with nit steps (a slow passage near m_c).
  band    edges of the AN3 band in phi at fixed T from lockin.plateau, for each m, with the
          full-to-local handoff as in lockin.phase.

  fit     reads results/potts_xc.txt and potts_band_T*.txt: width / x_c at T=0.10, and
          ln(1/x_c) and the steps to lock against 1/sqrt(m_c - m) with m_c = 9.251091 from the map.

Run from the repository root:
  python -m scripts.potts_band xc  m1,m2,...  [nit]
  python -m scripts.potts_band band T m1,m2,... [lo hi]
"""
import math
import sys

from . import lockin
from .lockin import Lock
from .potts_margin import bottleneck, saddle_node
from .paths import RESULTS_DIR


def xc(m, nit=4000, floor=1e-13):
    """Threshold in widths (geometric bisection), steps to lock at 0.9 x_c; (0, 0, None) if
    even a start at `floor` does not lock, (nan, nan, None) if x_c is below float resolution."""
    loc = Lock(1, 3, mexp=m)
    if loc.run(loc.gauss(0.0), nit)[0] != "L":
        return 0.0, 0.0, None
    if loc.run(loc.gauss(floor), nit)[0] != "L":
        return float("nan"), float("nan"), None
    lo, hi = floor, 1e-3
    while loc.run(loc.gauss(hi), nit)[0] == "L":
        hi *= 4
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if loc.run(loc.gauss(mid), nit)[0] == "L":
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-9:
            break
    lab, hist = loc.run(loc.gauss(0.9 * lo), nit)
    return lo, hi, len(hist)


def part_xc(ms, nit):
    print(f"# threshold x_c in widths of the starting Gaussian, local recursion, nit={nit}")
    print("# m        x_c_lo        x_c_hi        steps_to_lock(0.9 x_c)")
    for m in ms:
        lo, hi, n = xc(m, nit)
        print(f"{m:7.4f} {lo:.6e} {hi:.6e} {n}")
        sys.stdout.flush()


def part_band(T, ms, lo, hi):
    print(f"# AN3 band edges in phi (degrees) at T={T}, full recursion continued by the local one")
    print("# m        lower_edge      upper_edge      width")
    for m in ms:
        r = lockin.plateau(T, lo, hi, mexp=m)
        if r is None:
            print(f"{m:7.4f}  no AN3 found between {lo} and {hi}")
        else:
            print(f"{m:7.4f} {r[0]:15.9f} {r[1]:15.9f} {r[1] - r[0]:.6e}")
        sys.stdout.flush()


def predicted_line(m, x, mc):
    """Fit the intercept above m=9.10 with the slope fixed by the Potts recursion."""
    slope = bottleneck()[2]
    offsets = [math.log(1 / x0) - slope / math.sqrt(mc - m0)
               for m0, x0 in zip(m, x) if 9.10 <= m0 <= 9.23]
    return math.fsum(offsets) / len(offsets), slope


def part_fit():
    import numpy as np
    mc, _ = saddle_node()
    rows = [l.split() for l in (RESULTS_DIR / "potts_xc.txt").read_text().splitlines() if l and l[0] != "#"]
    xs = {float(r[0]): (float(r[1]), int(r[3])) for r in rows}
    w10 = {float(r[0]): float(r[3]) for r in
           (l.split() for l in (RESULTS_DIR / "potts_band_T010.txt").read_text().splitlines()
            if l and l[0] != "#") if len(r) == 4}
    print("# m   eps=m_c-m   ln(1/x_c)   steps*sqrt(eps)   width(T=0.10)/x_c  (width below 1e-9 not resolved)")
    m_, y_ = [], []
    for m, (x, n) in sorted(xs.items()):
        eps = mc - m
        r = w10.get(m, float("nan")) / x if w10.get(m, 0) > 1e-9 else float("nan")
        print(f"{m:6.3f} {eps:9.5f} {math.log(1 / x):10.4f} {n * math.sqrt(eps):10.4f} {r:12.4f}")
        if m >= 9.1:
            m_.append(1 / math.sqrt(eps)); y_.append(math.log(1 / x))
    b, a = np.polyfit(m_, y_, 1)
    print(f"# free fit for m >= 9.10: ln(1/x_c) = {a:.3f} + {b:.3f} / sqrt(m_c - m)")
    intercept, slope = predicted_line(xs, (value[0] for value in xs.values()), mc)
    print(f"# fixed slope for 9.10 <= m <= 9.23: ln(1/x_c) = {intercept:.3f} + {slope:.3f} / sqrt(m_c - m)")


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "xc":
        part_xc([float(v) for v in sys.argv[2].split(",")], int(sys.argv[3]) if len(sys.argv) > 3 else 4000)
    elif part == "fit":
        part_fit()
    elif part == "band":
        part_band(float(sys.argv[2]), [float(v) for v in sys.argv[3].split(",")],
                  float(sys.argv[4]) if len(sys.argv) > 4 else -34.5,
                  float(sys.argv[5]) if len(sys.argv) > 5 else -33.0)
