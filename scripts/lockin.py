"""Lock-in of the canted angle at commensurate values.

Lattice and order: b=3, d=3, decimation then bond moving (diamond lattice), as in mkflow "db".

A canted weight has its peaks at +-t and, after a decimation, weaker ones at the odd multiples
+-3t, +-5t, ... If t = 180 p/m degrees, some of these fall on top of each other, and the set of
peak positions {(2k+1) t} is finite. Around each position r (in units of 180/m degrees) the weight
has a local shape G_r(y); G_{-r}(y) = G_r(-y). At low temperature the peaks are narrow, y is a
variable on the real line, and the exact recursion is

    G'_r = [ sum over (r1, r2, r3) with r1 + r2 + r3 = r (mod 2m) of  G_r1 * G_r2 * G_r3 ]^9 .

It commutes with dilations of y; the unit of y is the width of the main peak (unit curvature at
its maximum). x is the distance of the main peak from the commensurate angle in that unit.
"locked": all peaks reach the same height and x -> 0; the limiting weight has equal peaks at all
positions r, so only the harmonics that are multiples of m survive.
"canted": x grows and the weaker peaks stay weak.

m = 2 is the antinematic phase: the recursion reduces to the one in boundary_scaling.py.
m = 3 is a phase with peaks at +-60 and 180 degrees, denoted AN3 (stored as L3 in phase labels).

Parts:
  lowT   the recursion started from a Gaussian main peak: which angles lock, the critical
         misalignment, and the fixed shape on the separatrix for m = 3
  sink   the L3 sink in the full recursion on the angle grid, in both orders
  map    boundaries of L3 and of its neighbours against temperature, (J, K) = (cos phi, sin phi)/T,
         with the full recursion continued by the local recursion once the peaks are narrow

  top    boundaries on dense rows across the top of the AN3 band
  widths edges in phi and widths relative to the low-temperature law

Run from the repository root:  python -m scripts.lockin [lowT|sink|map|top|widths|all]
"""
import math
import sys

import numpy as np

from .boundary_scaling import Line, refine, resample
from .mkflow import bare, main_peaks, step as grid_step
from .paths import RESULTS_DIR

NGRID = 3 * 5 * 2 ** 14                                  # 60, 90, 36 and 45 degrees are grid points


class Lock(Line):
    def __init__(self, p, m, X=24.0, N=9601, mexp=9.0):
        super().__init__(X, N)
        self.p, self.m = p, m
        self.mexp = mexp                                 # parallel paths; 9 on the b=3, d=3 diamond
        mod = 2 * m
        self.res = sorted({(2 * k + 1) * p % mod for k in range(mod)})
        self.rep = [r for r in self.res if r <= (mod - r) % mod]      # one of each pair (r, -r)
        self.triples = {r: [(a, b, (r - a - b) % mod) for a in self.res for b in self.res
                            if (r - a - b) % mod in self.res] for r in self.rep}

    def _shape(self, G, r):
        return G[r] if r in G else G[(2 * self.m - r) % (2 * self.m)][::-1]

    def step(self, G):
        """G: {r: log shape}. Returns (new G, x, lowest peak height, scale factor, height of the
        main peak); heights are relative to the highest peak."""
        return self.advance(G)[0]

    def advance(self, G, width=None):
        """Return the step result and, given a physical peak width, log Z[n+1] - 27 log Z[n]."""
        top = max(v.max() for v in G.values())
        F = {r: np.fft.rfft(np.exp(self._shape(G, r) - top), self.size) for r in self.res}
        out = {}
        for r in self.rep:
            acc = 0
            for a, b, c in self.triples[r]:
                acc = acc + F[a] * F[b] * F[c]
            q = np.fft.irfft(acc, self.size)[: self.L]
            if (2 * self.m - r) % (2 * self.m) == r:     # position equal to its mirror image
                q = 0.5 * (q + q[::-1])
            out[r] = self.mexp * np.log(np.clip(q, 1e-300, None))
        # Optional free-end log-partition increment before interpolating the next shape.
        # In angular units the measure per bin is width*h/(2*pi). The triple convolution
        # has two integrations, the ninth power has 18, and closing the final bond adds one.
        ref = max(v.max() for v in out.values())
        increment = None
        if width is not None:
            old_mass = sum(np.exp(self._shape(G, r) - top).sum() for r in self.res)
            new_mass = sum(np.exp(self._shape(out, r) - ref).sum() for r in self.res)
            log_bin = math.log(width * self.h / (2 * math.pi))
            increment = ref + math.log(new_mass) - 27 * math.log(old_mass) - 8 * log_bin
        out = {r: np.maximum(v, ref - 300.0) for r, v in out.items()}
        j = int(np.argmax(out[self.p]))
        dx, top_main, curv = refine(out[self.p], j, self.h)
        sc = 1 / math.sqrt(curv)
        new = {r: resample(self.x * sc, -3 * self.X, self.h, v) - ref for r, v in out.items()}
        low = min(math.exp(v.max() - ref) for v in out.values())
        result = new, (self.xq[j] + dx) / sc, low, sc, math.exp(top_main - ref)
        return result, increment

    def gauss(self, x0):
        G = {r: np.full(self.N, -1e30) for r in self.rep}
        G[self.p] = -0.5 * (self.x + x0) ** 2
        return G

    def run(self, G, nit=400):
        """Returns (label, [(x, lowest peak, scale factor)])."""
        hist = []
        for _ in range(nit):
            G, x, low, sc, main = self.step(G)
            hist.append((x, low, sc))
            if low > 0.9 and abs(x) < 0.05:
                return "L", hist
            if abs(x) > 3 and main > 0.999:
                return "C", hist
        return "?", hist

    def trajectory(self, x0):
        lab, hist = self.run(self.gauss(x0))
        return lab, [v[0] for v in hist], [v[1] for v in hist], [v[2] for v in hist]

    def critical(self, hi=2.0):
        lo = 0.0
        while True:
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                return lo, hi
            if self.run(self.gauss(mid))[0] == "L":
                lo = mid
            else:
                hi = mid


# ---------------------------------------------------------------------------------------------
# full recursion on the angle grid, continued by the local recursion for m = 3

LOCAL3 = {}                                              # local recursions by number of paths


def circle_sample(lu, theta):
    """lu on the periodic grid, at the angles theta (radians), cubic through 4 points."""
    n = lu.size
    t = np.asarray(theta) * n / (2 * math.pi)
    i = np.floor(t).astype(int)
    u = t - i
    f = [lu[(i + k) % n] for k in (-1, 0, 1, 2)]
    return (-u * (u - 1) * (u - 2) / 6 * f[0] + (u + 1) * (u - 1) * (u - 2) / 2 * f[1]
            - (u + 1) * u * (u - 2) / 2 * f[2] + (u + 1) * u * (u - 1) / 6 * f[3])


def phase(J, K, n=NGRID, nit=60, mexp=9.0):
    """Phase reached from (J, K), for J > 0 and K < 0: (label, sink angle in degrees or None).
    D disordered, F ferromagnetic, AN antinematic, C canted, L3 locked at 60 degrees,
    ? not decided before the grid ran out of resolution."""
    global LOCAL3
    lu, _ = bare(J, K, n)
    h = 2 * math.pi / n
    for _ in range(nit):
        lu, _ = grid_step(lu, 3, 1 + math.log(mexp) / math.log(3))
        mn = lu.min()
        if mn > math.log(0.7):
            return "D", None
        if mn > -80:
            continue
        half = lu[: n // 2 + 1]
        j = int(np.argmax(half))
        if j < 3:
            if lu[n // 2] < -40 and lu[n // 3] < -40:
                return "F", 0.0
            continue
        if j > n // 2 - 3:                               # maximum at 180: L3 if 60 is as high
            if lu[n // 6] > math.log(0.9):
                return "L3", 60.0
            continue
        dx, _, curv = refine(half, j, h)
        if not curv > 0:
            continue
        pos, sig = j * h + dx, 1 / math.sqrt(curv)
        if sig < 4 * h:
            return "?", math.degrees(pos)
        if lu[0] > -40:
            continue
        a90, a60 = abs(pos - math.pi / 2) / sig, abs(pos - math.pi / 3) / sig
        if a90 < 1e-3:
            return "AN", 90.0
        if a60 < 5:
            if sig < 0.03 and lu[0] < -300 and lu[n // 3] < -300:
                if mexp not in LOCAL3:
                    LOCAL3[mexp] = Lock(1, 3, mexp=mexp)
                loc = LOCAL3[mexp]
                y = loc.x * sig
                G = {1: np.maximum(circle_sample(lu, math.pi / 3 + y), -300.0),
                     3: np.maximum(circle_sample(lu, math.pi + y), -300.0)}
                G[3] = 0.5 * (G[3] + G[3][::-1])
                lab, hist = loc.run(G)
                side = 60.0 + math.copysign(1e-6, hist[-1][0])       # which side of 60 degrees
                return {"L": "L3", "C": "C", "?": "?"}[lab], (60.0 if lab == "L" else side)
            continue
        if a90 > 6:
            return "C", math.degrees(pos)
    return "?", None


def at(phi, T, mexp=9.0):
    return phase(math.cos(math.radians(phi)) / T, math.sin(math.radians(phi)) / T, mexp=mexp)


def boundaries(T, lo, hi, dphi, tol=1e-7):
    """Phases along phi at fixed T: labels of a coarse scan and the bisected boundaries
    [(label below, label above, phi)]."""
    phis = np.arange(lo, hi + 1e-9, dphi)
    labs = [at(p, T)[0] for p in phis]
    found = []

    def split(a, b, la, lb, depth=0):
        while b - a > tol:
            mid = 0.5 * (a + b)
            lm = at(mid, T)[0]
            if lm == la:
                a = mid
            elif lm == lb:
                b = mid
            elif depth < 3:                              # a third phase lies in between
                split(a, mid, la, lm, depth + 1)
                split(mid, b, lm, lb, depth + 1)
                return
            else:
                break
        found.append((la, lb, 0.5 * (a + b)))

    for i in range(len(phis) - 1):
        if labs[i] != labs[i + 1]:
            split(phis[i], phis[i + 1], labs[i], labs[i + 1])
    found.sort(key=lambda v: v[2])
    merged = []
    for item in found:                                   # a sliver "?" narrower than 1e-4 degrees
        if merged and merged[-1][1] == "?" and item[0] == "?" and item[2] - merged[-1][2] < 1e-4:
            merged[-1] = (merged[-1][0], item[1], 0.5 * (merged[-1][2] + item[2]))
        else:
            merged.append(item)
    return labs, merged


def plateau(T, lo=-45.0, hi=-20.0, mexp=9.0):
    """Edges in phi of the L3 phase at temperature T, found from the sink angle crossing 60."""
    a, b = lo, hi                                        # sink angle above 60 at a, below at b
    inside = None
    for _ in range(60):
        mid = 0.5 * (a + b)
        lab, ang = at(mid, T, mexp)
        if lab == "L3":
            inside = mid
            break
        if lab == "AN" or (lab in ("C", "?") and ang is not None and ang > 60):
            a = mid
        else:
            b = mid
    if inside is None:
        return None
    edges = []
    for outer in (a, b):
        x, y = inside, outer                             # L3 at x, not L3 at y
        while abs(y - x) > 1e-9:
            mid = 0.5 * (x + y)
            if at(mid, T, mexp)[0] == "L3":
                x = mid
            else:
                y = mid
        edges.append(0.5 * (x + y))
    return min(edges), max(edges)


# ---------------------------------------------------------------------------------------------

def part_lowT():
    lines = ["PART 1. Low temperature: local recursion started from a Gaussian main peak",
             "(x0: distance of the peak from the commensurate angle, in units of its width)", ""]
    for p, m in ((1, 2), (1, 3), (1, 4), (1, 5), (2, 5), (1, 6), (2, 7)):
        L = Lock(p, m)
        lab, hist = L.run(L.gauss(0.0))
        text = (f"angle {180 * p / m:7.3f} deg (p/m = {p}/{m}), peak positions "
                f"{[round(r * 180 / m, 1) for r in L.res]}: aligned start -> "
                f"{'locked' if lab == 'L' else 'canted'}")
        if lab == "L":
            lo, _ = L.critical()
            text += f"; locked for |x0| < x_c = {lo:.7g}"
        else:
            text += f"; weakest peak stays at {hist[-1][1]:.3g}"
        lines.append(text)
    lines += ["", "m = 3 (60 degrees): convergence and the fixed shape on the separatrix",
              "    X      N        x_c              x*          weakest peak   rho          lambda"]
    for X, N in ((24.0, 4801), (24.0, 9601), (24.0, 19201), (36.0, 14401)):
        L = Lock(1, 3, X, N)
        lo, hi = L.critical()
        rl, rh = L.trajectory(lo), L.trajectory(hi)
        n = min(len(rl[1]), len(rh[1]))
        diff = np.abs(np.array(rh[1][:n]) - np.array(rl[1][:n]))
        k = min(i for i in range(n) if diff[i] > 1e-8)
        lam = [diff[i] / diff[i - 1] for i in range(1, n) if diff[i - 1] > 1e-6 and diff[i] < 1e-3]
        lines.append(f"  {X:4.1f} {N:6d}   {lo:.10e}   {abs(rl[1][k]):.6f}    {rl[2][k]:.6f}     "
                     f"{rl[3][k]:.6f}     {np.mean(lam):.4f}")
        if (X, N) == (24.0, 9601):
            keep = (lo, abs(rl[1][k]), rl[2][k], rl[3][k], float(np.mean(lam)), rl[1][:k])
    xc, xs, ws, rho, lam, xser = keep
    conv = [abs(abs(xser[i + 1]) - xs) / abs(abs(xser[i]) - xs) for i in range(len(xser) - 12, len(xser) - 6)]
    lines += ["",
              f"critical misalignment of a Gaussian peak:      x_c = {xc:.6e} widths",
              f"fixed shape: main peak at x* = {xs:.5f} widths from 60 degrees, peak at 180 degrees "
              f"of height {ws:.5f}",
              f"width multiplies per step by                   rho = {rho:.6f}   (1/sqrt 3 = {3 ** -0.5:.6f})",
              f"relevant eigenvalue                            lambda = {lam:.4f}",
              f"leading irrelevant eigenvalue (approach)       {np.mean(conv):.3f}",
              f"nu = ln 3 / ln lambda =                        {math.log(3) / math.log(lam):.4f}",
              f"beta = ln(1/rho) / ln lambda =                 {math.log(1 / rho) / math.log(lam):.4f}"]
    return lines


def part_sink():
    lines = ["PART 2. The L3 sink in the full recursion on the angle grid",
             "point: phi = -34.5 deg, T = 0.34, (J, K) = (cos phi, sin phi)/T; order bd at (J/9, K/9)"]
    J, K = math.cos(math.radians(-34.5)) / 0.34, math.sin(math.radians(-34.5)) / 0.34
    for order, f in (("db", 1.0), ("bd", 1 / 9)):
        lu, _ = bare(J * f, K * f, NGRID)
        rows = []
        for it in range(1, 15):
            lu, _ = grid_step(lu, order=order)
            pk = [(a, hgt) for a, hgt in main_peaks(lu, floor=1e-8) if a >= 0]
            rows.append(f"   step {it:2d}: " + "  ".join(f"{a:8.4f} deg: {hgt:.4g}" for a, hgt in pk))
        c = np.fft.rfft(np.exp(lu)).real
        lines += [f"order {order}:"] + rows[1::2]
        lines.append("   eigenvalues f_n/f_0, n = 0..9: " + " ".join(f"{v:+.4f}" for v in c[:10] / c[0]))
    lines.append("neighbouring point phi = -34.0 deg, T = 0.34 (canted), order db:")
    J, K = math.cos(math.radians(-34.0)) / 0.34, math.sin(math.radians(-34.0)) / 0.34
    lu, _ = bare(J, K, NGRID)
    for it in range(14):
        lu, _ = grid_step(lu)
    c = np.fft.rfft(np.exp(lu)).real
    lines.append("   peaks: " + "  ".join(f"{a:8.4f} deg: {hgt:.4g}" for a, hgt in
                                        main_peaks(lu, floor=1e-8) if a >= 0))
    lines.append("   eigenvalues f_n/f_0, n = 0..9: " + " ".join(f"{v:+.4f}" for v in c[:10] / c[0]))
    return lines


def part_widths():
    """Band widths in phi relative to the low-temperature square-root law."""
    rows = ["T       lower edge       upper edge      width        width/(0.0483 sqrt(T))"]
    for T in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.38):
        edges = plateau(T)
        if edges is None:
            rows.append(f"{T:.3f}   unresolved")
            continue
        lo, hi = edges
        width = hi - lo
        rows.append(f"{T:.3f}  {lo:15.9f}  {hi:15.9f}  {width:11.5e}  {width / (0.0483 * math.sqrt(T)):9.4f}")
    return rows


def part_map():
    lines = ["PART 3. The L3 phase and its neighbours in the plane (J, K) = (cos phi, sin phi)/T",
             "", "Edges of L3 in phi (degrees) against temperature. Last column: width in the",
             "ground-state angle t0 = arccos(J/4|K|) between the two edges, divided by the",
             "low-temperature law 2 x_c sigma, sigma = 1/(2 sqrt|K| sin t0), x_c = 7.04612e-4",
             "    T        lower edge      upper edge      width        width(t0) / law"]
    xc = 7.04612e-4
    for T in (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.32, 0.34, 0.36, 0.38):
        e = plateau(T)
        if e is None:
            lines.append(f"  {T:.3f}   not found")
            continue
        t0 = [math.acos(1 / (4 * math.tan(math.radians(-v)))) for v in e]
        K = abs(math.sin(math.radians(0.5 * (e[0] + e[1])))) / T
        law = 2 * xc / (2 * math.sqrt(K) * math.sin(math.pi / 3))
        lines.append(f"  {T:.3f}   {e[0]:.7f}   {e[1]:.7f}   {e[1] - e[0]:.3e}    {abs(t0[0] - t0[1]) / law:.4f}")
        print(lines[-1], flush=True)
    sym = {"D": ".", "F": "F", "AN": "a", "C": "c", "L3": "3", "?": "?"}

    def scan(T, lo, hi, d):
        labs, found = boundaries(T, lo, hi, d, tol=1e-8)
        lines.append(f"T = {T:.4f}  " + "".join(sym[v] for v in labs))
        lines.append("            " + "; ".join(f"{a}|{b} {v:.6f}" for a, b, v in found))
        print(lines[-2] + "\n" + lines[-1], flush=True)
        return found

    lines += ["", "Top of the canted region (a antinematic, c canted, 3 L3, F ferromagnetic, . disordered)",
              "scan in phi from -38.5 to -33.5 in steps of 0.05, with the bisected boundaries"]
    for T in (0.36, 0.37, 0.38, 0.384, 0.388, 0.392, 0.396, 0.40, 0.41, 0.44, 0.48):
        scan(T, -38.5, -33.5, 0.05)
    lines += ["", "Lower meeting region: phi from -35.20 to -34.85 in steps of 0.005"]
    wc, wd = [], []
    for T in (0.3800, 0.3810, 0.3820, 0.3825, 0.3830, 0.3840):
        f = {(a, b): v for a, b, v in scan(T, -35.20, -34.85, 0.005)}
        if ("L3", "C") in f and ("C", "F") in f:
            wc.append((T, f[("C", "F")] - f[("L3", "C")], 0.5 * (f[("C", "F")] + f[("L3", "C")])))
        if ("L3", "D") in f and ("D", "F") in f:
            wd.append((T, f[("D", "F")] - f[("L3", "D")], 0.5 * (f[("D", "F")] + f[("L3", "D")])))
    if len(wc) >= 2 and len(wd) >= 2:
        (t1, w1, _), (t2, w2, p2) = wc[-2], wc[-1]
        tc = t2 + w2 * (t2 - t1) / (w1 - w2)
        (t3, w3, p3), (t4, w4, _) = wd[0], wd[1]
        td = t3 - w3 * (t4 - t3) / (w4 - w3)
        lines.append(f"the canted strip between L3 and F closes at T = {tc:.5f} (linear extrapolation of its "
                     f"width); the disordered strip opens at T = {td:.5f}; phi = {0.5 * (p2 + p3):.3f}")
    lines += ["", "Upper meeting region: phi from -36.20 to -35.90 in steps of 0.005"]
    rows = []
    for T in (0.3950, 0.3955, 0.3960, 0.3965, 0.3970):
        f = {(a, b): v for a, b, v in scan(T, -36.20, -35.90, 0.005)}
        if all(k in f for k in (("AN", "C"), ("C", "L3"), ("L3", "D"))):
            rows.append((T, f[("C", "L3")] - f[("AN", "C")], f[("L3", "D")] - f[("C", "L3")], f[("C", "L3")]))
    if len(rows) >= 2:
        (t1, c1, l1, _), (t2, c2, l2, p2) = rows[-2], rows[-1]
        lines.append(f"the canted strip between AN and L3 closes at T = {t2 + c2 * (t2 - t1) / (c1 - c2):.5f}; "
                     f"the L3 strip closes at T = {t2 + l2 * (t2 - t1) / (l1 - l2):.5f}; phi = {p2:.3f}")
    return lines


def _top_row(T):
    return T, boundaries(T, -38.5, -33.5, 0.05, tol=1e-8)[1]


def part_top():
    """Boundaries along phi on rows 0.001 apart in T across the top of the L3 band, for the
    figure (plot_top.py): results/top_rows.csv."""
    from multiprocessing import Pool
    Ts = [round(0.370 + 0.001 * i, 4) for i in range(33)]
    with Pool(8) as pool:
        rows = pool.map(_top_row, Ts)
    with (RESULTS_DIR / "top_rows.csv").open("w") as f:
        f.write("T,below,above,phi_deg\n")
        for T, found in rows:
            for a, b, v in found:
                f.write(f"{T:.4f},{a},{b},{v:.7f}\n")
    kinds = sorted({(a, b) for _, found in rows for a, b, _ in found})
    return [f"{len(rows)} rows from T = {Ts[0]} to {Ts[-1]} written to top_rows.csv",
            "boundary kinds: " + ", ".join(f"{a}|{b}" for a, b in kinds)]


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, fn in (("lowT", part_lowT), ("sink", part_sink), ("map", part_map),
                     ("top", part_top), ("widths", part_widths)):
        if what in (name, "all"):
            text = "\n".join(fn())
            (RESULTS_DIR / f"lockin_{name}.txt").write_text(text + "\n")
            print(text + "\n", flush=True)
