"""Strong-coupling recursions at the two low-temperature boundaries of the canted phase.

Lattice and order: b=3, d=3, decimation then bond moving (diamond lattice), as in mkflow "db".

At low temperature the bond weight near a boundary of the canted phase is a narrow structure, the
angle becomes a variable on the real line, and the recursion commutes with dilations of that
variable. The scale is therefore fixed at every step, and the product of the scale factors gives
the physical angle. On each boundary the flow runs into an unstable fixed shape. Its relevant
eigenvalue lambda and its scale factor rho per step give
    nu   = ln b / ln lambda                (correlation length),
    beta = ln(1/rho) / ln lambda           (canting angle, measured from the neighbouring phase).

F side (class Ferro).  Near J = 4|K|:
    ln u(t) = -x^4 + r x^2,   x = (|K|/2)^(1/4) t,   r = (4|K| - J) / sqrt(2|K|),
    p'(x) = [ (p * p * p)(x) ]^9                     (* is convolution).
    The weight is even in x. This is enforced at every step: an odd perturbation exp(c x) is
    reproduced exactly by the recursion with c' = 9 rho c, so rounding errors would otherwise grow
    by 7.6 per step and take over after about 17 steps.
    Scale: the peak is put at x = 1.  Law of the boundary: J_c = 4|K| - r_c sqrt(2|K|).

AN side (class Antinematic).  Near J = 0 the weight has peaks at +-(90 degrees - e), e = J/(4|K|),
of width 1/(2 sqrt|K|). With y = (t - 90 degrees) * 2 sqrt|K| the shape around +90 degrees is
P(y) and the shape around -90 degrees is P(-y). Three steps of +-90 degrees end at +-90 degrees:
    P'(y) = [ 3 (P * P * Pr)(y) + (Pr * Pr * Pr)(y) ]^9,   Pr(y) = P(-y).
    Start: P(y) = exp(-(y + a)^2 / 2),  a = J / (2 sqrt|K|).
    Scale: unit curvature at the maximum; a_n is the peak position in these units.
    Law of the boundary: J_c = 2 a_c sqrt|K|.

Each part ends with a comparison against the full recursion on the angle grid at finite |K|.

Run from the repository root:  python -m scripts.boundary_scaling [fc|an|all]
"""
import math
import sys

import numpy as np

from .mkflow import bare, step as grid_step
from .paths import RESULTS_DIR

B, M = 3, 9


def refine(f, j, h, lo=0):
    """Maximum of f near grid index j: (offset from grid point j, value, -f'') from a
    least-squares polynomial of degree 6 over about +-0.15 widths. lo: lowest index to use."""
    c3 = -(f[j - 1] - 2 * f[j] + f[j + 1]) / h ** 2
    half = int(min(60, max(3, 0.15 / (h * math.sqrt(max(c3, 1e-300))))))
    half = min(half, j - lo, f.size - 1 - j)
    if half < 3:                                         # too close to the edge: parabola
        a, c0, c = f[j - 1], f[j], f[j + 1]
        den = a - 2 * c0 + c
        return 0.5 * (a - c) / den * h, c0 - 0.125 * (a - c) ** 2 / den, -den / h ** 2
    t = np.arange(-half, half + 1) * h
    pol = np.polynomial.Polynomial.fit(t, f[j - half: j + half + 1], 6)
    d1, d2 = pol.deriv(1), pol.deriv(2)
    x = 0.0
    for _ in range(30):
        dx = d1(x) / d2(x)
        x -= dx
        if abs(dx) < 1e-15 * h:
            break
    if abs(x) > half * h:                                # Newton left the window: parabola
        a, c0, c = f[j - 1], f[j], f[j + 1]
        den = a - 2 * c0 + c
        return 0.5 * (a - c) / den * h, c0 - 0.125 * (a - c) ** 2 / den, -den / h ** 2
    return float(x), float(pol(x)), float(-d2(x))


def resample(xs, x0, h, f):
    """f given on the uniform grid x0 + i h, evaluated at xs with the cubic through 4 points."""
    t = (xs - x0) / h
    i = np.clip(np.floor(t).astype(int), 1, f.size - 3)
    u = t - i
    return (-u * (u - 1) * (u - 2) / 6 * f[i - 1] + (u + 1) * (u - 1) * (u - 2) / 2 * f[i]
            - (u + 1) * u * (u - 2) / 2 * f[i + 1] + (u + 1) * u * (u - 1) / 6 * f[i + 2])


def floor(lq):
    """Below exp(-300) of the maximum the convolution is rounding noise; make it a flat floor."""
    return np.maximum(lq, lq.max() - 300.0)


class Line:
    def __init__(self, X, N):
        self.X, self.N = X, N
        self.x = np.linspace(-X, X, N)
        self.h = 2 * X / (N - 1)
        self.L = B * N - (B - 1)
        self.size = 1 << int(math.ceil(math.log2(self.L)))
        self.j0 = self.L // 2
        self.xq = np.linspace(-B * X, B * X, self.L)


class Ferro(Line):
    """Even double-peak weight on the line; peak kept at x = 1."""

    def step(self, lp):
        """Returns (new log weight, peak position before rescaling, barrier ln p(peak)/p(0));
        (None, 0, 0) if the two peaks have merged at x = 0."""
        q = np.fft.irfft(np.fft.rfft(np.exp(lp), self.size) ** B, self.size)[: self.L]
        q = 0.5 * (q + q[::-1])                          # exact reflection symmetry
        lq = floor(M * np.log(np.clip(q, 1e-300, None)))
        j = self.j0 + int(np.argmax(lq[self.j0:]))
        if j - self.j0 < 3:
            return None, 0.0, 0.0
        dx, top, _ = refine(lq, j, self.h, lo=self.j0)
        xm = self.xq[j] + dx
        return resample(self.x * xm, -B * self.X, self.h, lq) - top, xm, top - lq[self.j0]

    def start(self, r):
        xm0 = math.sqrt(r / 2)
        xx = self.x * xm0
        return -xx ** 4 + r * xx ** 2 - r * r / 4, xm0

    def trajectory(self, r, nit=90, stop=100.0):
        """Phase reached from p0 = exp(-x^4 + r x^2), barriers, scale factors (first: start)."""
        lp, xm0 = self.start(r)
        bars, facs = [], [xm0]
        for _ in range(nit):
            lp, xm, bar = self.step(lp)
            if lp is None:
                return "F", bars, facs
            bars.append(bar)
            facs.append(xm)
            if bar > stop:
                return "C", bars, facs
        return "?", bars, facs

    def critical(self):
        lo, hi = 0.5, 6.0
        while True:
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                return lo, hi
            if self.trajectory(mid)[0] == "F":
                lo = mid
            else:
                hi = mid

    def angle(self, r):
        """Limiting peak position, in the variable x of the start, for r on the canted side."""
        lp, pos = self.start(r)
        left = None # steps left once the barrier is high
        for _ in range(300):
            lp, xm, bar = self.step(lp)
            if lp is None:
                return 0.0
            pos *= xm
            if left is None and bar > 100:
                left = 8
            if left is not None:
                left -= 1
                if left == 0 or abs(xm - 1) < 1e-12:
                    return pos
        return 0.0


class Antinematic(Line):
    """Shape around +90 degrees; unit curvature at the maximum."""

    def step(self, lp):
        """Returns (new log weight, peak position in the new units, scale factor)."""
        p = np.exp(lp)
        fp, fr = np.fft.rfft(p, self.size), np.fft.rfft(p[::-1], self.size)
        v = np.fft.irfft(3 * fp * fp * fr + fr ** 3, self.size)[: self.L]
        lq = floor(M * np.log(np.clip(v, 1e-300, None)))
        j = int(np.argmax(lq))
        dx, top, curv = refine(lq, j, self.h)
        s = 1 / math.sqrt(curv)
        return resample(self.x * s, -B * self.X, self.h, lq) - top, (self.xq[j] + dx) / s, s

    def trajectory(self, a0, nit=90):
        """Phase reached from P0 = exp(-(y + a0)^2/2), peak positions, scale factors."""
        lp = -0.5 * (self.x + a0) ** 2
        pos, facs = [], []
        for _ in range(nit):
            lp, a, s = self.step(lp)
            pos.append(a)
            facs.append(s)
            if abs(a) < 1e-3:
                return "AN", pos, facs
            if abs(a) > 0.2 * self.X:
                return "C", pos, facs
        return "?", pos, facs

    def critical(self):
        lo, hi = 0.05, 5.0
        while True:
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                return lo, hi
            if self.trajectory(mid)[0] == "AN":
                lo = mid
            else:
                hi = mid

    def angle(self, a0, trace=False):
        """Limiting distance of the peak from 90 degrees, in the units of the start. The peak is
        followed until it reaches 0.7 of the window; trace=True returns all values on the way."""
        lp = -0.5 * (self.x + a0) ** 2
        scale, vals = 1.0, []
        for _ in range(300):
            lp, a, s = self.step(lp)
            scale *= s
            if abs(a) < 1e-3:
                return [] if trace else 0.0
            if abs(a) > 6:
                vals.append(abs(a) * scale)
            if abs(a) > 0.7 * self.X / math.sqrt(3):
                break
        return vals if trace else vals[-1]


def fixed_numbers(lo_run, hi_run, key):
    """From the two trajectories that bracket the separatrix: value of series `key` (0 or 1) at
    the fixed shape and the leading irrelevant eigenvalue (rate of approach to that value)."""
    a, b = np.array(lo_run[key]), np.array(hi_run[key])
    n = min(a.size, b.size)
    diff = np.abs(b[:n] - a[:n])
    first = min(i for i in range(n) if diff[i] > 1e-9) # last step before the two runs separate
    star = 0.5 * (a[first] + b[first])
    conv = np.abs(a[:first] - star)
    irr = [conv[i + 1] / conv[i] for i in range(1, first - 1) if conv[i + 1] > 3e-9]
    return float(star), (float(np.mean(irr[-3:])) if len(irr) >= 3 else float("nan"))


def eigenvalue(run, crit, key, delta=1e-8):
    """Relevant eigenvalue: two flows are started at crit (1 +- delta); the difference of their
    series `key` grows by the eigenvalue per step. Ratios are taken while the difference is
    between 1e-5 and 3e-3: transients have died out and the terms of second order cancel."""
    up, dn = np.array(run(crit * (1 + delta))[key]), np.array(run(crit * (1 - delta))[key])
    n = min(up.size, dn.size)
    diff = np.abs(up[:n] - dn[:n])
    return [float(diff[i] / diff[i - 1]) for i in range(1, n) if diff[i - 1] > 1e-5 and diff[i] < 3e-3]


# ---------------------------------------------------------------------------------------------
# full recursion on the angle grid, for comparison

def grid_peak(lu):
    """Highest maximum of the weight in (0, 180 degrees): (angle in radians, curvature)."""
    n = lu.size
    half = lu[: n // 2 + 1]
    j = int(np.argmax(half))
    if j < 3 or j > n // 2 - 3:
        return 2 * math.pi * j / n, float("nan")
    h = 2 * math.pi / n
    dx, _, curv = refine(half, j, h)
    return j * h + dx, curv


def grid_fc_phase(J, K, n, nit=90):
    lu, _ = bare(J, K, n)
    for _ in range(nit):
        lu, _ = grid_step(lu)
        if int(np.argmax(lu[: n // 2])) < 3:
            return "F"
        if lu[0] < -100:
            return "C"
    return "?"


def grid_an_phase(J, K, n, nit=60):
    lu, _ = bare(J, K, n)
    for _ in range(nit):
        lu, _ = grid_step(lu)
        t, curv = grid_peak(lu)
        a = abs(t - math.pi / 2) * math.sqrt(curv)
        if a < 1e-3:
            return "AN"
        if a > 6:
            return "C"
    return "?"


def grid_critical(phase, inner, K, lo, hi, n, tol):
    """Bisection in J at fixed K; `inner` is the label of the phase at lo."""
    assert phase(lo, K, n) == inner and phase(hi, K, n) != inner
    while hi - lo > tol * max(abs(hi), 1e-300):
        mid = 0.5 * (lo + hi)
        if phase(mid, K, n) == inner:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def grid_sink_angle(J, K, n, nit=60):
    """Angle of the canted sink in radians: peak position once it has stopped moving, read while
    the peak is still resolved by the grid."""
    lu, _ = bare(J, K, n)
    h = 2 * math.pi / n
    last, t = None, float("nan")
    for _ in range(nit):
        lu, _ = grid_step(lu)
        t, curv = grid_peak(lu)
        if not curv * h * h < 0.05: # narrower than about 4 grid steps
            return last if last is not None else t
        if last is not None and abs(t - last) < 1e-10:
            return t
        last = t
    return t


# ---------------------------------------------------------------------------------------------

def part_fc():
    lines = ["PART 1. Boundary between the ferromagnetic and the canted phase",
             "recursion p' = [(p*p*p)]^9 on the line, even weights, peak at x = 1", "",
             "Convergence in the window X and the number of points N",
             "    X      N        r_c            barrier        rho            lambda    irrelevant"]
    table = []
    for X, N in ((5.0, 4001), (5.0, 8001), (5.0, 16001), (8.0, 12801), (3.5, 5601)):
        F = Ferro(X, N)
        lo, hi = F.critical()
        rl, rh = F.trajectory(lo), F.trajectory(hi)
        bar, irr = fixed_numbers(rl[1:], rh[1:], 0)
        rho, _ = fixed_numbers((rl[1], rl[2][1:]), (rh[1], rh[2][1:]), 1)
        lam = float(np.mean(eigenvalue(F.trajectory, lo, 1)))
        table.append((X, N, lo, bar, rho, lam, irr))
        lines.append(f"  {X:4.1f} {N:6d}   {lo:.10f}   {bar:.10f}   {rho:.10f}   {lam:.5f}   {irr:.4f}")
    _, _, rc, bar, rho, lam, irr = table[2]
    beta, nu = math.log(1 / rho) / math.log(lam), math.log(B) / math.log(lam)
    lines += ["", "growth per step of the difference of two flows started at r_c (1 +- 1e-8): "
              + " ".join(f"{v:.5f}" for v in eigenvalue(Ferro(5.0, 16001).trajectory, rc, 1)),
              f"critical r of the family exp(-x^4 + r x^2):   r_c = {rc:.7f}",
              f"barrier ln p(peak)/p(0) of the fixed shape:    {bar:.6f}",
              f"peak position multiplies per step by           rho = {rho:.7f}",
              f"relevant eigenvalue                            lambda = {lam:.5f}",
              f"leading irrelevant eigenvalue                  {irr:.3f}",
              f"odd perturbation exp(c x): eigenvalue 9 rho =  {9 * rho:.4f}",
              f"tail of the fixed shape: ln p ~ -|x|^alpha,    alpha = 3 ln 3 / ln(3/rho) = "
              f"{3 * math.log(3) / math.log(3 / rho):.4f}",
              f"nu = ln 3 / ln lambda =                        {nu:.5f}",
              f"beta = ln(1/rho) / ln lambda =                 {beta:.5f}",
              "",
              "Canting angle measured directly: limiting peak position x* for r = r_c (1 + eps)",
              "(eps divided by lambda at each line; the ratio of successive x* must tend to rho)",
              "      eps            x*           ratio       x* / eps^beta"]
    F = Ferro(5.0, 16001)
    lo, hi = F.critical()
    rcF = 0.5 * (lo + hi)
    prev = None
    for k in range(0, 15):
        eps = 0.3 / lam ** k
        xs = F.angle(rcF * (1 + eps))
        lines.append(f"   {eps:.4e}   {xs:.8f}   " + (f"{xs / prev:.6f}" if prev else "        ")
                     + f"    {xs / eps ** beta:.6f}")
        prev = xs
    lines += ["", "The amplitude x* / eps^beta inside one period (it is periodic in ln eps with",
              "period ln lambda):"]
    amp = []
    for i in range(8):
        eps = 1e-4 * lam ** (i / 8)
        amp.append(F.angle(rcF * (1 + eps)) / eps ** beta)
    lines.append("   " + " ".join(f"{v:.6f}" for v in amp)
                 + f"     spread {(max(amp) - min(amp)) / np.mean(amp):.2e}")
    slope = []
    for e1, e2 in ((1e-1, 1e-2), (1e-2, 1e-3), (1e-3, 1e-5), (1e-5, 1e-8)):
        slope.append(math.log(F.angle(rcF * (1 + e1)) / F.angle(rcF * (1 + e2))) / math.log(e1 / e2))
    lines.append("slope of ln x* against ln eps between eps = 1e-1, 1e-2, 1e-3, 1e-5, 1e-8: "
                 + " ".join(f"{v:.4f}" for v in slope))

    lines += ["", "Comparison with the full recursion on the angle grid (2^18 points)",
              "law: J_c = 4|K| - r_c sqrt(2|K|);  angle = (2/|K|)^(1/4) x*(eps),"
              "  eps = (4|K| - J)/(4|K| - J_c) - 1"]
    n = 2 ** 18
    for K in (-5.0, -20.0, -80.0, -320.0, -1280.0):
        jc = grid_critical(grid_fc_phase, "C", K, 2.0 * abs(K), 4.0 * abs(K), n, 1e-11)
        lines.append(f"K = {K:7.1f}: J_c = {jc:.6f}   (4|K| - J_c)/sqrt(2|K|) = "
                     f"{(4 * abs(K) - jc) / math.sqrt(2 * abs(K)):.5f}   (law {rc:.5f})")
        if K in (-80.0, -1280.0):
            for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
                J = 4 * abs(K) - (4 * abs(K) - jc) * (1 + eps)
                got = grid_sink_angle(J, K, n)
                want = (2 / abs(K)) ** 0.25 * F.angle(rcF * (1 + eps))
                lines.append(f"      eps = {eps:.0e}: sink angle {math.degrees(got):9.5f} deg, "
                             f"scaling form {math.degrees(want):9.5f} deg, ratio {got / want:.5f}")
    return lines


def part_an():
    lines = ["PART 2. Boundary between the antinematic and the canted phase",
             "recursion P' = [3 P*P*Pr + Pr*Pr*Pr]^9 on the line, unit curvature at the maximum", "",
             "Convergence in the window X and the number of points N",
             "    X      N        a_c            a*             rho            lambda    irrelevant"]
    table = []
    for X, N in ((30.0, 6001), (30.0, 12001), (30.0, 24001), (60.0, 24001), (20.0, 8001)):
        A = Antinematic(X, N)
        lo, hi = A.critical()
        rl, rh = A.trajectory(lo), A.trajectory(hi)
        astar, irr = fixed_numbers(rl[1:], rh[1:], 0)
        rho, _ = fixed_numbers(rl[1:], rh[1:], 1)
        lam = float(np.mean(eigenvalue(A.trajectory, lo, 1)))
        table.append((X, N, lo, astar, rho, lam, irr))
        lines.append(f"  {X:4.1f} {N:6d}   {lo:.10f}   {astar:.10f}   {rho:.10f}   {lam:.5f}   {irr:.4f}")
    _, _, ac, astar, rho, lam, irr = table[1]
    beta, nu = math.log(1 / rho) / math.log(lam), math.log(B) / math.log(lam)
    lines += ["", "growth per step of the difference of two flows started at a_c (1 +- 1e-8): "
              + " ".join(f"{v:.5f}" for v in eigenvalue(Antinematic(30.0, 12001).trajectory, ac, 1)),
              f"critical a of the family exp(-(y + a)^2/2):    a_c = {ac:.7f}",
              f"peak position over width at the fixed shape:   a* = {abs(astar):.6f}",
              f"width multiplies per step by                   rho = {rho:.7f}",
              f"relevant eigenvalue                            lambda = {lam:.5f}",
              f"leading irrelevant eigenvalue                  {irr:.3f}",
              f"nu = ln 3 / ln lambda =                        {nu:.5f}",
              f"beta = ln(1/rho) / ln lambda =                 {beta:.5f}",
              "",
              "Deviation from 90 degrees measured directly: limiting distance e* of the peak from",
              "90 degrees for a = a_c (1 + eps), in units of the starting width",
              "(eps divided by lambda at each line; the ratio of successive e* must tend to rho)",
              "      eps            e*           ratio       e* / eps^beta"]
    A = Antinematic(60.0, 24001)
    lo, hi = A.critical()
    acA = 0.5 * (lo + hi)
    prev = None
    for k in range(0, 13):
        eps = 0.3 / lam ** k
        es = A.angle(acA * (1 + eps))
        lines.append(f"   {eps:.4e}   {es:.8f}   " + (f"{es / prev:.6f}" if prev else "        ")
                     + f"    {es / eps ** beta:.6f}")
        prev = es
    amp = []
    for i in range(8):
        eps = 1e-3 * lam ** (i / 8)
        amp.append(A.angle(acA * (1 + eps)) / eps ** beta)
    lines += ["", "The amplitude e* / eps^beta inside one period of ln eps:",
              "   " + " ".join(f"{v:.6f}" for v in amp)
              + f"     spread {(max(amp) - min(amp)) / np.mean(amp):.2e}"]

    lines += ["", "Comparison with the full recursion on the angle grid (2^20 points)",
              "law: J_c = 2 a_c sqrt|K|;  90 degrees - angle = e*(eps) / (2 sqrt|K|),"
              "  eps = J/J_c - 1"]
    n = 2 ** 20
    for K in (-5.0, -20.0, -80.0, -320.0):
        jc = grid_critical(grid_an_phase, "AN", K, 0.1 * math.sqrt(abs(K)),
                           3.0 * math.sqrt(abs(K)), n, 1e-7)
        lines.append(f"K = {K:7.1f}: J_c = {jc:.6f}   J_c/(2 sqrt|K|) = "
                     f"{jc / (2 * math.sqrt(abs(K))):.5f}   (law {ac:.5f})")
        if K in (-20.0, -320.0):
            for eps in (3e-1, 1e-1, 1e-2, 1e-3):
                got = math.pi / 2 - grid_sink_angle(jc * (1 + eps), K, n)
                want = A.angle(acA * (1 + eps)) / (2 * math.sqrt(abs(K)))
                lines.append(f"      eps = {eps:.0e}: 90 deg - sink angle {math.degrees(got):9.5f} deg, "
                             f"scaling form {math.degrees(want):9.5f} deg, ratio {got / want:.5f}")
    return lines


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, fn in (("fc", part_fc), ("an", part_an)):
        if what in (name, "all"):
            text = "\n".join(fn())
            (RESULTS_DIR / f"boundary_{name}.txt").write_text(text + "\n")
            print(text + "\n", flush=True)
