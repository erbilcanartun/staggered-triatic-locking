"""AN3 as the disordered phase of the three-state Potts antiferromagnet as the branch number m varies.

At a bare minimum of 60 degrees, rotating one sublattice by 180 degrees maps the ground states to
proper three-colourings. For zero-width peaks at +-60 and 180 degrees, the relative height w of
the 180-degree peak obeys the reduced map
    w' = [(2 + 6w + w^3) / (3 + 3w + 3w^2)]^m ,
the Potts recursion t' = t^3 with t = (w - 1)/(w + 2), followed by the m-th power. For b = 3 it
has no fixed point in (0, 1) below m_c = 9.2511 (w flows to 1: AN3) and a stable fixed point w*
above (Potts order: a canted sink that passes through 60 degrees without a plateau).

Part `map`: m_c, w*(m). Part `scan T lo hi k nit m1,m2,...`: full angular recursion on a periodic
grid (b = 3, decimation then bond moving, continuous m), dominant angle t*, height h_pi of the
180-degree sector relative to the 60-degree sector, and its mass f_pi. Rows locked at exactly
60.0000 with h_pi = w* < 1 are grid pinning: their phi-width halves when the grid is doubled.
Part `trace`: step-by-step h_pi against the reduced map at the 60-degree crossing.
"""
import math
import os
import sys

import numpy as np

N = int(os.environ.get("NGRID", "245760"))  # divisible by 6
TH = 2 * np.pi * np.arange(N) / N
DEG = np.degrees(TH)


def wmap(w, m):
    return ((2 + 6 * w + w ** 3) / (3 + 3 * w + 3 * w * w)) ** m


def wstar(m, nit=2000):
    w = 0.0
    for _ in range(nit):
        w = wmap(w, m)
    return w


def saddle_node(b=3):
    """Return (m_c, w_c) by minimizing m(w) along the nontrivial fixed-point curve."""
    def exponent(w):
        tau = ((w - 1) / (w + 2)) ** b
        return math.log(w) / math.log1p(3 * tau / (1 - tau))

    lo, hi = 1e-6, 0.4
    while hi - lo > 1e-9:
        a, c = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        if exponent(a) < exponent(c):
            hi = c
        else:
            lo = a
    wc = (lo + hi) / 2
    return exponent(wc), wc


def bottleneck():
    """Passage-time coefficient, detuning multiplier and predicted slope for b=3."""
    mc, wc = saddle_node()
    a = -wc * math.log(wc) / mc
    h = 1e-5
    c = (wmap(wc + h, mc) - 2 * wc + wmap(wc - h, mc)) / (2 * h * h)
    passage = math.pi / math.sqrt(a * c)
    growth = math.sqrt(mc / 3) * (1 - wc) ** 2 / (1 + wc + wc ** 2)
    return passage, growth, passage * math.log(growth)


def step(lu, m, b=3):
    c = np.fft.rfft(np.exp(lu)).real / N
    v = np.clip(np.fft.irfft(c ** b, n=N) * N, 1e-300, None)
    lv = np.log(v)
    lw = m * (lv - lv.max())
    lw = 0.5 * (lw + np.roll(lw[::-1], 1))  # u(t) = u(-t)
    return lw - lw.max()


def measure(lu):
    s1 = (DEG > 0) & (DEG < 120)
    s3 = (DEG >= 120) & (DEG <= 240)
    i = int(np.argmax(np.where(s1, lu, -np.inf)))
    a, c0, c = lu[i - 1], lu[i], lu[i + 1]
    den = a - 2 * c0 + c
    sh = 0.5 * (a - c) / den if den < 0 else 0.0
    u = np.exp(lu)
    return 360.0 * (i + sh) / N, float(np.exp(lu[s3].max() - lu[s1].max())), float(u[s3].sum() / u.sum())


def run(phi, T, m, nit, trace=False):
    J, K = np.cos(np.radians(phi)) / T, np.sin(np.radians(phi)) / T
    lu = J * np.cos(TH) + K * np.cos(2 * TH)
    lu -= lu.max()
    tr = []
    for _ in range(nit):
        lu = step(lu, m)
        if trace:
            tr.append(measure(lu))
    return measure(lu), tr


def part_map():
    for b in (3, 5):
        mc, wc = saddle_node(b)
        print(f"b={b}: m_c = {mc:.6f}, w_c = {wc:.6f}, d_c = {1 + math.log(mc) / math.log(b):.6f}")
    passage, growth, slope = bottleneck()
    print(f"b=3: passage-time coefficient {passage:.5f}, detuning multiplier {growth:.6f}, slope {slope:.6f}")
    for m in (9.0, 9.2, 9.3, 9.5, 10.0):
        w = wstar(m)
        print(f"m = {m:5.2f}: w after 2000 steps from 0 = {w:.7f} ({'AN3' if w > 0.999 else 'Potts-ordered'})")


def part_scan(T, lo, hi, k, nit, ms):
    with np.errstate(over="ignore"):
        for m in ms:
            print(f"# T={T} m={m} nit={nit} N={N}")
            for phi in np.linspace(lo, hi, k):
                (t, h, f), _ = run(phi, T, m, nit)
                print(f"{phi:11.5f} t*={t:9.4f} h_pi={h:.4e} f_pi={f:.5f}")
            sys.stdout.flush()


def part_trace():
    for m, phi in ((9.0, -33.69), (9.5, -33.617), (10.0, -33.5555)):
        _, tr = run(phi, 0.30, m, 30, trace=True)
        w = tr[2][1]
        row = []
        for n, (_, h, _) in enumerate(tr):
            if n > 2:
                w = wmap(w, m)
            if n < 4 or n % 3 == 2:
                row.append(f"{n + 1}:{h:.4f}/{w:.4f}")
        print(f"m={m} phi={phi} T=0.30 step:full/map  " + " ".join(row))


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "map":
        part_map()
    elif part == "scan":
        a = sys.argv[2:]
        part_scan(float(a[0]), float(a[1]), float(a[2]), int(a[3]), int(a[4]),
                  [float(x) for x in a[5].split(",")])
    elif part == "trace":
        part_trace()
