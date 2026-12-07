"""Critical lines of the disordered phase and the two points where the canted phase ends.

Lattice and order: b=3, d=3, decimation then bond moving (diamond lattice), as in mkflow "db".

Near these transitions the weight is a smooth function of the angle, so it is represented by its
eigenvalues (Fourier coefficients) c_n = f_n/f_0, n = 1..NC, and the renormalization is a map of
this vector. A fixed function is found by Newton's method, and its eigenvalues by diagonalizing
the derivative of the map. A relevant eigenvalue lambda gives the exponent y = ln lambda / ln 3.

Parts:
  lines   fixed functions of the D-F, D-AN and D-L3 transitions (critical points by bisection)
  points  the fixed functions M1 and M2 with two relevant eigenvalues, their positions in the
          plane (J, K) = (cos phi, sin phi)/T, and the phases found on a small circle around each

Run from the repository root:  python -m scripts.multicritical [lines|points|all]
"""
import math
import sys

import numpy as np

from .mkflow import bare, step
from .paths import RESULTS_DIR

N, NC = 3 * 2 ** 10, 120


def to_c(lu):
    c = np.fft.rfft(np.exp(lu)).real
    return c[1: NC + 1] / c[0]


def rg(c):
    """One renormalization of the coefficient vector c = (c_1 .. c_NC)."""
    full = np.zeros(N // 2 + 1)
    full[0] = 1.0
    full[1: NC + 1] = c
    u = np.fft.irfft(full, N) * N
    return to_c(step(np.log(u))[0])


def start(J, K, nit):
    """Coefficient vectors along the flow from the bare bond, and the fate: D, O (ordered), ?."""
    lu, _ = bare(J, K, N)
    out, fate = [], "?"
    for _ in range(nit):
        lu, _ = step(lu)
        out.append(to_c(lu))
        if lu.min() > math.log(0.7):
            fate = "D"
            break
        if lu.min() < -60:
            fate = "O"
            break
    return out, fate


def jacobian(c, h=1e-6):
    A = np.empty((NC, NC))
    for k in range(NC):
        e = np.zeros(NC)
        e[k] = h
        A[:, k] = (rg(c + e) - rg(c - e)) / (2 * h)
    return A


def fixed_function(c):
    """Newton's method for rg(c) = c. Returns (c, residual)."""
    for _ in range(30):
        g = rg(c) - c
        if np.abs(g).max() < 1e-14:
            break
        c = c - np.linalg.solve(jacobian(c) - np.eye(NC), g)
    return c, float(np.abs(rg(c) - c).max())


def spectrum(c):
    """Eigenvalues by decreasing modulus, and the left eigenvectors of the same order."""
    A = jacobian(c)
    w, vl = np.linalg.eig(A.T)
    order = np.argsort(-np.abs(w))
    return w[order], vl[:, order]


def describe(name, c, lines):
    w, vl = spectrum(c)
    rel = [v.real for v in w if abs(v) > 1]
    lines.append(f"{name}: c_1..c_6 = " + " ".join(f"{v:+.6f}" for v in c[:6])
                 + f";  largest |c_n| beyond n = 40: {np.abs(c[40:]).max():.1e}")
    lines.append("    eigenvalues: " + " ".join(f"{v.real:+.5f}" if abs(v.imag) < 1e-9 else f"{v:.4f}"
                                                 for v in w[:6]))
    lines.append("    relevant: " + ", ".join(f"lambda = {v:.5f}, y = {math.log(v) / math.log(3):.5f}, "
                                              f"1/y = {math.log(3) / math.log(v):.4f}" for v in rel))
    return w, vl


def critical_coupling(fl, lo, hi):
    """fl(x) -> fate; D at lo, ordered at hi."""
    while True:
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            return lo
        if fl(mid) == "D":
            lo = mid
        else:
            hi = mid


def part_lines():
    lines = ["PART 1. Critical lines of the disordered phase",
             f"(weights as {NC} eigenvalues c_n = f_n/f_0 on a grid of {N} angles)", ""]
    jc = critical_coupling(lambda x: start(x, 0.0, 200)[1], 0.3, 1.5)
    xy, res = fixed_function(start(jc, 0.0, 12)[0][-1])
    lines.append(f"D-F at K = 0: J_c = {jc:.10f}; Newton residual {res:.1e}")
    describe("fixed function XY", xy, lines)
    kc = critical_coupling(lambda x: start(0.0, -x, 200)[1], 0.3, 1.5)
    an, res = fixed_function(start(0.0, -kc, 12)[0][-1])
    lines.append(f"D-AN at J = 0: |K_c| = {kc:.10f}; Newton residual {res:.1e}")
    describe("fixed function", an, lines)
    lines.append(f"    it is the XY function of the variable 2t + 180 deg: max |c_2n - (-1)^n c_n(XY)| = "
                 f"{max(abs(an[2 * n - 1] - (-1) ** n * xy[n - 1]) for n in range(1, 20)):.1e}, "
                 f"largest odd coefficient {np.abs(an[0::2]).max():.1e}")
    for T in (0.384, 0.388, 0.392):
        fl = lambda p: start(math.cos(math.radians(p)) / T, math.sin(math.radians(p)) / T, 200)[1]
        right = {0.384: -35.09, 0.388: -35.2, 0.392: -35.3}[T]
        assert fl(right) == "D" and fl(-36.6) != "D"
        pc = critical_coupling(fl, right, -36.6)
        flow = start(math.cos(math.radians(pc)) / T, math.sin(math.radians(pc)) / T, 14)[0]
        l3, res = fixed_function(flow[-1])
        dev = max(abs(l3[3 * n - 1] - (-1) ** n * xy[n - 1]) for n in range(1, 20))
        others = max(abs(l3[k]) for k in range(NC) if (k + 1) % 3)
        lines.append(f"D-L3 at T = {T}: phi_c = {pc:.9f}; the flow on the boundary runs into the XY function "
                     f"of the variable 3t + 180 deg: max |c_3n - (-1)^n c_n(XY)| = {dev:.1e}, "
                     f"largest other coefficient {others:.1e}")
    lines.append("so the D-F, D-AN and D-L3 transitions share one fixed function and one exponent.")
    return lines


def locate(cstar, vl, phi, T, lines):
    """Point of the plane whose flow runs into the fixed function cstar: Newton's method on the
    two relevant components after n steps, n increased in stages."""
    L = vl[:, :2].real

    def g(p, n):
        c = start(math.cos(math.radians(p[0])) / p[1], math.sin(math.radians(p[0])) / p[1], n)[0]
        return L.T @ (c[-1] - cstar) if len(c) == n else None

    lam = 2.7
    p = np.array([phi, T])
    for n in (5, 7, 9, 11, 13, 15, 17, 19, 21):
        for _ in range(8):
            g0 = g(p, n)
            if g0 is None:
                break
            h = 1e-5 / lam ** n
            Jm = np.column_stack([(g(p + d, n) - g(p - d, n)) / (2 * h)
                                  for d in (np.array([h, 0.0]), np.array([0.0, h]))])
            dp = np.linalg.solve(Jm, g0)
            p = p - dp
            if np.abs(dp).max() < 1e-15:
                break
        lines.append(f"      after matching at step {n:2d}: phi = {p[0]:.12f}, T = {p[1]:.12f}")
    return p


def around(p, radius, npts=96):
    """Phases on a circle around p; the T axis is stretched by 30 (degrees per unit of T)."""
    from .lockin import at
    labs = []
    for k in range(npts):
        a = 2 * math.pi * k / npts
        labs.append(at(p[0] + radius * math.cos(a), p[1] + radius * math.sin(a) / 30)[0])
    return labs


def part_points():
    lines = ["PART 2. The two points where the canted phase ends", ""]
    sym = {"D": ".", "F": "F", "AN": "a", "C": "c", "L3": "3", "?": "?"}
    guesses = {"M1": (-35.0426384, 0.3826004), "M2": (-36.0401207, 0.3961858228)}
    for name, (phi, T) in guesses.items():
        flow = start(math.cos(math.radians(phi)) / T, math.sin(math.radians(phi)) / T, 9)[0]
        c, res = fixed_function(flow[-1])
        lines.append(f"{name}: Newton's method started from the flow near ({phi}, {T}), residual {res:.1e}")
        w, vl = describe(f"fixed function {name}", c, lines)
        rel = sorted((v.real for v in w if abs(v) > 1), reverse=True)
        if len(rel) == 2:
            lines.append(f"    two relevant eigenvalues; ratio of the exponents y_1/y_2 = "
                         f"{math.log(rel[0]) / math.log(rel[1]):.4f}")
        lines.append("    position in the plane:")
        p = locate(c, vl, phi, T, lines)
        J, K = math.cos(math.radians(p[0])) / p[1], math.sin(math.radians(p[0])) / p[1]
        lines.append(f"    {name} = (phi, T) = ({p[0]:.9f}, {p[1]:.10f}),  (J, K) = ({J:.7f}, {K:.7f});  "
                     f"other order: (J, K)/9 = ({J / 9:.7f}, {K / 9:.7f})")
        flow = start(J, K, 40)[0]
        dist = [float(np.abs(v - c).max()) for v in flow]
        lines.append("    distance of the flow from the fixed function, steps 4, 8, 12, 16, 20: "
                     + " ".join(f"{dist[i]:.1e}" for i in (3, 7, 11, 15, 19) if i < len(dist)))
        for radius in (0.02, 0.005):
            labs = around(p, radius)
            lines.append(f"    phases on a circle of radius {radius} deg (96 points, counterclockwise from "
                         f"+phi): " + "".join(sym[v] for v in labs))
        print("\n".join(lines[-14:]), flush=True)
    return lines


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, fn in (("lines", part_lines), ("points", part_points)):
        if what in (name, "all"):
            text = "\n".join(fn())
            (RESULTS_DIR / f"multicritical_{name}.txt").write_text(text + "\n")
            print(text + "\n", flush=True)
