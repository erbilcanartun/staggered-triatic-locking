"""Five-bond diamond lattice and the mirror symmetry of odd series lengths.

The difference in branch number is tested with the sharp-peak recursion and with the
periodic angular grid at finite coupling.
"""
import math

import numpy as np

from .mkflow import bare, main_peaks, step
from .paths import RESULTS_DIR


def series(w, b, cyclic):
    """b-fold convolution in integer heights, then restriction or reduction modulo len(w)."""
    v = w
    for _ in range(b - 1):
        v = np.convolve(v, w)
    offset = (b - 1) * (w.size // 2)
    if cyclic:
        folded = np.zeros_like(w)
        np.add.at(folded, (np.arange(v.size) - offset) % w.size, v)
        v = folded
    else:
        v = v[offset:offset + w.size]
    # The interval is centred at zero. On an even ring reflect the index modulo its size.
    return (v + (np.roll(v[::-1], 1) if w.size % 2 == 0 else v[::-1])) / 2


def counts(b, d, width, cyclic, order="db", steps=18):
    """Return normalized endpoint counts and log maximum per original site in the bulk convention."""
    m = b ** (d - 1)
    density = (b - 1) / (b*m - 1) * (m if order == "db" else 1)
    w = np.zeros(width, dtype=np.longdouble)
    mid = width // 2
    w[[mid-1, mid+1]] = 1
    log_count = np.longdouble(0)
    volume = np.longdouble(1)
    for _ in range(steps):
        volume *= b*m
        v = series(w if order == "db" else w**m, b, cyclic)
        top = v.max()
        power = m if order == "db" else 1
        log_count += power * np.log(top) / volume
        w = (v / top)**power
    lower = log_count / density
    upper = lower + np.log(w.sum()) / (volume * density)
    return w, lower, upper


def detuning(w, q, b, m):
    """Largest linear multiplier of mirror-odd peak shifts in units of peak width."""
    # Index zero is now residue zero. Each ordered path shifts by the sum of
    # its constituent shifts. All convoluted Gaussian components have equal width.
    w = np.roll(w, -q).astype(float)
    kernel = np.fft.fft(w)**(b-1)
    denom = np.fft.ifft(kernel * np.fft.fft(w)).real
    reps = np.arange(1, q, 2)
    matrix = np.empty((len(reps), len(reps)))
    for col, r in enumerate(reps):
        shift = np.zeros(2*q)
        shift[r], shift[-r] = 1, -1
        weighted = np.fft.fft(w * shift)
        matrix[:, col] = b*np.fft.ifft(kernel * weighted).real[reps] / denom[reps]
    return math.sqrt(m/b) * max(abs(np.linalg.eigvals(matrix)))


def commensurate():
    rows = ["Aligned T=0 starts, b=5, d=3, db. Weights at odd multiples in residue order.",
            "angle  step    w1 w3 ... (residues modulo 2q)    count/site"]
    for angle, q in ((90, 2), (60, 3), (45, 4), (36, 5), (72, 5), (30, 6)):
        for n in (1, 5, 20, 40):
            w, s, _ = counts(5, 3, 2*q, True, steps=n)
            weights = w[(q + np.arange(1, 2*q, 2)) % (2*q)]
            rows.append(f"{angle:5} {n:5} " + " ".join(f"{x:.9g}" for x in weights) + f"   {s:.12f}")
        rows.append(f"  detuning multiplier in peak widths: {detuning(w, q, 5, 25):.9g}")
    return rows


def peaks(lu, floor=1e-10):
    return " ".join(f"{a:.5f}/{v:.4g}" for a, v in main_peaks(lu, floor) if a >= -1e-7)


def angular_flows():
    rows = ["Independent circle flows, d=3. Nonnegative peak angle (deg) / weight.",
            "Mirror symmetry at b=3, T=0.34: start separately at (J,K) and (-J,K)."]
    for phi in (-34.5, -34.0, 0.0, 70.0):
        J, K = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))]) / .34
        n = 61440
        pos, _ = bare(J, K, n)
        neg, _ = bare(-J, K, n)
        err = 0
        for _ in range(14):
            pos, _ = step(pos)
            neg, _ = step(neg)
            err = max(err, np.max(abs(np.roll(np.exp(pos), n//2) - np.exp(neg))))
        spec = np.fft.rfft(np.exp(neg)).real
        rows.append(f"phi(+J)={phi:.1f} negative J peaks {peaks(neg)}; max mirror error {err:.3g};"
                    f" f1..6/f0 {np.round(spec[1:7]/spec[0],6)}")
    rows += ["b=5: |K|=200 and J=4|K| cos(t0); db and bd at (J/25,K/25).",
             "t0    grid steps    db peaks     max |u_db-u_bd^25| across all steps"]
    for n in (61440, 122880):
        for t0 in (35.85, 36, 36.15, 36.5, 44.85, 45, 45.15, 45.3, 59.85, 60, 60.15, 72, 90):
            J, K = 800*math.cos(math.radians(t0)), -200
            a, _ = bare(J, K, n)
            c, _ = bare(J/25, K/25, n)
            err = 0
            for i in range(1, 8):
                a, _ = step(a, 5, 3)
                c, _ = step(c, 5, 3, "bd")
                err = max(err, np.max(abs(np.exp(a) - np.exp(25*c))))
                if i in (5, 7):
                    rows.append(f"{t0:6.2f} {n} {i}  {peaks(a)}   {err:.2g}")
    return rows


if __name__ == "__main__":
    report = "\n\n".join("\n".join(part) for part in (angular_flows(), commensurate())) + "\n"
    (RESULTS_DIR / "generality.txt").write_text(report)
    print(report, end="")
