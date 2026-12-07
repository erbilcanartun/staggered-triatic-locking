"""Exact renormalization of the two-harmonic XY model on the diamond hierarchical lattice.

Model:  -beta H = sum_<ij> [ J cos(t_i - t_j) + K cos 2(t_i - t_j) ].

Lattice: each bond is replaced by m = b**(d-1) parallel paths of b bonds in series. The recursion
below (trace over the inner sites of a path, then multiply the m paths) is exact on this lattice.
For the cubic or square lattice it is the Migdal-Kadanoff approximation.

The bond weight u(t) = exp(-beta H_bond) is stored as its logarithm on a uniform angle grid, with
the maximum subtracted. The subtracted constants are kept, so the free energy is available.
"""
import numpy as np


def grid(n):
    return 2 * np.pi * np.arange(n) / n


def bare(J, K, n):
    """Log weight of the bare bond, normalized to maximum 0, and the subtracted constant."""
    lu = J * np.cos(grid(n)) + K * np.cos(2 * grid(n))
    g = lu.max()
    return lu - g, g


def step(lu, b=3, d=3, order="db"):
    """One renormalization step. Returns (new log weight, constant per new bond).

    If u = exp(G) * exp(lu) is the old weight, the new weight is
    exp(b**d * G + const) * exp(new lu). Inner sites are integrated with measure dt/(2 pi).

    order "db": decimation (b bonds in series), then bond moving (m parallel paths). Exact on the
                diamond lattice: a bond is replaced by m strands of b bonds.
    order "bd": bond moving, then decimation. Exact on the necklace lattice: a bond is replaced by
                b bundles of m bonds in series.
    In matrix language the weight is the transfer matrix T(t_i, t_j) = u(t_i - t_j); decimation is
    the matrix product (here a convolution, done on the eigenvalues = Fourier coefficients) and
    bond moving is the element-by-element product.

    The model has u(t) = u(-t), so the eigenvalues are real. Their imaginary parts, which are
    rounding errors, are dropped: an odd part of the weight is a relevant perturbation of the
    canted sink (it grows by b**(d-1) per step) and would otherwise take over after about 17 steps.
    """
    n = lu.size
    m = b ** (d - 1)
    if order == "bd":
        lu = m * lu                                    # m bonds in parallel (maximum stays 0)
    c = np.fft.rfft(np.exp(lu)).real / n               # Fourier coefficients; real: u is even
    v = np.fft.irfft(c ** b, n=n) * n                  # b bonds in series
    v = np.clip(v, 1e-300, None)
    lv = np.log(v)
    gd = lv.max()
    if order == "bd":
        return lv - gd, gd
    lw = m * (lv - gd)                                 # m paths in parallel
    gb = lw.max()
    return lw - gb, m * gd + gb


def main_peaks(lu, floor=1e-3):
    """Local maxima of u = exp(lu) higher than `floor`. Returns [(angle in degrees in (-180, 180],
    height)], with the angle refined by a parabola through three points of lu."""
    n = lu.size
    left, right = np.roll(lu, 1), np.roll(lu, -1)
    idx = np.where((lu >= left) & (lu > right) & (lu > np.log(floor)))[0]
    res = []
    for i in idx:
        a, c0, c = left[i], lu[i], right[i]
        den = a - 2 * c0 + c
        shift = 0.5 * (a - c) / den if den < 0 else 0.0
        ang = 360.0 * (i + shift) / n
        if ang > 180.0:
            ang -= 360.0
        res.append((ang, float(np.exp(c0))))
    return sorted(res)
