"""Free-end log partition function and its derivatives on the b=3, m=9 diamond lattice.

The Fourier recursion propagates derivatives with respect to the dimensionless couplings
J and K. The angular integral closes the two free ends. The returned dictionary contains
log Z per bond, the first and second derivatives, entropy and specific heat per bond.
"""
import math

import numpy as np

B, M = 3, 9
PAIRS = ((0, 0), (0, 1), (1, 1))                       # JJ, JK, KK
EPS = 1e-11                                            # weights below EPS * maximum are rounding noise


def _step(lu, d1, d2):
    """One step for the log weight and its derivatives. Returns the new (lu, d1, d2) and the
    split-off constant with its derivatives (g, g1, g2), all per new bond."""
    n = lu.size
    u = np.exp(lu)
    f = lambda a: np.fft.rfft(a).real / n               # real: the weight is even
    inv = lambda a: np.fft.irfft(a, n=n) * n
    c = f(u)
    c1 = [f(u * d1[a]) for a in range(2)]
    c2 = [f(u * (d2[k] + d1[a] * d1[b])) for k, (a, b) in enumerate(PAIRS)]
    v = inv(c ** B)
    v1 = [inv(B * c ** (B - 1) * c1[a]) for a in range(2)]
    v2 = [inv(B * (B - 1) * c ** (B - 2) * c1[a] * c1[b] + B * c ** (B - 1) * c2[k])
          for k, (a, b) in enumerate(PAIRS)]
    ok = v > EPS * v.max()
    vs = np.where(ok, v, 1.0)
    lv = np.log(np.clip(v, 1e-300, None))
    l1 = [np.where(ok, v1[a] / vs, 0.0) for a in range(2)]
    l2 = [np.where(ok, v2[k] / vs, 0.0) - l1[a] * l1[b] for k, (a, b) in enumerate(PAIRS)]
    i = int(np.argmax(lv))
    g = M * lv[i]
    g1 = [M * l1[a][i] for a in range(2)]
    g2 = [M * l2[k][i] for k in range(3)]
    return (M * (lv - lv[i]), [M * (l1[a] - l1[a][i]) for a in range(2)],
            [M * (l2[k] - l2[k][i]) for k in range(3)], g, g1, g2)


def thermo(J, K, nit=14, n=2 ** 15):
    """ln Z per bond and its derivatives. Returns a dict."""
    t = 2 * np.pi * np.arange(n) / n
    h = [np.cos(t), np.cos(2 * t)]
    lu = J * h[0] + K * h[1]
    i = int(np.argmax(lu))
    lnz, z1, z2 = lu[i], [h[0][i], h[1][i]], [0.0, 0.0, 0.0]
    lu = lu - lu[i]
    d1 = [h[a] - h[a][i] for a in range(2)]
    d2 = [np.zeros(n) for _ in range(3)]
    scale = 1.0
    for _ in range(nit):
        lu, d1, d2, g, g1, g2 = _step(lu, d1, d2)
        scale /= B * M
        lnz += scale * g
        z1 = [z1[a] + scale * g1[a] for a in range(2)]
        z2 = [z2[k] + scale * g2[k] for k in range(3)]
    # closing integral over the last bond (free ends)
    u = np.exp(lu)
    c = u.mean()
    e1 = [(u * d1[a]).mean() / c for a in range(2)]
    e2 = [(u * (d2[k] + d1[a] * d1[b])).mean() / c - e1[a] * e1[b] for k, (a, b) in enumerate(PAIRS)]
    lnz += scale * math.log(c)
    z1 = [z1[a] + scale * e1[a] for a in range(2)]
    z2 = [z2[k] + scale * e2[k] for k in range(3)]
    cv = J * J * z2[0] + 2 * J * K * z2[1] + K * K * z2[2]
    return {"lnz": lnz, "c1": z1[0], "c2": z1[1], "zjj": z2[0], "zjk": z2[1], "zkk": z2[2],
            "s": lnz - J * z1[0] - K * z1[1], "cv": cv}


# ---------------------------------------------------------------------------------------------
