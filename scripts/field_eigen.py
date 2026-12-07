"""Bulk field eigenvalues of the phase sinks: is a harmonic long-range ordered in the bulk?

A site field couples to exp(i p theta). Carried onto the bonds, it perturbs the bond weight
between an end spin on sublattice + (angle x) and one on sublattice - (angle x - t) as
    delta ln W(x, x - t) = exp(i p x) G(t),
the general form of a perturbation of angular charge p. For b = 3 (decimation of a path
x0 - x1 - x2 - x3 with steps s1, r, s3, t = s1 + r + s3, then the m-th power) the linear map is
    G'(t) = m / v(t) * [ (uG * u * u) + (e u) * (e uG~) * u + (e u) * (e u) * (uG) ](t),
with e(s) = exp(-i p s), G~(r) = G(-r), v = u * u * u and * the circular convolution with
ds / 2 pi. The ratio to 3m determines the scaling of the conditional interior harmonic per site.
For the ferromagnetic sink the uniform p=1 harmonic grows by the volume factor 3m.

Part `zero`: zero-width sinks (point masses), exact on their support.
Part `flow`: full angular recursion on a periodic grid. The perturbation H_n = u_n G_n is carried
along the flow with the map linearized at u_n (u_n itself keeps narrowing at an ordered or canted
sink, so the eigenvalue of a map frozen at one u_n is not the growth factor). The growth factor
per step, ||H_{n+1}|| ||u_n|| / (||H_n|| ||u_{n+1}||), converges to the sink eigenvalue in the
sector selected by the start: uniform field (G = 1 + exp(-i p t)) or staggered (1 - exp(-i p t)).
Part `site`: conditional sum of interior spins counted once each, with a source for the
two spins integrated out along each path. The output also gives the degree-weighted result.
"""
import os
import sys

import numpy as np

N = int(os.environ.get("NGRID", "262144"))
TH = 2 * np.pi * np.arange(N) / N


# ---------------------------------------------------------------- zero-width sinks
def zero_op(pos, wts, p, m, labels=None):
    """Linear map on G at the support points. pos: angles (radians) or integer labels with
    a scale; sums are taken modulo 2 pi unless `labels` gives integer labels (incommensurate)."""
    n = len(pos)
    key = (lambda a: int(a)) if labels else (lambda a: int(round((a % (2 * np.pi)) / (2 * np.pi) * 7200)) % 7200)
    ang = labels if labels else None
    idx = {key(a): k for k, a in enumerate(pos)}
    neg = [idx.get(key(-a)) for a in pos]
    M = np.zeros((n, n), complex)
    v = np.zeros(n)
    for i in range(n):
        for j in range(n):
            for l in range(n):
                tgt = idx.get(key(pos[i] + pos[j] + pos[l]))
                if tgt is None:
                    continue
                w = wts[i] * wts[j] * wts[l]
                if labels:
                    ph = np.exp(-1j * p * (ang[0] * (pos[i] + pos[j])))
                else:
                    ph = np.exp(-1j * p * (pos[i] + pos[j]))
                v[tgt] += w
                M[tgt, i] += w
                M[tgt, neg[j]] += w * ph
                M[tgt, l] += w * ph
    keep = v > 0
    M = m * M[keep][:, keep] / v[keep][:, None]
    return np.linalg.eigvals(M)


def canted_weights(m, K=21, nit=200):
    """Peak weights on odd labels k (angle k t*) of the zero-width canted sink: w' ~ [(w*w*w)_k]^m."""
    ks = np.arange(-K, K + 1)
    w = np.where(np.abs(ks) == 1, 1.0, 0.0)
    for _ in range(nit):
        c = np.convolve(np.convolve(w, w), w)  # labels -3K..3K
        c = c[K * 2:K * 2 + 2 * K + 1]
        c = np.where(ks % 2 != 0, c, 0.0)
        w = (c / c.max()) ** m
    return ks[ks % 2 != 0], w[ks % 2 != 0]


def zero_canted(tstar, p, m):
    ks, w = canted_weights(m)
    sel = w > 1e-280
    ks, w = ks[sel], w[sel]
    # labels: sums of labels stay labels; phases use angle = label * t*
    n = len(ks)
    idx = {int(k): a for a, k in enumerate(ks)}
    M = np.zeros((n, n), complex)
    v = np.zeros(n)
    for i in range(n):
        for j in range(n):
            for l in range(n):
                tgt = idx.get(int(ks[i] + ks[j] + ks[l]))
                if tgt is None:
                    continue
                ww = w[i] * w[j] * w[l]
                ph = np.exp(-1j * p * tstar * (ks[i] + ks[j]))
                v[tgt] += ww
                M[tgt, i] += ww
                M[tgt, idx[int(-ks[j])]] += ww * ph
                M[tgt, l] += ww * ph
    M = m * M / v[:, None]
    return np.linalg.eigvals(M)


def wstar(m, nit=4000):
    w = 0.0
    for _ in range(nit):
        w = ((2 + 6 * w + w ** 3) / (3 + 3 * w + 3 * w * w)) ** m
    return w


def lead(ev):
    ev = np.asarray(ev)
    return ev[np.argmax(np.abs(ev))]


def part_zero():
    r = np.radians
    out = []
    for m in (9.0, 10.0):
        bd = 3 * m
        out.append(f"# m = {m}, b^d = 3m = {bd}")
        sinks = {
            "F (0)": ([0.0], [1.0]),
            "AN (+-90)": ([r(90), r(-90)], [1.0, 1.0]),
            "N (0,180)": ([0.0, r(180)], [1.0, 1.0]),
            "AN3 (+-60,180; w=1)": ([r(60), r(-60), r(180)], [1.0, 1.0, 1.0]),
        }
        if m > 9.2511:
            ws = wstar(m)
            sinks[f"w* (+-60,180; w={ws:.6f})"] = ([r(60), r(-60), r(180)], [1.0, 1.0, ws])
        for name, (pos, wts) in sinks.items():
            row = [f"{name:28s}"]
            for p in (1, 2, 3):
                lam = abs(lead(zero_op(pos, wts, p, m)))
                row.append(f"p={p}: {lam:9.4f} ({lam / bd:.5f})")
            out.append("  ".join(row))
        for ts in (20.0, 40.0, 57.3848, 59.9, 70.0, 85.0):
            row = [f"canted t*={ts:7.4f}        "]
            for p in (1, 2, 3):
                lam = abs(lead(zero_canted(r(ts), p, m)))
                two = m / 3 * (5 + 4 * abs(np.cos(r(p * ts))))
                row.append(f"p={p}: {lam:9.4f} ({lam / bd:.5f}) [+-t* only {two:8.4f}]")
            out.append("  ".join(row))
    return out


# ---------------------------------------------------------------- full angular grid
def conv(*fs):
    F = np.ones(N, complex)
    for f in fs:
        F = F * np.fft.fft(f)
    return np.fft.ifft(F) / N ** (len(fs) - 1)


def step(lu, m):
    c = np.fft.rfft(np.exp(lu)).real / N
    v = np.clip(np.fft.irfft(c ** 3, n=N) * N, 1e-300, None)
    lw = m * (np.log(v) - np.log(v).max())
    lw = 0.5 * (lw + np.roll(lw[::-1], 1))
    return lw - lw.max()


def width(lu):
    i = int(np.argmax(lu))
    d2 = (lu[(i + 1) % N] - 2 * lu[i] + lu[i - 1]) / (2 * np.pi / N) ** 2
    return (-d2) ** -0.5 if d2 < 0 else np.inf


def lin(lu, lu_next, H, p, m):
    """One step of the linearized map at u_n = exp(lu); returns H_{n+1}."""
    u = np.exp(lu)
    c = np.fft.rfft(u).real / N
    v = np.clip(np.fft.irfft(c ** 3, n=N) * N, 1e-300, None)
    fac = m * np.exp(lu_next) / v  # m u_{n+1} / v_n
    e = np.exp(-1j * p * TH)
    eu = e * u
    Hr = np.roll(H[::-1], 1)
    return fac * (conv(H, u, u) + conv(eu, e * Hr, u) + conv(eu, eu, H))


def part_flow(phi, T, m, nmax, ps=(1, 2, 3)):
    J, K = np.cos(np.radians(phi)) / T, np.sin(np.radians(phi)) / T
    lu = J * np.cos(TH) + K * np.cos(2 * TH)
    lu -= lu.max()
    out = [f"# flow N={N}: phi={phi} T={T} m={m}, b^d={3 * m}; growth per step / b^d"]
    Hs = {}
    for p in ps:
        for kind, sgn in (("uni", 1.0), ("stag", -1.0)):
            Hs[(p, kind)] = np.exp(lu) * (1 + sgn * np.exp(-1j * p * TH))
    for n in range(1, nmax + 1):
        lu_next = step(lu, m)
        nu, nu_next = np.linalg.norm(np.exp(lu)), np.linalg.norm(np.exp(lu_next))
        i = int(np.argmax(np.where(TH < np.pi, lu_next, -np.inf)))
        row = [f"n={n:2d} t*={np.degrees(TH[i]):9.4f} w={width(lu_next):.1e}"]
        for (p, kind), H in Hs.items():
            Hn = lin(lu, lu_next, H, p, m)
            g = (np.linalg.norm(Hn) / nu_next) / (np.linalg.norm(H) / nu)
            Hs[(p, kind)] = Hn / np.linalg.norm(Hn) * nu_next
            row.append(f"{kind}{p} {g / (3 * m):.5f}")
        lu = lu_next
        out.append(" ".join(row))
        print(out[-1], flush=True)
    return out


def part_site(phi, T, m, nmax, ps=(1, 2, 3)):
    """Field counted once per site. S_n(t) = sum over the interior spins i of a generation-n unit
    of sign_i exp(i p (theta_i - x)), given its end angles (x, x - t). Then
        u_{n+1} S_{n+1} = lin(u_n S_n) + source,
    with the same linear map as the degree-weighted field and a source from the two spins
    decimated in each path. Prints growth per step / b^d for both countings."""
    J, K = np.cos(np.radians(phi)) / T, np.sin(np.radians(phi)) / T
    lu = J * np.cos(TH) + K * np.cos(2 * TH)
    lu -= lu.max()
    out = [f"# site N={N}: phi={phi} T={T} m={m}, b^d={3 * m}; growth per step / b^d: once per site | once per bond end"]
    print(out[0], flush=True)
    Hs, Hd = {}, {}
    for p in ps:
        for kind, sgn in (("uni", 1.0), ("stag", -1.0)):
            Hs[(p, kind)] = np.zeros(N, complex)
            Hd[(p, kind)] = np.exp(lu) * (1 + sgn * np.exp(-1j * p * TH))
    for n in range(1, nmax + 1):
        lu_next = step(lu, m)
        u = np.exp(lu)
        c = np.fft.rfft(u).real / N
        v = np.clip(np.fft.irfft(c ** 3, n=N) * N, 1e-300, None)
        fac = m * np.exp(lu_next) / v
        nu, nu_next = np.linalg.norm(u), np.linalg.norm(np.exp(lu_next))
        i = int(np.argmax(np.where(TH < np.pi, lu_next, -np.inf)))
        row = [f"n={n:2d} t*={np.degrees(TH[i]):9.4f}"]
        for (p, kind) in Hs:
            sgn = 1.0 if kind == "uni" else -1.0
            eu = np.exp(-1j * p * TH) * u
            src = fac * (sgn * conv(eu, u, u) + conv(eu, eu, u))
            Sn = lin(lu, lu_next, Hs[(p, kind)], p, m) + src
            Dn = lin(lu, lu_next, Hd[(p, kind)], p, m)
            a, b = np.linalg.norm(Hs[(p, kind)]) / nu, np.linalg.norm(Hd[(p, kind)]) / nu
            gs = (np.linalg.norm(Sn) / nu_next) / a if a > 0 else float("nan")
            gd = (np.linalg.norm(Dn) / nu_next) / b
            Hs[(p, kind)], Hd[(p, kind)] = Sn, Dn
            row.append(f"{kind}{p} {gs / (3 * m):.5f}|{gd / (3 * m):.5f}")
        lu = lu_next
        out.append(" ".join(row))
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "site":
        phi, T, m, nmax = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
        part_site(phi, T, m, nmax)
    elif what == "zero":
        print("\n".join(part_zero()))
    elif what == "flow":
        phi, T, m, nmax = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
        part_flow(phi, T, m, nmax)
