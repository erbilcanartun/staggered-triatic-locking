"""Simple cubic lattice: canting angle from far pairs, and the harmonics on its 60-degree line.

The canting angle t* of the cubic model is read from the distribution of the angle between two
spins on opposite sublattices at the largest separation of the periodic box (the analogue of
the end-to-end distribution of the diamond lattice): t* is the mode of |theta_i - theta_j|.
The C++ simulation uses exchange amplitudes -1 and 4 cos(t0) for the second and first harmonics.
The simulation temperature tau is in units of the magnitude of the second exchange amplitude.

Stages (each writes results/cubic_locus_<stage>.csv, one row per point and size):
  map    t* and the three squared moments on a grid of bare angles t0 and temperatures, L = 16
  line   bare angles around the 60-degree line at each temperature, L = 8, 12, 16, 24
  top    the tip of the mixed (ICE) region, L = 8, 16, 24
  cut    bare angles in steps of 0.1 degree across the 60-degree line at two temperatures, L = 16
  sub    first-harmonic moment of each sublattice in snapshots at four points of the line, L = 16

  report tables from the files of `line` and `top` (results/cubic_locus_report.txt)

Run from the repository root:  python -m scripts.cubic_locus map|line|top|cut|sub|report
A C++17 compiler is needed.
"""
import csv
import itertools
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .paths import RESULTS_DIR

HERE = Path(__file__).parent
MOMENTS = ["energy", "m1_sq", "m1_fourth", "m2s_sq", "m2s_fourth", "m3s_sq", "m3s_fourth"]
THREADS = int(os.environ.get("THREADS", "8"))


def mode(hist):
    """Mode in degrees of the folded distribution given as 180 one-degree counts."""
    h = np.asarray(hist, float)
    ext = np.concatenate([h[::-1], h, h[::-1]])          # mirror images at 0 and 180
    smooth = np.convolve(ext, np.ones(5) / 5, mode="same")
    k = 180 + int(np.argmax(smooth[180:360]))
    sel = np.arange(k - 10, k + 11)
    x = sel - 180 + 0.5
    a, b, _ = np.polyfit(x, np.log(np.maximum(ext[sel], 1.0)), 2)
    if a >= 0:
        return float(k - 180 + 0.5)
    return float(min(180.0, max(0.0, -b / (2 * a))))


def stage_jobs(stage):
    if stage == "map":
        pts = list(itertools.product(range(58, 79), (.3, .5, .7, .9, 1.1, 1.3, 1.5, 1.7)))
        return [(16, a, t, 4, 4096, 8192) for a, t in pts]
    if stage == "line":
        return [(l, a, t, 6, burn, sweeps) for l, burn, sweeps in
                ((8, 4096, 16384), (12, 4096, 16384), (16, 4096, 16384), (24, 6144, 16384))
                for a, t in line_points()]
    if stage == "top":
        return [(l, a, t, 6, burn, sweeps) for l, burn, sweeps in
                ((8, 4096, 16384), (16, 4096, 16384), (24, 8192, 16384))
                for a, t in top_points()]
    if stage == "cut":
        pts = [(a, .3) for a in np.arange(61.0, 62.21, .1)] + [(a, .7) for a in np.arange(63.6, 64.81, .1)]
        return [(16, round(float(a), 1), t, 6, 4096, 32768) for a, t in pts]
    raise SystemExit(__doc__)


def line_points():
    """Five bare angles in steps of 0.5 degree around the 60-degree line found by `map`."""
    rows = list(csv.DictReader((RESULTS_DIR / "cubic_locus_map.csv").open()))
    pts = []
    for tau in sorted({float(r["tau"]) for r in rows}):
        cut = sorted((float(r["t0_deg"]), float(r["tstar"])) for r in rows if float(r["tau"]) == tau)
        cross = [(a0, s0, a1, s1) for (a0, s0), (a1, s1) in zip(cut, cut[1:]) if s0 < 60 <= s1]
        if not cross:
            continue
        a0, s0, a1, s1 = cross[0]
        centre = round(2 * (a0 + (60 - s0) / (s1 - s0) * (a1 - a0))) / 2
        pts += [(centre + d, tau) for d in (-1, -.5, 0, .5, 1)]
    return pts


def top_points():
    return list(itertools.product(np.arange(71.5, 74.26, .25), (1.4, 1.5, 1.6, 1.7, 1.8, 1.9)))


def run(binary, job, index, stage):
    l, angle, tau, repeats, burn, sweeps = job
    chains, hist, far, modes = [], np.zeros(180), [], []
    for chain in range(repeats):
        seed = 91003 + 7919 * index + 104729 * chain + {"map": 0, "line": 1, "top": 2, "cut": 3}[stage] * 15485863
        start = 1 if chain % 2 else 2                     # canted start or annealed random start
        with tempfile.NamedTemporaryFile(suffix=".csv") as f:
            out = subprocess.check_output(
                [binary, *map(str, (l, angle, tau, burn, sweeps, seed, start)), "-", f.name], text=True)
            lines = Path(f.name).read_text().splitlines()
        chains.append(np.mean([[float(v) for v in row.split(",")[1:]] for row in out.splitlines()], axis=0))
        far.append(np.mean([[float(v) for v in row.split(",")[1:]] for row in lines[:8]], axis=0))
        one = np.array([float(v) for v in lines[8].split(",")])
        modes.append(mode(one))
        hist += one
    chains, far = np.array(chains), np.array(far)
    se = lambda v: v.std(axis=0, ddof=1) / np.sqrt(len(v))
    return ([l, angle, tau, repeats, burn, sweeps, f"{mode(hist):.3f}",
             f"{hist[120:].sum() / hist.sum():.5f}",
             *[f"{v:.6g}" for v in np.c_[far.mean(axis=0), se(far)].flat],
             *[f"{v:.6g}" for v in np.c_[chains.mean(axis=0), se(chains)].flat],
             f"{np.abs(chains[1::2].mean(axis=0) - chains[::2].mean(axis=0))[[1, 3, 5]].max():.4g}",
             f"{np.std(modes, ddof=1) / np.sqrt(len(modes)):.3f}"],
            [l, angle, tau, *[int(v) for v in hist]])


def main(stage):
    jobs = stage_jobs(stage)
    with tempfile.TemporaryDirectory() as directory:
        binary = str(Path(directory) / "cubic_mc")
        subprocess.run(["c++", "-std=c++17", "-O3", str(HERE / "cubic_mc.cpp"), "-o", binary], check=True)
        with ThreadPoolExecutor(THREADS) as pool:
            results = list(pool.map(lambda ij: run(binary, ij[1], ij[0], stage), enumerate(jobs)))
    with (RESULTS_DIR / f"cubic_locus_{stage}.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["L", "t0_deg", "tau", "chains", "burn", "sweeps", "tstar", "weight_above_120",
                    *[c for p in (1, 2, 3) for c in (f"c{p}", f"c{p}_se")],
                    *[c for m in MOMENTS for c in (m, m + "_se")], "max_start_difference", "tstar_se"])
        w.writerows(r[0] for r in results)
    with (RESULTS_DIR / f"cubic_locus_{stage}_hist.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["L", "t0_deg", "tau", *[f"deg{k}" for k in range(180)]])
        w.writerows(r[1] for r in results)


def sublattices(l=16, points=((61.54, .3), (64.2, .7), (68.4, 1.1), (70.5, 1.3)), chains=4):
    """Moduli of the first-harmonic moments of the two sublattices, from eight snapshots per chain."""
    z, y, x = np.meshgrid(*[np.arange(l)] * 3, indexing="ij")     # snapshot order is (z, y, x)
    odd = ((x + y + z) % 2).ravel() == 1
    out = [["L", "t0_deg", "tau", "snapshots", "larger", "larger_se", "smaller", "smaller_se",
            "mean_abs_angle_between_deg"]]
    with tempfile.TemporaryDirectory() as directory:
        binary = str(Path(directory) / "cubic_mc")
        subprocess.run(["c++", "-std=c++17", "-O3", str(HERE / "cubic_mc.cpp"), "-o", binary], check=True)

        def chain(job):
            (angle, tau), k = job
            name = str(Path(directory) / f"snap_{angle}_{tau}_{k}.csv")
            subprocess.check_output([binary, *map(str, (l, angle, tau, 4096, 8192, 5231 + 977 * k, 1 if k % 2 else 2)), name])
            spins = np.loadtxt(name, delimiter=",").reshape(-1, l ** 3, 2)
            c = spins[:, :, 0] + 1j * spins[:, :, 1]
            return c[:, ~odd].mean(axis=1), c[:, odd].mean(axis=1)

        jobs = [(pt, k) for pt in points for k in range(chains)]
        with ThreadPoolExecutor(THREADS) as pool:
            res = list(pool.map(chain, jobs))
    for i, (angle, tau) in enumerate(points):
        a = np.concatenate([r[0] for r in res[i * chains:(i + 1) * chains]])
        b = np.concatenate([r[1] for r in res[i * chains:(i + 1) * chains]])
        big, small = np.maximum(abs(a), abs(b)), np.minimum(abs(a), abs(b))
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
        out.append([l, angle, tau, len(a), f"{big.mean():.4f}", f"{se(big):.4f}", f"{small.mean():.4f}",
                    f"{se(small):.4f}", f"{np.abs(np.degrees(np.angle(a / b))).mean():.1f}"])
    with (RESULTS_DIR / "cubic_locus_sublattice.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(out)
    print("\n".join(" ".join(map(str, r)) for r in out))


def two_peak(hist):
    """Least-squares fit of two wrapped Gaussian peaks at +-t* with a common width.
    Returns t*, width (degrees) and the rms misfit relative to the rms of the distribution."""
    h = np.asarray(hist, float)
    h = h / h.sum()
    x = np.arange(180) + 0.5

    def model(p):
        y = np.zeros(180)
        for c in (p[0], -p[0]):
            for n in (-1, 0, 1):
                y += np.exp(-(x - c - 360 * n) ** 2 / (2 * p[1] ** 2)) + np.exp(-(x + c + 360 * n) ** 2 / (2 * p[1] ** 2))
        return p[2] * y

    cost = lambda p: float(np.sum((model(p) - h) ** 2))
    best = None
    for start, width in itertools.product((mode(hist), 30, 60, 85), (5., 25.)):
        p = np.array([start, width, h.max()])
        damp = 1e-3
        for _ in range(300):                              # Levenberg-Marquardt, width kept above 1 degree
            r = model(p) - h
            jac = np.empty((180, 3))
            for k in range(3):
                d = np.zeros(3)
                d[k] = 1e-4 * max(1, abs(p[k]))
                jac[:, k] = (model(p + d) - model(p)) / d[k]
            a = jac.T @ jac
            step = np.linalg.solve(a + damp * np.diag(np.diag(a)) + 1e-300 * np.eye(3), -jac.T @ r)
            q = p + step
            q[1] = max(abs(q[1]), 1.0)
            if cost(q) < cost(p):
                p, damp = q, damp / 3
                if np.abs(step).max() < 1e-9:
                    break
            else:
                damp *= 5
                if damp > 1e12:
                    break
        res = cost(p)
        if best is None or res < best[0]:
            best = (res, p)
    centre = float(best[1][0]) % 360                      # the model is even and 360-periodic in t*
    return min(centre, 360 - centre), abs(float(best[1][1])), float(np.sqrt(best[0] / np.sum(h * h)))


def report():
    """Tables for the 60-degree line and the tip, from the files written by `line` and `top`."""
    out = []
    rows = list(csv.DictReader((RESULTS_DIR / "cubic_locus_line.csv").open()))
    hist = {(int(r[0]), float(r[1]), float(r[2])): r[3:] for r in
            list(csv.reader((RESULTS_DIR / "cubic_locus_line_hist.csv").open()))[1:]}
    keys = ["m1_sq", "m2s_sq", "m3s_sq", "c1", "c2", "c3", "weight_above_120"]
    out += ["60-degree line of the simple cubic model: bare angle t0 where the far-pair mode t* = 60,",
            "slope dt*/dt0 there, and the squared moments and far-pair harmonics interpolated to it.",
            "fit: the same from two wrapped Gaussian peaks (t0 at 60, width s in degrees, misfit).", "",
            " tau   L   t0(60)  slope |   M1^2    M2s^2    M3s^2 |    c1      c2      c3   w>120 |"
            " fit t0(60)   s   misfit"]
    table = {}
    for tau in sorted({float(r["tau"]) for r in rows}):
        for l in sorted({int(r["L"]) for r in rows}):
            cut = sorted((float(r["t0_deg"]), r) for r in rows if float(r["tau"]) == tau and int(r["L"]) == l)
            a = np.array([c[0] for c in cut])
            ts = np.array([float(c[1]["tstar"]) for c in cut])
            fits = [two_peak(hist[(l, x, tau)]) for x in a]
            line = f"{tau:4.1f} {l:3d} "
            if not (ts.min() < 60 < ts.max()):
                out.append(line + "  mode does not cross 60 in the window: " + " ".join(f"{v:.1f}" for v in ts))
                continue
            i = int(np.where((ts[:-1] < 60) & (ts[1:] >= 60))[0][0])
            f = (60 - ts[i]) / (ts[i + 1] - ts[i])
            t0 = a[i] + f * (a[i + 1] - a[i])
            vals = [float(cut[i][1][k]) + f * (float(cut[i + 1][1][k]) - float(cut[i][1][k])) for k in keys]
            table[(tau, l)] = (t0, vals)
            ft = np.array([v[0] for v in fits])
            fit_t0 = float("nan")
            j = np.where((ft[:-1] < 60) & (ft[1:] >= 60))[0]
            if len(j):
                fit_t0 = a[j[0]] + (60 - ft[j[0]]) / (ft[j[0] + 1] - ft[j[0]]) * (a[j[0] + 1] - a[j[0]])
            out.append(line + f" {t0:6.2f}  {(ts[i + 1] - ts[i]) / (a[i + 1] - a[i]):5.2f} | "
                       + " ".join(f"{v:7.4f}" for v in vals[:3]) + " | " + " ".join(f"{v:7.4f}" for v in vals[3:6])
                       + f" {vals[6]:6.4f} |   {fit_t0:6.2f}  {fits[i][1]:5.1f}  {fits[i][2]:.3f}")
    out += ["", "Size dependence on the line: value at L = 24 over L = 12, and linear extrapolation in 1/L"
                " from L = 12, 16, 24", " tau |  M1^2   M2s^2   M3s^2   (24/12) |  M1^2   M2s^2   M3s^2  (1/L -> 0)"]
    for tau in sorted({k[0] for k in table}):
        if all((tau, l) in table for l in (12, 16, 24)):
            v = {l: np.array(table[(tau, l)][1][:3]) for l in (12, 16, 24)}
            ext = [np.polyfit([1 / 12, 1 / 16, 1 / 24], [v[l][k] for l in (12, 16, 24)], 1)[1] for k in range(3)]
            out.append(f"{tau:4.1f} | " + " ".join(f"{x:6.3f}" for x in v[24] / v[12]) + "           | "
                       + " ".join(f"{x:6.3f}" for x in ext))
    top = RESULTS_DIR / "cubic_locus_top.csv"
    if top.exists():
        rows = list(csv.DictReader(top.open()))
        d = {(int(r["L"]), float(r["t0_deg"]), float(r["tau"])): r for r in rows}
        angs = sorted({k[1] for k in d})
        taus = sorted({k[2] for k in d})
        big = max(k[0] for k in d)
        out += ["", f"Tip of the mixed region. Each entry: 100 M^2 at L = {big} for harmonics 1, 2s, 3s, and the phase"
                    f" read from M^2({big})/M^2(8): a harmonic counts as long ranged (capital letter) if the ratio",
                "exceeds 0.3; short-range order gives (8/%d)^3 = %.3f. F: 1 only, N: 2s only, I: all three, D: none,"
                % (big, (8 / big) ** 3), "T would be 3s only; anything else is printed as '?'.",
                " tau  " + " ".join(f"{a:13.2f}" for a in angs)]
        counts = defaultdict(int)
        for tau in taus:
            cells = []
            for a in angs:
                m = [float(d[(big, a, tau)][k]) for k in keys[:3]]
                ratio = [float(d[(big, a, tau)][k]) / float(d[(8, a, tau)][k]) for k in keys[:3]]
                code = tuple(x > 0.3 for x in ratio)
                lab = {(1, 0, 0): "F", (0, 1, 0): "N", (1, 1, 1): "I", (0, 0, 0): "D", (0, 0, 1): "T"}.get(
                    tuple(int(c) for c in code), "?")
                counts[lab] += 1
                cells.append(f"{100 * m[0]:4.1f}/{100 * m[1]:4.1f}/{100 * m[2]:4.1f}{lab}")
            out.append(f"{tau:4.1f}  " + " ".join(f"{c:>13s}" for c in cells))
        out += ["", "labels: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
                "", "Ratios M^2(%d)/M^2(8) for harmonics 1, 2s, 3s" % big,
                " tau  " + " ".join(f"{a:14.2f}" for a in angs)]
        for tau in taus:
            out.append(f"{tau:4.1f}  " + " ".join(
                "/".join(f"{float(d[(big, a, tau)][k]) / float(d[(8, a, tau)][k]):4.2f}" for k in keys[:3])
                for a in angs))
    cut = RESULTS_DIR / "cubic_locus_cut.csv"
    if cut.exists():
        rows = list(csv.DictReader(cut.open()))
        out += ["", "Cuts across the line in steps of 0.1 degree, L = 16: straight-line fit of t* against t0",
                " tau  t0 range      slope  t0(60)  largest deviation (deg)  largest chain-to-chain se of t*"]
        for tau in sorted({float(r["tau"]) for r in rows}):
            r = [x for x in rows if float(x["tau"]) == tau]
            a = np.array([float(x["t0_deg"]) for x in r])
            ts = np.array([float(x["tstar"]) for x in r])
            fit = np.polyfit(a, ts, 1)
            out.append(f"{tau:4.1f}  {a.min():.1f}-{a.max():.1f}  {fit[0]:7.3f} {(60 - fit[1]) / fit[0]:7.3f}"
                       f"  {np.abs(ts - np.polyval(fit, a)).max():10.4f}"
                       f"  {max(float(x['tstar_se']) for x in r):24.3f}")
    (RESULTS_DIR / "cubic_locus_report.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    elif len(sys.argv) > 1 and sys.argv[1] == "sub":
        sublattices()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "")
