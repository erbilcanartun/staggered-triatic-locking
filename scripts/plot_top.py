"""Draw the phase boundaries at the upper end of the diamond AN3 band.

Input: results/lockin_map.txt, top_rows.csv (lockin.py top) and multicritical_points.txt.
"""
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from .plot_plane import COLORS, INK
from .paths import FIGURES_DIR, RESULTS_DIR

XLIM, YLIM = (-38.0, -34.0), (0.370, 0.402)


def read_map():
    """{(below, above): [(phi, T)]} sorted by T, and the two meeting points."""
    text = (RESULTS_DIR / "lockin_map.txt").read_text().splitlines()
    lines, T = {}, None
    for row in text:
        m = re.match(r"T = ([0-9.]+)", row)
        if m:
            T = float(m.group(1))
            continue
        if T is not None and "|" in row:
            for item in row.split(";"):
                a, b, v = re.match(r"\s*(\w+|\?)\|(\w+|\?) (-?[0-9.]+)", item).groups()
                lines.setdefault((a, b), {})[T] = float(v)
            T = None
    dense = RESULTS_DIR / "top_rows.csv"                         # lockin.py top: rows 0.001 apart in T
    if dense.exists():
        for r in csv.DictReader(dense.open()):
            lines.setdefault((r["below"], r["above"]), {})[float(r["T"])] = float(r["phi_deg"])
    m1 = re.search(r"closes at T = ([0-9.]+) .*opens at T = ([0-9.]+); phi = (-?[0-9.]+)", "\n".join(text))
    m2 = re.search(r"AN and L3 closes at T = ([0-9.]+); the L3 strip closes at T = ([0-9.]+); "
                   r"phi = (-?[0-9.]+)", "\n".join(text))
    M1 = (float(m1.group(3)), 0.5 * (float(m1.group(1)) + float(m1.group(2))))
    M2 = (float(m2.group(3)), 0.5 * (float(m2.group(1)) + float(m2.group(2))))
    exact = RESULTS_DIR / "multicritical_points.txt"
    if exact.exists():                                   # positions from the fixed functions
        pts = dict(re.findall(r"(M[12]) = \(phi, T\) = \((-?[0-9.]+, [0-9.]+)\)", exact.read_text()))
        M1, M2 = (tuple(float(v) for v in pts[k].split(", ")) for k in ("M1", "M2"))
    poly = {k: sorted(((p, T) for T, p in v.items() if YLIM[0] - 1e-9 <= T <= 0.411), key=lambda q: q[1])
            for k, v in lines.items()}
    return poly, M1, M2


def region(ax):
    poly, M1, M2 = read_map()
    A = poly[("AN", "C")] + [M2]
    B = poly[("C", "L3")] + [M2]
    Cc = poly[("L3", "C")] + [M1]
    E = poly[("C", "F")] + [M1]
    G = [M1] + poly[("L3", "D")] + [M2]
    H = [M1] + poly[("D", "F")]
    I = [M2] + poly[("AN", "D")]
    xl, xr, top = XLIM[0] - 1, XLIM[1] + 1, 0.411
    regions = [("AN", [(xl, YLIM[0])] + A + I + [(xl, top)]),
               ("C", A + B[::-1]), ("L3", B + G[::-1] + Cc[::-1]), ("C", Cc + E[::-1]),
               ("D", G + I + H[::-1]), ("F", E + H + [(xr, top), (xr, YLIM[0])])]
    for key, pts in regions:
        ax.add_patch(Polygon(pts, closed=True, facecolor=COLORS[key], edgecolor="none"))
    for line in (A, B, Cc, E, G, H, I):
        ax.plot([p[0] for p in line], [p[1] for p in line], color=INK, lw=0.9)
    for (x, y), name, dx, dy in ((M1, r"$M_1$", 0.10, -0.0022), (M2, r"$M_2$", -0.12, 0.0020)):
        ax.plot([x], [y], "o", ms=5, color=INK, mec="#ffffff", mew=1)
        ax.annotate(name, xy=(x, y), xytext=(x + dx, y + dy), fontsize=8, color=INK,
                    ha="left" if dx > 0 else "right", va="center")
    for x, y, text in ((-37.40, 0.392, "antinematic"), (-36.75, 0.3745, "canted"),
                            (-35.36, 0.3765, "AN3"), (-34.55, 0.392, "ferro-\nmagnetic"),
                            (-35.62, 0.3985, "disordered")):
        ax.text(x, y, text, color=INK, ha="center", va="center", fontsize=8)
    ax.annotate("canted", xy=(-34.74, 0.3722), xytext=(-34.30, 0.3772), fontsize=8, ha="center", color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7, shrinkA=2, shrinkB=0))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel(r"Coupling direction $\phi$ (degrees)")
    ax.set_ylabel(r"Temperature $T$")


def main():
    plt.rcParams.update({"font.size": 8})               # printed at one column width, about 1:1
    fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=450, layout="constrained")
    region(ax)
    ax.tick_params(labelsize=8)
    ax.set_xticks([-38, -37, -36, -35])
    ax.spines[["top", "right"]].set_visible(False)
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "top_region.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
