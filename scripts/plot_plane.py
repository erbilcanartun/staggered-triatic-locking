"""Draw the phase diagram as filled regions bounded by the bisected boundaries.

Input: results/plane_boundaries.csv and plane_l3.csv (rows of the scan), plane_tops.csv and
plane_low.csv (scan.py extra: the nearly horizontal tops and the boundaries below T = 0.02),
multicritical_points.txt (M1, M2). The T = 0 ends are exact: J = 0 (phi = -90), J = 4|K|
(phi = -14.036) and K -> infinity (phi = 90).

Run:  python -m scripts.plot_plane
"""
import csv
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .paths import FIGURES_DIR, RESULTS_DIR
from matplotlib.patches import Polygon, Rectangle

NAMES = {"D": "disordered", "F": "ferromagnetic", "N": "nematic", "AN": "antinematic",
         "C": "canted", "L3": "staggered triatic (AN3)", "?": "undecided"}
COLORS = {"D": "#f9f9f9", "F": "#257de0", "N": "#008a17", "AN": "#00b894", "C": "#f2a600",
          "L3": "#ec4647", "?": "#666666"}
INK, INK2, GRID = "#191919", "#666666", "#c2c2c2"


def main():
    rows = {}
    for r in csv.DictReader((RESULTS_DIR / "plane_boundaries.csv").open()):
        rows.setdefault((r["below"], r["above"]), []).append((float(r["phi_deg"]), float(r["T"])))
    for v in rows.values():
        v.sort(key=lambda q: q[1])                       # by temperature
    tops = [(float(r["phi_deg"]), float(r["T_top"]), r["below"])
            for r in csv.DictReader((RESULTS_DIR / "plane_tops.csv").open())]
    low = [(float(r["T"]), float(r["AN_C_deg"]), float(r["C_F_deg"]))
           for r in csv.DictReader((RESULTS_DIR / "plane_low.csv").open())]
    found = dict(re.findall(r"(M[12]) = \(phi, T\) = \((-?[0-9.]+, [0-9.]+)\)",
                            (RESULTS_DIR / "multicritical_points.txt").read_text()))
    m1, m2 = (tuple(float(v) for v in found[k].split(", ")) for k in ("M1", "M2"))
    t_xy = max(T for p, T, _ in tops if p == 0.0)        # pure first harmonic; the same at phi = +-90

    an_c = [(-90.0, 0.0)] + [(a, T) for T, a, _ in low] + rows[("AN", "C")] + [m2]
    c_f = [(-math.degrees(math.atan(0.25)), 0.0)] + [(b, T) for T, _, b in low] + rows[("C", "F")] + [m1]
    an_d = ([m2] + [q for q in rows[("AN", "D")] if q[0] > -60]
            + sorted(((p, T) for p, T, _ in tops if p < 0), reverse=True) + [(-90.0, t_xy)])
    f_n = [(90.0, 0.0)] + rows[("F", "N")]
    corner = (f_n[-1][0], np.interp(f_n[-1][0], [p for p, _, _ in tops], [T for _, T, _ in tops]))
    d_f = ([m1] + [q for q in rows[("D", "F")] if q[0] < 0]
           + [(p, T) for p, T, lab in tops if p >= 0 and lab == "F"] + [corner])
    d_n = [corner] + [(p, T) for p, T, lab in tops if lab == "N"] + [(90.0, t_xy)]
    regions = {"AN": an_c + an_d[1:],
               "C": an_c + [m1] + c_f[::-1][1:],
               "F": c_f + d_f[1:] + f_n[::-1],
               "N": f_n + d_n[1:]}

    plt.rcParams.update({"font.size": 8})               # printed at one column width, about 1:1
    fig, ax = plt.subplots(figsize=(3.4, 2.45), layout="constrained")
    ax.set_facecolor(COLORS["D"])
    for k, pts in regions.items():
        ax.add_patch(Polygon(pts, closed=True, facecolor=COLORS[k], edgecolor="none"))
    for pts in (an_c, c_f, an_d, d_f, f_n, d_n):
        ax.plot([q[0] for q in pts], [q[1] for q in pts], color=INK, lw=0.9, solid_joinstyle="round")

    l3 = sorted((float(r["T"]), float(r["lower_deg"]), float(r["upper_deg"]))
                for r in csv.DictReader((RESULTS_DIR / "plane_l3.csv").open()))
    foot = (-math.degrees(math.atan(0.5)), 0.0)          # bare angle 60 degrees: J = 2|K|
    mid = [foot] + [(0.5 * (v[1] + v[2]), v[0]) for v in l3] + [(0.5 * (m1[0] + m2[0]), 0.5 * (m1[1] + m2[1]))]
    ax.fill_betweenx([v[0] for v in l3], [v[1] for v in l3], [v[2] for v in l3], color=COLORS["L3"], lw=0)
    ax.plot([q[0] for q in mid], [q[1] for q in mid], color=COLORS["L3"], lw=2, solid_capstyle="butt")
    ax.annotate("staggered\ntriatic (AN3)", xy=mid[len(mid) // 2], xytext=(-62, 0.36), fontsize=8,
                color=INK, ha="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7, shrinkA=2, shrinkB=0))
    ax.add_patch(Rectangle((-38.0, 0.370), 4.0, 0.032, fill=False, edgecolor=INK, lw=0.7))
    ax.annotate(r"$M_1$, $M_2$", xy=(-34.2, 0.395), xytext=(-12, 0.60), fontsize=8, color=INK,
                ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))

    for x, y, k, c in [(22, 0.75, "F", "#ffffff"), (74, 1.20, "N", "#ffffff"), (-68, 0.70, "AN", INK),
                       (-45, 0.10, "C", INK), (-33, 1.25, "D", INK)]:
        ax.text(x, y, NAMES[k], color=c, ha="center", va="center", fontsize=8)
    ax.set_xlabel(r"Coupling direction $\phi$ (degrees)")
    ax.set_ylabel(r"Temperature $T$")
    ax.set_xticks(np.arange(-90, 91, 30))
    ax.set_xlim(-90, 90)
    ax.set_ylim(0, 1.5)
    ax.tick_params(colors=INK2, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "plane.pdf")
    fig.savefig(FIGURES_DIR / "plane.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
