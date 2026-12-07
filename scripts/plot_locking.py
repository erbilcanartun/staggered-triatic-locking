"""Plot the plateau in the sink angle and the scaling at its edges."""
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .boundary_scaling import grid_sink_angle
from .lockin import NGRID, at
from .plot_plane import COLORS, INK
from .plot_top import read_map
from .paths import FIGURES_DIR, RESULTS_DIR

TCUT = 0.37


def edge_slopes(report):
    """Assign each stored two-point log slope to the geometric mean of its distances."""
    curves = {}
    for line in report.splitlines():
        header = re.match(r"T = ([\d.]+), (lower|upper) edge", line)
        if header:
            temp, edge = header.groups()
            curve = curves[float(temp), edge] = []
            previous = None
        elif line.lstrip().startswith("distance"):
            distance = float(line.split()[1].rstrip(":"))
            if previous is not None:
                curve.append((math.sqrt(distance * previous), float(line.split()[-1])))
            previous = distance
    return curves


def plot_plateau(ax):
    poly, _, _ = read_map()
    edge = {pair: phi for pair, samples in poly.items() for phi, temp in samples if temp == TCUT}
    marks = [edge[("AN", "C")], edge[("C", "L3")], edge[("L3", "C")], edge[("C", "F")]]
    phis = set(np.round(np.arange(-38.6, -34.15, 0.05), 4))
    for m in marks:                                      # dense near the boundaries
        for d in (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02):
            phis.update((m - d, m + d))
    xs, ys = [], []
    for phi in sorted(phis):
        lab, _ = at(phi, TCUT)
        if lab == "C":
            ang = math.degrees(grid_sink_angle(math.cos(math.radians(phi)) / TCUT,
                                               math.sin(math.radians(phi)) / TCUT, NGRID))
        else:
            ang = {"AN": 90.0, "L3": 60.0, "F": 0.0}.get(lab, float("nan"))
        xs.append(phi)
        ys.append(ang)
    ax.plot(xs, ys, color=INK, lw=1.7)
    ax.plot(marks[1:3], [60, 60], color=COLORS["L3"], lw=2.6, solid_capstyle="butt")
    ax.text(np.mean(marks[1:3]), 66, "AN3", ha="center")
    ax.set(xlim=(-38.6, -34.15), ylim=(-5, 99), yticks=[0, 30, 60, 90],
           xlabel=r"Coupling direction $\phi$ (degrees)", ylabel=r"Sink angle $t^*$ (degrees)",
           title=r"(a)  Locking plateau at $T=0.37$")


def main():
    fig, (plateau, edge) = plt.subplots(1, 2, figsize=(7.7, 3.0), layout="constrained")
    plot_plateau(plateau)
    text = (RESULTS_DIR / "angle_beta.txt").read_text()
    beta = float(text.splitlines()[0].split("=")[1])
    edge.axhline(beta, color="0.35", ls=":", lw=1.2)
    colors = {0.1: "#2462a0", 0.3: "#a34d22"}
    for (temp, side), values in edge_slopes(text).items():
        x, y = zip(*values)
        edge.semilogx(x, y, color=colors[temp], lw=.9, ls="-" if side == "lower" else "--",
                      marker="o" if side == "lower" else "+", ms=4, mfc="none")
    edge.set(xlabel=r"Angular distance $|\phi-\phi_c|$ (degrees)",
             ylabel="Effective angular exponent",
             title="(b)  Scaling at the two edges", ylim=(.84, 1.49))
    edge.text(2e-9, .905, rf"$\beta_{{\rm ang}} = {beta:.4f}$", fontsize=9)
    handles = [Line2D([], [], color=c, label=f"T = {t:.2f}") for t, c in colors.items()]
    handles += [Line2D([], [], color="0.25", marker=m, mfc="none", ls=ls, label=side)
                for side, m, ls in (("Lower edge", "o", "-"), ("Upper edge", "+", "--"))]
    edge.legend(handles=handles, frameon=False, loc="upper left", fontsize=9)
    for ax in (plateau, edge):
        ax.spines[["right", "top"]].set_visible(False)
        ax.title.set_fontsize(11)
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "locking_scaling.pdf")
    fig.savefig(FIGURES_DIR / "locking_scaling.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
