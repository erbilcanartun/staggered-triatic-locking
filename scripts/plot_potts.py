"""Plot the reduced Potts recursion, AN3 band width and locking threshold.

Data: results/potts_band_T010.txt, potts_band_T030.txt, potts_xc.txt (potts_band.py).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .potts_band import predicted_line
from .potts_margin import saddle_node, wmap
from .paths import FIGURES_DIR, RESULTS_DIR

MC, _ = saddle_node()


def rows(name, ncol):
    return [[float(v) for v in l.split()] for l in (RESULTS_DIR / name).read_text().splitlines()
            if l and l[0] != "#" and len(l.split()) == ncol]


def main():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7})  # printed at text width, about 1:1
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    w = np.linspace(0, 1, 2001)
    for m, c, lab in ((9.0, "#1f6fb4", "$m=9$ ($d=3$)"), (MC, "k", "$m=m_c$"), (10.0, "#c0392b", "$m=10$")):
        axs[0].plot(w, wmap(w, m) - w, color=c, lw=1.4 if m != MC else 1.0, ls="-" if m != MC else "--", label=lab)
    axs[0].axhline(0, color="0.5", lw=0.6)
    axs[0].set_xlim(0, 0.4)
    axs[0].set_ylim(-0.03, 0.06)
    axs[0].set_xlabel("relative weight $w$ of the $180^\\circ$ peak")
    axs[0].set_ylabel("$w'-w$")
    axs[0].set_title("(a) reduced Potts recursion")
    axs[0].legend(frameon=False, loc="lower right")
    ax = axs[1:]
    for T, c in ((0.10, "#1f6fb4"), (0.30, "#c0392b")):
        d = [r for r in rows(f"potts_band_T0{int(round(T * 100)):02d}.txt", 4) if r[3] > 1e-9]
        ax[0].semilogy([r[0] for r in d], [r[3] for r in d], "o-", color=c, label=f"$T={T:.2f}$")
    ax[0].axvline(MC, color="k", ls=":", lw=1)
    ax[0].text(MC - 0.004, 1e-5, "$m_c$", rotation=0, ha="right", va="bottom", fontsize=8)
    ax[0].set_xlabel("recursion exponent $m$")
    ax[0].set_ylabel("width of AN3 in $\\phi$ (degrees)")
    ax[0].set_title("(b) width of the AN3 band")
    ax[0].legend(frameon=False)
    x = np.array([r[0] for r in rows("potts_xc.txt", 4)])
    xc = np.array([r[1] for r in rows("potts_xc.txt", 4)])
    u = 1 / np.sqrt(MC - x)
    ax[1].plot(u, np.log(1 / xc), "o", color="#1f6fb4")
    uu = np.linspace(u.min(), u.max(), 50)
    intercept, slope = predicted_line(x, xc, MC)
    ax[1].plot(uu, intercept + slope * uu, "k--", lw=1, label="Predicted slope")
    ax[1].set_xlabel("$1/\\sqrt{m_c-m}$")
    ax[1].set_ylabel("$\\ln(1/x_c)$")
    ax[1].set_title("(c) locking threshold")
    ax[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "potts_band.png", dpi=170)
    fig.savefig(FIGURES_DIR / "potts_band.pdf")


if __name__ == "__main__":
    main()
