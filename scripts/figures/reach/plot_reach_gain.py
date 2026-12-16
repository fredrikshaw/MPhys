"""Change in the maximum reach over detectors relative to 422 to 322 alone."""
import csv
from pathlib import Path
from pbh_sr.paths import DATA_DIR, PROJECT_ROOT
from argparse import ArgumentParser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = DATA_DIR / "reference" / "reach" / "interacting"
COLOURS = {"844->544": "#2356b7", "844->644": "#008982",
           "866->766": "#72439d", "644->544": "#b5590f"}


def panel(ax, rows, scale):
    x = np.arange(len(rows))
    y = np.array([float(row["reach_ratio"]) for row in rows])
    channels = [row["channel"] for row in rows]
    labels = [f'{float(row["mass_solar"]) / 10.**scale:.3g}' for row in rows]
    colors = [COLOURS[ch] for ch in channels]
    if scale == -12:
        ax.set_yscale("log")
        ax.set_ylim(.88, 11500.)
        ax.set_yticks([1, 10, 100, 1000, 10000])
    else:
        ax.set_ylim(.98, 2.16)
        ax.set_yticks(np.arange(1, 2.2, .25))
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.6, color=".85", ls="--")
    ax.set_xlim(-.58, len(rows)-.42)
    ax.set_xticks(x, labels)
    ax.set_xlabel(r"$M_{\rm PBH}\ [10^{" + str(scale) + r"}\,M_\odot]$", labelpad=7)
    ax.axhline(1, color=".35", lw=.8)
    ax.vlines(x, 1., y, colors=colors, lw=2.)
    ax.scatter(x, y, s=33, c=colors, zorder=3)
    for xi, yi, col in zip(x, y, colors):
        label = f"{yi:.0f}" if yi >= 100 else f"{yi:.3g}"
        ax.annotate(r"$" + label + r"\times$", xy=(xi, yi), xytext=(0, 7),
                    textcoords="offset points", ha="center", color=col, fontsize=10)
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=5.6, color=COLOURS[ch],
                      label="$" + ch.replace("->", r"\to ") + "$")
               for ch in dict.fromkeys(channels)]
    ax.legend(handles=handles, ncol=len(handles), loc="lower center",
              bbox_to_anchor=(.5, 1.02), handlelength=.9, handletextpad=.4,
              frameon=False, borderaxespad=0, columnspacing=1.35, fontsize=10)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "figures" / "reach")
    parser.add_argument("--no-tex", action="store_true", help="Use built-in Matplotlib fonts without LaTeX.")
    args = parser.parse_args()
    with (HERE/"best_reach_by_mass.csv").open(newline="") as handle:
        gains = [row for row in csv.DictReader(handle) if float(row["reach_ratio"] or 0.) > 1.00001]
    plt.rcParams.update({"text.usetex": not args.no_tex, "font.family": "serif",
                         "font.serif": ["DejaVu Serif" if args.no_tex else "Computer Modern Roman"], "font.size": 11,
                         "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.55))
    fig.subplots_adjust(left=.084, right=.982, bottom=.213, top=.863, wspace=.21)
    axes[0].set_ylabel(r"$d_{\max}/d_{\max}^{422\to322}$", labelpad=6)
    panel(axes[0], [r for r in gains if float(r["mass_solar"])<1e-6], -12)
    panel(axes[1], [r for r in gains if float(r["mass_solar"])>=1e-6], -3)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir/f"reach_gain.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
