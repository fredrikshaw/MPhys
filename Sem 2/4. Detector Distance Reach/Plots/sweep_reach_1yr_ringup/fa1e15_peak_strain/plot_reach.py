"""Annihilation and transition reaches at fixed f_a=1e15 GeV."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MASS_RANGE = (1e-14, 1.)
DISTANCE_RANGE = (1e-14, 1e6)
SNR_THRESHOLD = 8.0
OMITTED = {"ligo_data", "adv_ligo", "mwb_efr", "mwb_dmr"}


def get_radii(comparison):
    path = comparison / "transition_fa1e18_eighth_decade" / "pbhbounds_remnant_event_radius.csv"
    keys = ("remnant_mass_solar", "galactic_radius_kpc", "radius_f1_kpc", "radius_f1em4_kpc")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = np.array([[float(row[key]) for key in keys] for row in rows]).T
    if not np.all(np.isfinite(data) & (data > 0)) or not np.all(np.diff(data[0]) > 0):
        raise ValueError("Invalid remnant event radii")
    if data[0, 0] > MASS_RANGE[0] or data[0, -1] < MASS_RANGE[1]:
        raise ValueError("Event radii must cover the full mass range")
    return data


def draw(rows, family, styles, catalogue, curves, output):
    from detector_filter import RHO_STAR, evaluate
    from plot_detector_reaches import draw_event_radii

    sources = sorted((row for row in rows if row["kind"] == family),
                     key=lambda row: row["mass_solar"])
    alpha, = {row["alpha"] for row in sources}
    channel, = {row["channel"] for row in sources}
    masses = np.array([row["mass_solar"] for row in sources])
    np.testing.assert_allclose(masses, np.geomspace(*MASS_RANGE, 113), rtol=1e-12, atol=0)
    if any(row["coupling"] != "1e15" or row["seed_only"] or row["left_censored"]
           or row["right_censored"] or row["peak_at_last"] for row in sources):
        raise ValueError("Expected resolved interacting peaks for all masses")

    fig, ax = plt.subplots(figsize=(7.15, 5.15))
    fig.subplots_adjust(left=.125, right=.971, bottom=.143, top=.91)
    ax.set(xscale="log", yscale="log", xlim=MASS_RANGE, ylim=DISTANCE_RANGE,
           xlabel=r"$M_{\mathrm{PBH}}\ [M_\odot]$", ylabel=r"$d_{\max}\ [\mathrm{kpc}]$")
    ax.set_xticks(10.**np.arange(-14, 1, 2))
    ax.set_yticks(10.**np.arange(-14, 7, 2))
    ax.minorticks_off()
    ax.tick_params(which="major", direction="out", length=3.5, width=.8, pad=4)
    ax.grid(True, which="major", color=".85", lw=.6, ls="--")
    ax.set_axisbelow(True)

    signal = channel.replace("->", r"\to ") if family == "transition" else f"{channel}+{channel}"
    ax.set_title("$" + signal + "$ " + family, loc="left", pad=9)
    ax.set_title(rf"$f_a=10^{{15}}\,\mathrm{{GeV}}\qquad\alpha={alpha:.2f}$", loc="right", pad=9)
    draw_event_radii(ax, curves, DISTANCE_RANGE[1])
    ax.text(.036, .95, r"$>1$ event per year", transform=ax.transAxes,
            fontsize=11, va="center", color="#232323")

    for key, (_, colour, _, style) in styles.items():
        if key in OMITTED:
            continue
        samples = [evaluate(row, key, catalogue) for row in sources]
        reach = np.array([r["distance_kpc"] * RHO_STAR / SNR_THRESHOLD if r["status"] == "eligible" else np.nan
                          for r in samples])
        valid = np.isfinite(reach)
        isolated = valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]
        ax.plot(masses, reach, color=colour, ls=style, lw=1.5, marker=".",
                markersize=4, markevery=np.flatnonzero(isolated).tolist())
        print(f"{family} {key}: {valid.sum()} eligible, "
              f"{np.count_nonzero(reach >= DISTANCE_RANGE[0])} visible")
    tag = "transition_644_544" if channel == "644->544" else family
    for ext in ("pdf", "png"):
        fig.savefig(output / f"fa1e15_{tag}_reach.{ext}", dpi=250)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, default=HERE.parent)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--transition-644", action="store_true",
                        help="Plot the 644 to 544 transition at its peak-strain coupling.")
    args = parser.parse_args()
    comparison = args.comparison_dir.resolve()
    sys.path[:0] = [str(comparison), str(comparison.parents[1])]
    import GWDetectors as gw
    from detector_filter import band, read_candidates
    from plot_detector_reaches import abundance_radius_curves, styles

    def psd(key, frequency):
        return float(gw.detector_noise_psd(key, np.array([frequency]))[0])

    catalogue = {key: (gw.ALL_DETECTORS[key], gw.detector_response(key), band(key, gw), psd)
                 for key in styles if key not in OMITTED}
    filename = "peak_sources_644_544.csv" if args.transition_644 else "peak_sources.csv"
    rows = list(read_candidates(HERE / filename))
    curves = abundance_radius_curves(*get_radii(comparison))
    args.output_dir.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Computer Modern Roman"],
                         "text.usetex": True, "mathtext.fontset": "cm", "font.size": 11,
                         "axes.labelsize": 14, "axes.titlesize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "axes.linewidth": .85, "lines.solid_capstyle": "round"})
    families = ("transition",) if args.transition_644 else ("annihilation", "transition")
    for family in families:
        draw(rows, family, styles, catalogue, curves, args.output_dir)


if __name__ == "__main__":
    main()

