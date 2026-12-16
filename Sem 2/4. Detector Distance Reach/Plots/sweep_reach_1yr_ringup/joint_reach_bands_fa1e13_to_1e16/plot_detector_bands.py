"""Detector reach envelopes, with overlapping regions assigned to the larger reach."""
import csv
import sys
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plot_detector_reaches import abundance_radius_curves, draw_event_radii, styles


MASS_RANGE = (1e-14, 1.)
REACH_RANGE = (1e-20, 1e6)
BAND_COLORS = {"dali_ii": "#2455be"}


def _event_curves(radius_csv):
    keys = ("remnant_mass_solar", "galactic_radius_kpc", "radius_f1_kpc", "radius_f1em4_kpc")
    with Path(radius_csv).open(newline="") as stream:
        data = np.array([[float(r[key]) for key in keys] for r in csv.DictReader(stream)]).T
    if not np.all(np.isfinite(data) & (data > 0)) or not np.all(np.diff(data[0]) > 0):
        raise ValueError("Invalid remnant event radii")
    if data[0, 0] > MASS_RANGE[0] or data[0, -1] < MASS_RANGE[1]:
        raise ValueError("Event radii do not cover the plotted mass range")
    return abundance_radius_curves(*data)


def _log_intervals(x, edges):
    """Split each continuous mass interval where any two log-linear edges cross."""
    for j in range(len(x) - 1):
        left, right = edges[j], edges[j + 1]
        active = np.flatnonzero(np.isfinite(left[:, 1]) & np.isfinite(right[:, 1]))
        if not active.size:
            continue
        first, last = left[active].ravel(), right[active].ravel()
        a, b = np.triu_indices(len(first), k=1)
        start, end = first[a] - first[b], last[a] - last[b]
        crosses = start * end < 0
        fractions = start[crosses] / (start[crosses] - end[crosses])
        cuts = np.unique(np.r_[0., fractions, 1.])
        for begin, finish in zip(cuts[:-1], cuts[1:]):
            position = np.array([begin, finish])
            xs = x[j] + position * (x[j + 1] - x[j])
            bounds = left[active, :, None] + (right[active] - left[active])[:, :, None] * position
            yield active, xs, bounds


def _visible(bounds):
    """Assign the common area to the detector with the higher upper edge."""
    # Edge ordering is constant inside each interval. A stronger band starts
    # obscuring every weaker band at its lower edge, wherever they overlap.
    order = np.argsort(-bounds[:, 1].mean(axis=1), kind="stable")
    ceiling = np.full(bounds.shape[-1], np.inf)
    for i in order:
        lower, upper = bounds[i]
        if lower.mean() <= ceiling.mean():
            yield i, lower, np.minimum(upper, ceiling), upper.mean() <= ceiling.mean()
        ceiling = np.minimum(ceiling, lower)


def _draw_bands(ax, masses, bands):
    keys = list(bands)
    if not keys:
        raise ValueError("Expected detector bands")
    values = np.asarray([bands[key] for key in keys], dtype=float)
    if values.shape != (len(keys), 2, len(masses)):
        raise ValueError("Each detector needs a lower and upper reach for every mass")
    values = values.transpose(2, 0, 1)
    available = np.all(np.isfinite(values), axis=2) & (values[:, :, 1] > 0)
    if np.any(available & (values[:, :, 0] > values[:, :, 1])):
        raise ValueError("Lower reach exceeds upper reach")
    # A zero minimum extends to the bottom of the logarithmic display.
    values = np.where(values > 0, values, np.minimum(values[:, :, 1:], REACH_RANGE[0]))
    edges = np.log10(np.where(available[:, :, None], values, np.nan))
    colors = [BAND_COLORS.get(key, styles[key][1]) for key in keys]
    tints = [.54 + .46 * np.array(to_rgb(color)) for color in colors]
    regions = [[] for _ in keys]
    lines, strokes = [], []
    # Join adjacent slices before drawing so PDF viewers cannot show seams.
    for active, xs, bounds in _log_intervals(np.log10(masses), edges):
        for local, low, top, exposed in _visible(bounds):
            i = active[local]
            if np.any(top > low):
                left = (xs[0], low[0], top[0])
                if not regions[i] or not np.allclose(regions[i][-1][-1], left, atol=1e-10, rtol=0):
                    regions[i].append([left])
                regions[i][-1].append((xs[1], low[1], top[1]))
            if exposed:
                lines.append(10. ** np.column_stack((xs, top)))
                strokes.append(colors[i])

    # Preserve single eligible samples without connecting across detector gaps.
    isolated = available.copy()
    isolated[1:] &= ~available[:-1]
    isolated[:-1] &= ~available[1:]
    for j in np.flatnonzero(isolated.any(axis=1)):
        active = np.flatnonzero(available[j])
        for local, low, top, exposed in _visible(edges[j, active, :, None]):
            i = active[local]
            if isolated[j, i]:
                ax.vlines(masses[j], 10. ** low[0], 10. ** top[0], color=colors[i], lw=1.)
                if exposed:
                    ax.plot(masses[j], 10. ** top[0], ".", ms=3.5, color=colors[i])

    polygons, fills, handles = [], [], []
    for i, sections in enumerate(regions):
        if not sections:
            continue
        for section in sections:
            xs, low, high = np.transpose(section)
            corners = np.column_stack((np.r_[xs, xs[::-1]], np.r_[low, high[::-1]]))
            polygons.append(10. ** corners)
            fills.append(tints[i])
        name = styles[keys[i]][0].replace(" (broadband)", "").replace(" (simplified)", "")
        name = name.replace("m³", r"m$^3$")
        handles.append(Patch(facecolor=tints[i], edgecolor=colors[i], lw=.7, label=name))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(.02, .69), ncol=3,
              frameon=False, fontsize=8.7, handlelength=1.35, columnspacing=1.25,
              labelspacing=.37, handletextpad=.48, borderaxespad=0)
    ax.add_collection(PolyCollection(polygons, facecolors=fills, edgecolors="none",
                                     antialiased=False, zorder=.2))
    ax.add_collection(LineCollection(lines, colors=strokes, linewidths=1.35,
                                     capstyle="round", zorder=2.))


def plot_bands(masses, bands, radius_csv, stem, *,
               coupling_label=r"$10^{13}\leq f_a/\mathrm{GeV}\leq10^{16}$"):
    """Save a PNG and PDF. Each detector maps to (low, high) in kpc, NaN for gaps."""
    masses = np.asarray(masses, float)
    if masses.ndim != 1 or not np.all(np.isfinite(masses) & (masses > 0)) or np.any(np.diff(masses) <= 0):
        raise ValueError("Masses must be positive and increasing")
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    curves = _event_curves(radius_csv)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Computer Modern Roman"],
                         "text.usetex": True, "mathtext.fontset": "cm", "font.size": 11,
                         "axes.labelsize": 14, "axes.titlesize": 13,
                         "axes.linewidth": .85, "lines.solid_capstyle": "round"}):
        fig, ax = plt.subplots(figsize=(8.8, 6.9))
        fig.subplots_adjust(left=.108, right=.972, bottom=.111, top=.932)
        ax.set(xscale="log", yscale="log", xlim=MASS_RANGE, ylim=REACH_RANGE,
               xlabel=r"$M_{\mathrm{PBH}}\ [M_\odot]$", ylabel=r"$d_{\max}\ [\mathrm{kpc}]$")
        ax.set_xticks(10. ** np.arange(-14, 1, 2))
        ax.set_yticks(10. ** np.arange(-20, 7, 2))
        ax.minorticks_off()
        ax.tick_params(which="major", direction="out", length=3.5, width=.8, pad=4)
        ax.grid(True, which="major", color=".85", lw=.6, ls="--")
        ax.set_axisbelow(True)
        ax.set_title(coupling_label, loc="right", pad=9)
        draw_event_radii(ax, curves, REACH_RANGE[1])
        ax.text(.036, .958, r"$>1$ event per year", transform=ax.transAxes,
                fontsize=11, va="center", color="#232323")
        _draw_bands(ax, masses, bands)
        for ext in ("pdf", "png"):
            fig.savefig(f"{stem}.{ext}", dpi=250)
        plt.close(fig)



def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    with (HERE / "band_edges.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    masses = np.array(sorted({float(r["mass_solar"]) for r in rows}))
    bands = {}
    for key in styles:
        selected = sorted((r for r in rows if r["detector"] == key),
                          key=lambda r: float(r["mass_solar"]))
        if not selected:
            continue
        if not np.array_equal(masses, [float(r["mass_solar"]) for r in selected]):
            raise ValueError(f"Inconsistent mass sampling for {key}")
        bands[key] = tuple(np.array([float(r[edge]) if r[edge] else np.nan for r in selected])
                           for edge in ("min_kpc", "max_kpc"))

    radius_csv = HERE.parent / "transition_fa1e18_eighth_decade" / "pbhbounds_remnant_event_radius.csv"
    plot_bands(masses, bands, radius_csv, args.output_dir / "joint_detector_reach")


if __name__ == "__main__":
    main()
