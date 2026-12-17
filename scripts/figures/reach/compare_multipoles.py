"""Compare two reach scans on the same PBH mass and detector grid.

Each input is the band_edges.csv produced by scripts/reach/rank_channels.py.
Each model independently selects the best detector, channel, alpha and decay
constant at each mass. A missing edge means there was no eligible source for that
detector. The comparison never assigns a numerical ratio to such a gap.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from pbh_sr.paths import DATA_DIR, RUNS_DIR
from pbh_sr.plotting.plot_detector_bands import BAND_COLORS, MASS_RANGE, REACH_RANGE, _event_curves
from pbh_sr.plotting.plot_detector_reaches import draw_event_radii, styles
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


REFERENCE = DATA_DIR / "reference" / "reach"


def read_edges(path, *, case=None):
    """Index positive upper edges by mass and detector, retaining empty cells."""
    cells = {}
    path = Path(path)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        interacting = "max_fa_GeV" in (reader.fieldnames or ())
        if case is not None and interacting != (case == "interacting"):
            raise ValueError(f"Expected a {case} band table at {path}")
        for row in reader:
            mass, detector = float(row["mass_solar"]), row["detector"]
            if detector not in styles or not (0 < mass < math.inf):
                raise ValueError(f"Invalid mass or detector in {path} at {mass}, {detector}")
            if (mass, detector) in cells:
                raise ValueError(f"Duplicate cell in {path} at {mass}, {detector}")
            distance = float(row["max_kpc"] or 0.)
            if not (0 <= distance < math.inf):
                raise ValueError(f"Invalid reach in {path} at {mass}, {detector}")
            if distance:
                alpha = float(row["max_alpha"])
                if not row["channel"] or not (0 < alpha < math.inf):
                    raise ValueError(f"Missing peak details in {path} at {mass}, {detector}")
                peak = dict(detector=detector, channel=row["channel"], alpha=alpha, kpc=distance)
                if interacting:
                    fa = float(row["max_fa_GeV"])
                    if not 0 < fa < math.inf:
                        raise ValueError(f"Invalid decay constant in {path} at {mass}, {detector}")
                    peak["fa_GeV"] = fa
                    if row.get("max_status") and row.get("max_end_yr"):
                        peak.update(run_status=row["max_status"], end_yr=float(row["max_end_yr"]))
                    for field in ("h_peak", "frequency_hz", "peak_yr", "duration_yr"):
                        if row.get("max_" + field):
                            peak[field] = float(row["max_" + field])
                cells[mass, detector] = peak
            else:
                cells[mass, detector] = None
    if not cells:
        raise ValueError(f"No mass grid in {path}")
    sources = path.with_name("edge_sources.csv")
    if sources.is_file():
        with sources.open(newline="") as stream:
            # Mass, channel and alpha alone do not identify an interacting signal.
            status = {(float(r["mass_solar"]), r["channel"], float(r["alpha"]),
                       float(r["coupling"]) if interacting else None):
                      (r["run_status"], float(r["end_yr"])) for r in csv.DictReader(stream)}
        for (mass, _), peak in cells.items():
            if peak:
                key = mass, peak["channel"], peak["alpha"], peak.get("fa_GeV")
                measured = status.get(key)
                if measured is None:
                    raise ValueError(f"Missing source in {sources} for {key}")
                if "run_status" in peak and (peak["run_status"], peak["end_yr"]) != measured:
                    raise ValueError(f"Inconsistent status in {sources} for {key}")
                peak["run_status"], peak["end_yr"] = measured
    return cells


def difference(mass, old, new, radius, *, interacting=False):
    """A matched pair of maxima, or an explicit change of eligibility."""
    status = {(True, True): "both", (False, True): "gained",
              (True, False): "lost", (False, False): "neither"}[bool(old), bool(new)]
    record = {"mass_solar": mass, "status": status, "radius_kpc": radius}
    for key, peak in (("old", old), ("new", new)):
        for attr in ("detector", "channel", "alpha", "kpc"):
            record[f"{key}_{attr}"] = peak[attr] if peak else None
        for attr in ("run_status", "end_yr"):
            record[f"{key}_{attr}"] = peak.get(attr) if peak else None
        if interacting:
            for attr in ("fa_GeV", "h_peak", "frequency_hz", "peak_yr", "duration_yr"):
                record[f"{key}_{attr}"] = peak.get(attr) if peak else None
        record[f"{key}_to_radius"] = peak["kpc"]/radius if peak else None
    ratio = new["kpc"]/old["kpc"] if old and new else None
    record["reach_ratio"] = ratio
    record["change_percent"] = 100*(ratio - 1) if ratio is not None else None
    return record


def compare(old, new, radius_curve):
    """Return detector-specific pairs and the envelope over detectors at each mass."""
    if old.keys() != new.keys():
        raise ValueError("Scans have different detector or mass grids")
    formats = {"fa_GeV" in peak for cells in (old, new) for peak in cells.values() if peak}
    if len(formats) > 1:
        raise ValueError("Use matching free or interacting band tables")
    interacting = True in formats
    masses = sorted({mass for mass, _ in old})
    detectors = sorted({key for _, key in old})
    if len(masses)*len(detectors) != len(old):
        raise ValueError("Missing mass-detector rows. Include explicit blanks for ineligible cells.")
    x, y, _ = radius_curve
    if x[0] > masses[0] or x[-1] < masses[-1]:
        raise ValueError("Reference event radii do not cover the sampled masses")
    radii = np.exp(np.interp(np.log(masses), np.log(x), np.log(y)))
    by_detector, by_mass = [], []
    for mass, radius in zip(masses, radii):
        for detector in detectors:
            pair = difference(mass, old[mass, detector], new[mass, detector], float(radius),
                              interacting=interacting)
            by_detector.append(dict(detector=detector, **pair))

        def winner(cells):
            # Match rank_channels.py, including tie-breaking by detector key.
            peaks = (cells[mass, key] for key in detectors)
            return max(filter(None, peaks), key=lambda p: (p["kpc"], p["detector"]), default=None)

        by_mass.append(difference(mass, winner(old), winner(new), float(radius),
                                  interacting=interacting))
    return by_detector, by_mass


def summarise(rows):
    """Each mass receives equal weight. Restrict ratios to positive, paired entries."""
    paired = [r for r in rows if r["status"] == "both"]
    ratios = [r["reach_ratio"] for r in paired]
    result = dict(masses=len(rows), eligibility=dict(Counter(r["status"] for r in rows)),
                  detector_changes=sum(r["old_detector"] != r["new_detector"] for r in paired),
                  channel_changes=sum(r["old_channel"] != r["new_channel"] for r in paired),
                  alpha_changes=sum(r["old_alpha"] != r["new_alpha"] for r in paired),
                  increases_over_10_percent=sum(q > 1.1 for q in ratios),
                  decreases_over_10_percent=sum(q < .9 for q in ratios),
                  median_ratio=float(np.median(ratios)) if paired else None,
                  smallest_ratio=min(paired, key=lambda r: r["reach_ratio"], default=None),
                  largest_ratio=max(paired, key=lambda r: r["reach_ratio"], default=None))
    interacting = any("old_fa_GeV" in row for row in rows)
    if interacting:
        result["coupling_changes"] = sum(r["old_fa_GeV"] != r["new_fa_GeV"] for r in paired)
    for key in ("old", "new"):
        eligible = [r for r in rows if r[key+"_kpc"] is not None]
        if interacting:
            result[key+"_couplings_GeV"] = dict(Counter(f'{r[key+"_fa_GeV"]:g}' for r in eligible))
        result[key+"_run_status"] = dict(Counter(r[key+"_run_status"] or "unknown" for r in eligible))
        result[key+"_channels"] = dict(Counter(r[key+"_channel"] for r in eligible))
        result[key+"_peak"] = max(eligible, key=lambda r: r[key+"_kpc"], default=None)
        result[key+"_closest_to_radius"] = max(eligible, key=lambda r: r[key+"_to_radius"], default=None)
    a, b = result["old_peak"], result["new_peak"]
    result["ratio_of_grid_maxima"] = b["new_kpc"]/a["old_kpc"] if a and b else None
    return result


def colour(key):
    return BAND_COLORS.get(key, styles[key][1])


def detector_line(ax, mass, values, keys, width):
    """Colour a segment by the nearest sample in log mass, splitting at gaps."""
    valid = np.isfinite(values)
    starts = np.flatnonzero(valid[:-1] & valid[1:])
    points = np.column_stack((mass, values))
    left, right = points[starts], points[starts+1]
    midpoint = np.sqrt(left*right)
    if ax.get_yscale() == "linear":
        midpoint[:, 1] = (left[:, 1]+right[:, 1])/2
    for endpoint, offset in ((left, 0), (right, 1)):
        segments = np.stack((endpoint, midpoint), axis=1)
        colors = [colour(keys[i+offset]) for i in starts]
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=width,
                                         capstyle="round", zorder=3))
    for i in np.flatnonzero(isolated(valid)):
        ax.plot(mass[i], values[i], ".", color=colour(keys[i]), ms=5, zorder=3)


def isolated(valid):
    """Flag samples that would disappear in a line plot."""
    return valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]



def draw(rows, curves, dest, use_tex, control=None, *, case="free", lines=None,
         stem=None, mark_previous=False, title_suffix=""):
    masses = np.array([r["mass_solar"] for r in rows])
    keys = [r["new_detector"] for r in rows]
    old, new, ratio = (np.array([r[field] for r in rows], float)
                       for field in ("old_kpc", "new_kpc", "reach_ratio"))
    finite = ratio[np.isfinite(ratio)]
    # Only clip the display. The ratio and both tables retain every eligible maximum.
    lower = int(math.log10(REACH_RANGE[0]))
    with plt.rc_context({"font.family": "serif", "text.usetex": use_tex, "font.size": 11,
                         "font.serif": ["Computer Modern Roman" if use_tex else "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.labelsize": 14,
                         "axes.linewidth": .85, "lines.solid_capstyle": "round"}):
        fig, (ax, delta) = plt.subplots(2, 1, sharex=True, figsize=(8.8, 7.1),
                                       gridspec_kw={"height_ratios": [2.5, 1]})
        fig.subplots_adjust(left=.113, right=.969, bottom=.107, top=.938, hspace=.075)
        ax.set(xscale="log", yscale="log", xlim=MASS_RANGE, ylim=REACH_RANGE,
               ylabel=r"$d_{\max}\ [\mathrm{kpc}]$")
        ax.set_xticks(10.**np.arange(-14, 1, 2))
        ax.set_yticks(10.**np.arange(lower, 7, 4))
        label = r"10^{13}\leq f_a/\mathrm{GeV}\leq10^{16}" if case == "interacting" else r"f_a=\infty"
        if lines is not None:
            label += rf"\quad ({lines}\ \mathrm{{transition\ lines}})"
        ax.set_title("$" + label + "$" + title_suffix, loc="right", pad=8)
        draw_event_radii(ax, curves, REACH_RANGE[1])
        ax.text(.027, .947, r"$>1$ event per year", transform=ax.transAxes, va="center")
        detector_line(ax, masses, new, keys, 3.0)
        previous, = ax.plot(masses, old, color="#232323", lw=1.1, ls=(0, (4, 3)),
                            label="Previous best reach", zorder=4)
        unique = isolated(np.isfinite(old))
        ax.plot(masses[unique], old[unique], "o", ms=3, color="#232323", zorder=4)
        guides = [previous]
        if control is not None:
            control_line, = ax.plot(masses, control, lw=1.15, ls=":", color="#75519c", zorder=5,
                                    label="Recalculated 56 lines")
            guides.append(control_line)
        if case == "interacting" or mark_previous:
            prior = np.array([r.get("old_run_status") not in (None, "complete") for r in rows])
            if prior.any():
                prior_points, = ax.plot(masses[prior], old[prior], "^", markersize=3.4, mew=.8,
                                        mec=".22", mfc="white", zorder=6, label="Previous partial run")
                guides.append(prior_points)
        partial = np.array([r.get("new_run_status") not in (None, "complete") for r in rows])
        if partial.any():
            burst, = ax.plot(masses[partial], new[partial], "o", markersize=3.1, mew=.8,
                             mec=".22", mfc="white", zorder=6,
                             label="Updated partial run" if case == "interacting" or mark_previous
                             else "Peak before a burst stop")
            guides.append(burst)
        guide_y = .32 if case == "interacting" or mark_previous else .292
        previous_key = ax.legend(handles=guides, loc="lower right", bbox_to_anchor=(.966, guide_y),
                                 fontsize=10, frameon=False, borderaxespad=0, handlelength=2.1)
        ax.add_artist(previous_key)
        handles = []
        for k in styles:
            if k in keys:
                name = styles[k][0].split(" (")[0].replace("m³", r"m$^3$")
                handles.append(Line2D([], [], lw=2.6, color=colour(k), label=name))
        if handles:
            ax.legend(handles=handles, title="Updated best reach by detector",
                      loc="lower right", bbox_to_anchor=(.966, .046),
                      ncol=3 if len(handles) > 6 else 2, frameon=False,
                      borderaxespad=0, handlelength=2.1, handletextpad=.6,
                      columnspacing=1.1, fontsize=10, alignment="left")
        delta.set(xlabel=r"$M_{\mathrm{PBH}}\ [M_\odot]$",
                  ylabel=r"$d_{\max}^{\mathrm{new}}/d_{\max}^{\mathrm{old}}$")
        if finite.size:
            lo, hi = min(min(finite), 1.), max(max(finite), 1.)
            if hi/lo > 6:
                delta.set_yscale("log")
                delta.set_ylim(lo/1.8, hi*1.95)
                if hi/lo < 200:
                    ticks = [q*10.**i for i in range(math.floor(math.log10(lo))-1,
                                                       math.ceil(math.log10(hi))+2)
                             for q in (1, 2, 5) if lo/1.3 <= q*10.**i <= hi*1.3]
                    delta.yaxis.set_major_locator(FixedLocator(ticks))
                    delta.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            else:
                pad = max(.015, .15*(hi-lo))
                delta.set_ylim(max(0, lo-pad), hi+pad)
            detector_line(delta, masses, ratio, keys, 1.7)
        else:
            delta.text(.5, .75, "No paired eligible signals in this grid", transform=delta.transAxes, ha="center")
        delta.axhline(1., color=".3", lw=.9, ls="--", zorder=2)
        for axis in ax, delta:
            axis.yaxis.set_minor_locator(NullLocator())
            axis.xaxis.set_minor_locator(NullLocator())
            axis.set_axisbelow(True)
            axis.grid(True, which="major", color=".85", lw=.6, ls="--")
            axis.tick_params(direction="out", length=3.5, width=.8, pad=4)
        filename = stem or f"{case}_reach_comparison"
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"{filename}.{ext}", dpi=250)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("free", "interacting"), default="free",
                        help="Use matching reference tables and plot labels")
    parser.add_argument("--lines", type=int, choices=(127, 267), help="Transition count in the updated scan")
    parser.add_argument("--old", type=Path, help="Previous band_edges.csv for this case")
    parser.add_argument("--new", required=True, type=Path, help="Updated band_edges.csv")
    parser.add_argument("--radii", type=Path, default=REFERENCE / "pbhbounds_remnant_event_radius.csv")
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "compare")
    parser.add_argument("--control", type=Path, help="Recalculated original 56-line band_edges.csv")
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()
    curves = _event_curves(args.radii)
    old = args.old or REFERENCE / args.case / "band_edges.csv"
    updated = read_edges(args.new, case=args.case)
    by_detector, by_mass = compare(read_edges(old, case=args.case), updated, curves[0])
    control = None
    if args.control:
        cd, cm = compare(read_edges(args.control, case=args.case), updated, curves[0])
        for full, matched in ((by_detector, cd), (by_mass, cm)):
            for row, other in zip(full, matched, strict=True):
                row["control_kpc"] = other["old_kpc"]
                row["control_channel"] = other["old_channel"]
                if args.case == "interacting":
                    for attr in ("detector", "alpha", "fa_GeV", "run_status", "end_yr"):
                        row["control_" + attr] = other["old_" + attr]
                row["new_over_control"] = other["reach_ratio"]
        control = np.array([r["old_kpc"] for r in cm], float)
    # This earlier comparison shares CSV filenames with plot_physics_update.
    saved = args.output_dir / "summary.json"
    if saved.is_file() and "model" in json.loads(saved.read_text()):
        parser.error(f"{args.output_dir} contains a physics-update comparison. Choose another --output-dir.")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, rows in (("by_detector", by_detector), ("by_mass", by_mass)):
        with (args.output_dir / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    keys = sorted({r["detector"] for r in by_detector})
    summary = {"envelope": summarise(by_mass),
               "detectors": {k: summarise([r for r in by_detector if r["detector"] == k]) for k in keys}}
    if args.control:
        summary["against_recalculated_56"] = summarise(cm)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    draw(by_mass, curves, args.output_dir, not args.no_tex, control, case=args.case, lines=args.lines)
    print(f"Compared {len(keys)} detectors at {len(by_mass)} masses. Files saved in {args.output_dir}")


if __name__ == "__main__":
    main()
