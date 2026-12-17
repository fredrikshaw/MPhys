"""Plot a revised reach grid beside the previous calculation with the same GW basis.

The archived 127- or 267-line calculation is selected independently for each
case. Each comparison uses the winning source in each run. Empty eligible
sets have no distance or ratio. A missing row in a partial table is different
from a row explicitly stating that no candidate passed the detector cuts.
With --curvature-211 both sides use the fourth-order energy prescription,
and the reference is the previous flat-space 211 annihilation calculation.
"""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path

import numpy as np

from pbh_sr.paths import RUNS_DIR
from pbh_sr.plotting.plot_detector_bands import _event_curves, plot_bands
from pbh_sr.plotting.plot_detector_reaches import styles

if __package__:  # Imported as a module, including during test discovery.
    from . import compare_multipoles as previous
else:  # Executed by filename from a checkout.
    import compare_multipoles as previous


NETWORKS = {"multipole": 127, "all-leading": 267}
STEMS = {"free": "free_field_channel_reach", "interacting": "channel_optimised_reach"}


def baseline(case, model, *, curvature_211=False):
    if curvature_211:
        return previous.REFERENCE / "energy4" / f"{case}-{model}"
    return previous.REFERENCE / (model if case == "free" else f"interacting-{model}")


def load_grid(directory, case):
    """Match each upper edge to its own peak, including the decay constant."""
    path = directory / "band_edges.csv"
    cells = previous.read_edges(path, case=case)
    with (directory / "edge_sources.csv").open(newline="") as stream:
        sources = {}
        for row in csv.DictReader(stream):
            key = (float(row["mass_solar"]), float(row["coupling"]),
                   float(row["alpha"]), row["channel"])
            if key in sources:
                raise ValueError(f"Duplicate peak {key} in {directory}")
            sources[key] = row
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            mass = float(row["mass_solar"])
            peak = cells[mass, row["detector"]]
            if not peak:
                if row["min_kpc"]:
                    raise ValueError(f"Missing upper edge at {mass} in {path}")
                continue
            low = float(row["min_kpc"])
            if not 0 <= low <= peak["kpc"]:
                raise ValueError(f"Invalid lower edge at {mass} in {path}")
            key = (mass, peak.get("fa_GeV", math.inf), peak["alpha"], peak["channel"])
            source = sources[key]
            peak.update(min_kpc=low, kind=source["kind"], coupling=source["coupling"],
                        left_censored=int(source["left_censored"]),
                        right_censored=int(source["right_censored"]),
                        samples_above_half=int(source["samples_above_half"]))
            for column, field in (("h_peak_1kpc", "h_peak"), ("f_peak_hz", "frequency_hz"),
                                  ("t_peak_yr", "peak_yr"), ("duration_yr", "duration_yr")):
                value = float(source[column])
                if not math.isclose(value, float(row["max_" + field]), rel_tol=1e-10):
                    raise ValueError(f"Inconsistent {field} for {key} in {path}")
                peak[field] = value
    return cells


def band_arrays(cells):
    """Order detectors by the publication palette and keep gaps in the curves."""
    masses = np.array(sorted({mass for mass, _ in cells}))
    detectors = {key for _, key in cells}
    bands = {}
    for key in styles:
        if key in detectors:
            bands[key] = np.array([
                (peak["min_kpc"], peak["kpc"]) if peak else (np.nan, np.nan)
                for peak in (cells[mass, key] for mass in masses)
            ]).T
    return masses, bands


def pair_grids(old, new, radius_curve, *, allow_missing=False):
    """Keep missing observations separate from changes of eligibility."""
    missing = old.keys() - new.keys()
    if new.keys() - old.keys() or (missing and not allow_missing):
        raise ValueError("Different detector or mass grids. Use --allow-missing for a subset.")
    aligned = dict.fromkeys(old)
    aligned.update(new)
    by_detector, by_mass = previous.compare(old, aligned, radius_curve)
    missing_masses = {m for m, _ in missing}
    for rows in (by_detector, by_mass):
        for row in rows:
            mass = row["mass_solar"]
            absent = ((mass, row["detector"]) in missing if "detector" in row
                      else mass in missing_masses)
            if absent:
                # A missing detector can change the winner. Keep the reference
                # but leave the updated envelope and ratio unassigned there.
                row["status"] = "missing"
                row["reach_ratio"] = row["change_percent"] = None
                for name in row:
                    if name.startswith("new_"):
                        row[name] = None
            for side, cells in (("old", old), ("new", aligned)):
                peak = cells.get((mass, row[side+"_detector"]))
                for field in ("kind", "coupling", "h_peak", "frequency_hz", "peak_yr",
                              "duration_yr", "left_censored", "right_censored", "samples_above_half"):
                    row[side+"_"+field] = peak[field] if peak else None
    return aligned, by_detector, by_mass


def summary(rows):
    """Compare maxima on sampled cells, retaining the two independent choices."""
    sampled = [r for r in rows if r["status"] != "missing"]
    result = previous.summarise(sampled)
    paired = [r for r in sampled if r["status"] == "both"]
    result.update(missing=len(rows)-len(sampled), paired=len(paired),
                  both_winners_complete=sum(r["old_run_status"] == r["new_run_status"] == "complete"
                                            for r in paired),
                  improved=sum(r["reach_ratio"] > 1 for r in paired),
                  decreased=sum(r["reach_ratio"] < 1 for r in paired))
    return result


def check_destination(dest, case, model, curvature_211):
    """Prevent an explicit output path from replacing a different comparison."""
    saved = dest / "summary.json"
    if saved.is_file():
        metadata = json.loads(saved.read_text())
        prior = (metadata.get("case"), metadata.get("model"), metadata.get("curvature_211", False))
        if prior != (case, model, curvature_211):
            raise ValueError(f"{dest} contains a different comparison. Choose another --output-dir.")
    elif any((dest / (STEMS[case] + ext)).is_file() for ext in (".pdf", ".png")):
        raise ValueError(f"{dest} already has a standalone reach figure. Choose another --output-dir.")


def render(case, model, source, dest, *, allow_missing=False, use_tex=True, curvature_211=False):
    check_destination(dest, case, model, curvature_211)
    reference = baseline(case, model, curvature_211=curvature_211)
    old = load_grid(reference, case)
    new = load_grid(source, case)
    radii = previous.REFERENCE / "pbhbounds_remnant_event_radius.csv"
    curves = _event_curves(radii)
    aligned, detectors, envelope = pair_grids(old, new, curves[0], allow_missing=allow_missing)
    keys = sorted({r["detector"] for r in detectors})
    report = dict(case=case, model=model, transition_lines=NETWORKS[model],
                  reference=reference.relative_to(previous.REFERENCE).as_posix(), envelope=summary(envelope),
                  detector_mass_pairs=len(detectors),
                  missing_cells=sum(r["status"] == "missing" for r in detectors),
                  detectors={k: summary([r for r in detectors if r["detector"] == k]) for k in keys})
    if curvature_211:
        report.update(curvature_211=True, reference_curvature_211=False, spectrum_order=4)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("by_mass", envelope), ("by_detector", detectors)):
        with (dest / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    label = r"f_a=\infty" if case == "free" else r"10^{13}\leq f_a/\mathrm{GeV}\leq10^{16}"
    label = "$" + label + rf"\quad ({NETWORKS[model]}\ \mathrm{{transition\ lines}})$"
    suffix = r" $\cdot$ 211 curvature correction" if curvature_211 else ""
    plot_bands(*band_arrays(aligned), radii, dest / STEMS[case], use_tex=use_tex, coupling_label=label + suffix)
    previous.draw(envelope, curves, dest, use_tex, case=case, lines=NETWORKS[model],
                  stem="comparison", mark_previous=True, title_suffix=suffix)
    print(f"{case} / {model}: {report['envelope']['paired']} paired masses, "
          f"{report['missing_cells']} missing detector cells. Saved to {dest}")
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=STEMS)
    parser.add_argument("--model", required=True, choices=NETWORKS)
    parser.add_argument("--curvature-211", action="store_true",
                        help="Compare curvature211 with the matching energy4 grid")
    parser.add_argument("--input", type=Path,
                        help="Revised scan directory containing band_edges.csv and edge_sources.csv")
    parser.add_argument("--output-dir", type=Path,
                        help="Default is runs/physics_update/<case>/<model> or runs/curvature211/<case>-<model>")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Leave blank rows and gaps at unsampled detector cells and affected masses")
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()
    tag = f"{args.case}-{args.model}"
    if args.curvature_211:
        source = args.input or previous.REFERENCE / "curvature211" / tag
        dest = args.output_dir or RUNS_DIR / "curvature211" / tag
    else:
        source = args.input or previous.REFERENCE / "energy4" / tag
        dest = args.output_dir or RUNS_DIR / "physics_update" / args.case / args.model
    render(args.case, args.model, source, dest,
           allow_missing=args.allow_missing, use_tex=not args.no_tex, curvature_211=args.curvature_211)


if __name__ == "__main__":
    main()
