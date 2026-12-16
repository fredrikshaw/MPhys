"""Plot the per-detector reach bands using the same style as the joint comparison.

Each row of band_edges.csv gives one detector and mass. Its channel maximises
the eligible SNR-8 reach over the sampled processes, alphas and decay constants.
The lower edge uses that same channel and minimises reach over eligible pairs.
"""
import csv
from argparse import ArgumentParser
from pathlib import Path
from pbh_sr.paths import DATA_DIR, PROJECT_ROOT

import numpy as np

from pbh_sr.plotting.plot_detector_bands import plot_bands
from pbh_sr.plotting.plot_detector_reaches import styles


def load_bands(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    masses = np.array(sorted({float(row["mass_solar"]) for row in rows}))
    bands = {}
    for detector in styles:
        samples = sorted((row for row in rows if row["detector"] == detector),
                         key=lambda row: float(row["mass_solar"]))
        if not samples:
            continue
        if not np.array_equal(masses, [float(row["mass_solar"]) for row in samples]):
            raise ValueError(f"Inconsistent mass grid for {detector}")
        lower = np.array([float(row["min_kpc"] or "nan") for row in samples])
        upper = np.array([float(row["max_kpc"] or "nan") for row in samples])
        if np.any(np.isfinite(lower) != np.isfinite(upper)) or np.any(lower > upper):
            raise ValueError(f"Inconsistent reach limits for {detector}")
        bands[detector] = (lower, upper)
    return masses, bands


def main():
    stems = {"free": "free_field_channel_reach", "interacting": "channel_optimised_reach",
             "fixed_channel": "joint_detector_reach",
             "multipole": "multipoles/free_field_channel_reach",
             "all-leading": "multipoles/all_leading/free_field_channel_reach",
             "interacting-multipole": "interacting_multipoles/channel_optimised_reach",
             "interacting-all-leading": "interacting_multipoles/all_leading/channel_optimised_reach"}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("both", *stems),
                        default="both", help="Both channel-optimised plots, one of them, or the fixed-channel comparison.")
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / "reference" / "reach",
                        help="Directory of saved band tables.")
    parser.add_argument("--radii", type=Path,
                        default=DATA_DIR / "reference" / "reach" / "pbhbounds_remnant_event_radius.csv",
                        help="Remnant event radius table.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "figures" / "reach")
    parser.add_argument("--no-tex", action="store_true", help="Use built-in Matplotlib fonts without LaTeX.")
    args = parser.parse_args()
    radii = args.radii
    cases = ("free", "interacting") if args.case == "both" else (args.case,)
    for case in cases:
        masses, bands = load_bands(args.input_dir / case / "band_edges.csv")
        options = {"coupling_label": r"$f_a=\infty$"} if case == "free" else {}
        model = case.removeprefix("interacting-")
        if model in ("multipole", "all-leading"):
            count = 127 if model == "multipole" else 267
            label = r"10^{13}\leq f_a/\mathrm{GeV}\leq10^{16}" if model != case else r"f_a=\infty"
            options["coupling_label"] = "$" + label + rf"\quad ({count}\ \mathrm{{transition\ lines}})$"
        dest = args.output_dir / stems[case]
        dest.parent.mkdir(parents=True, exist_ok=True)
        plot_bands(masses, bands, radii, dest, use_tex=not args.no_tex, **options)


if __name__ == "__main__":
    main()
