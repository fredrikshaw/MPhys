"""Plot the per-detector reach bands using the same style as the joint comparison.

Each row of band_edges.csv gives one detector and mass. Its channel maximises
the eligible SNR-8 reach over all sampled processes and initial alphas.
The lower edge uses that same channel and minimises reach over its eligible alphas.
"""
import csv
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMPARISON = HERE.parent
sys.path.insert(0, str(COMPARISON / "joint_reach_bands_fa1e13_to_1e16"))
from plot_detector_bands import plot_bands
from plot_detector_reaches import styles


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
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    masses, bands = load_bands(HERE / "band_edges.csv")
    radii = COMPARISON / "transition_fa1e18_eighth_decade" / "pbhbounds_remnant_event_radius.csv"
    plot_bands(masses, bands, radii, args.output_dir / "free_field_channel_reach",
               coupling_label=r"$f_a=\infty$")


if __name__ == "__main__":
    main()

