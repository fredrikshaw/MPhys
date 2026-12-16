"""Recompute the remnant and inspiral event radii with the local Galactic boost."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from pbh_sr.paths import RUNS_DIR
from pbh_sr.pbh.AbundanceLimitedRemnants import remnant_bound_rows, save_remnant_bound_rows
from pbh_sr.pbh.InspiralRateRadius import write_reference_csv


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "reach")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = remnant_bound_rows(np.geomspace(1e-14, 1., 561))
    save_remnant_bound_rows(args.output_dir / "pbhbounds_remnant_event_radius.csv", rows)
    write_reference_csv(args.output_dir / "inspiral_max_fraction_reference.csv")


if __name__ == "__main__":
    main()
