"""Rank native peak CSVs and save per-detector mass bands for plot_channel_reach.py."""
from argparse import ArgumentParser
from pathlib import Path

from pbh_sr.detectors.channel_reach import rank, read_signals
from pbh_sr.detectors.detector_filter import save_csv
from pbh_sr.paths import DATA_DIR, RUNS_DIR


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("interacting", "free"), required=True)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "reach")
    parser.add_argument("--reference", type=Path, help="Earlier fixed-channel reach table",
                        default=DATA_DIR / "reference" / "reach" / "fixed_channel" / "band_edges.csv")
    parser.add_argument("peaks", nargs="+", type=Path, help="Native peak CSVs in increasing order of priority")
    parser.add_argument("--include-burst-peaks", action="store_true",
                        help="Also use resolved peaks before deliberate free-field burst stops")
    args = parser.parse_args()
    free = args.case == "free"
    peaks = read_signals(args.peaks, free=free, include_burst_peaks=args.include_burst_peaks)
    edges, best, sources = rank(peaks, free=free, reference=args.reference)
    if not sources:
        parser.error("No eligible peaks in the supplied scan")
    dest = args.output_dir / args.case
    dest.mkdir(parents=True, exist_ok=True)
    save_csv(dest / "band_edges.csv", edges)
    save_csv(dest / "best_reach_by_mass.csv", best)
    save_csv(dest / "edge_sources.csv", sources)
    print(f"Ranked {len(peaks)} masses and wrote {len(edges)} detector bands to {dest}")


if __name__ == "__main__":
    main()
