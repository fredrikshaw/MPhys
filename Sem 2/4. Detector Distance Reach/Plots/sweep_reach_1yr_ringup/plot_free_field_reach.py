"""Reproduce the free-field panels of the fixed-channel, one-year reach comparison."""
import argparse
import csv
from pathlib import Path

from plot_detector_reaches import panel, legend, plt


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=here)
    parser.add_argument('--output-dir', type=Path, default=here)
    args = parser.parse_args()
    with (args.data_dir / 'reach.csv').open() as file:
        rows = [row for row in csv.DictReader(file) if row['coupling'] == 'inf']
    from merger_reference import read_merger_reference
    radii = read_merger_reference(args.data_dir / 'merger_reference.csv')
    plt.rcParams.update({'font.family':'serif', 'mathtext.fontset':'stix',
                         'text.usetex':False, 'axes.labelsize':12, 'xtick.labelsize':9,
                         'ytick.labelsize':9, 'savefig.dpi':200})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.078, right=.985, top=.927, bottom=.285, wspace=.09)
    for ax, family in zip(axes, ('annihilation', 'transition')):
        panel(ax, rows, family, 'inf', radii)
    axes[1].set_ylabel('')
    legend(fig, 5, .011)
    for extension in ('pdf', 'png'):
        fig.savefig(args.output_dir / f'reach_free_field_1yr.{extension}')
    plt.close(fig)


if __name__ == '__main__':
    main()
