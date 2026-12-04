"""Render the two-panel transition figure with labels inside the axes."""
from argparse import ArgumentParser
from pathlib import Path

from plot_644_to_544 import DATA, SERIES, load_curve
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter
import numpy as np


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    # Match the four-panel occupation figure, including the text and tick sizes.
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'mathtext.fontset': 'stix',
                         'text.usetex': False, 'axes.linewidth': .9, 'savefig.dpi': 220,
                         'lines.solid_capstyle': 'round', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.086, right=.973, bottom=.153, top=.963, wspace=.13)
    x_major = [-7, -4, -1, 2, 5, 9]
    y_major = list(range(-50, -24, 5))
    for ax, alpha in zip(axes, (.3, .75)):
        ax.set(xscale='log', yscale='log', xlim=(1e-7,1e9), ylim=(1e-50,1e-25))
        ax.set_xlabel('time post merger [yr]', fontsize=12)
        for case, (_, color) in SERIES.items():
            t, h = load_curve(args.data_dir, alpha, case)
            ax.plot(t[1:], h[1:], color=color, ls='-', lw=3.0 if case=='inf' else 1.8)
        ax.text(.95, .92, rf'$\alpha_0={alpha}$', transform=ax.transAxes,
                ha='right', va='center', fontsize=14)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(False, which='both')
        for axis, labeled, low, high in [(ax.xaxis, x_major, -7, 9), (ax.yaxis, y_major, -50, -25)]:
            axis.set_major_locator(FixedLocator(10.**np.array(labeled)))
            axis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=False))
            minor = [exponent for exponent in range(low, high + 1) if exponent not in labeled]
            axis.set_minor_locator(FixedLocator(10.**np.array(minor)))
            axis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis='both', which='major', direction='in', length=5, width=.85, labelsize=10, pad=4)
        ax.tick_params(axis='both', which='minor', direction='in', length=2.6, width=.65)
    axes[0].set_ylabel(r'$h_{644\to544}$ at 1 kpc', fontsize=13)
    # A single colour key applies to both panels, as in the occupation comparison.
    for row,(case,(_,color)) in enumerate(SERIES.items()):
        scale = r'\infty' if case=='inf' else r'10^{' + case.split('e')[1] + r'}\,\mathrm{GeV}'
        axes[0].text(.52,.72-.09*row,rf'$f_a={scale}$',transform=axes[0].transAxes,
                     color=color, fontsize=13, ha='left', va='center')
    out = Path(__file__).resolve().parent
    for ext in ['png','pdf']:
        fig.savefig(out / f'strain_644_to_544_alpha0.3_and_0.75_1kpc_paper.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    main()
