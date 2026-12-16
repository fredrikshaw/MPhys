"""Compare tabulated binary-inspiral horizons and the dense axion-transition reach."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from plot_dense_reach import draw_transition_panel, read_csv

HERE = Path(__file__).resolve().parent
MERGER_MASS_RANGE = (1e-14, 1.)


def draw_merger_panel(ax, gw, styles, detector_dir, *, limits=(1e-18, 10.**4.5), bounded_curve=None, event_curves=None):
    # GWDetectors.plot_shark_fin_horizons uses pc for the detector horizons.
    # The published yearly-merger tables are already in kpc and include the
    # Milky Way overdensity. Plot these supplied chirp-mass curves directly.
    ax.set(xscale='log', yscale='log', xlim=MERGER_MASS_RANGE, ylim=limits,
           xlabel=r'Binary chirp mass $M_c\ [M_\odot]$', ylabel=r'$d_{\rm max}\ [\mathrm{kpc}]$')
    for key, det in gw.SHARK_FIN_DETECTORS.items():
        mass, distance_pc = det.horizon_samples
        _, colour, _, style = styles[key]
        ax.plot(mass, distance_pc / 1000., color=colour, ls=style, lw=1.5)
    from plot_detector_reaches import draw_event_radii
    if event_curves is None:
        event_curves = []
        for code, label in [('1', '1'), ('1em3', '0.001')]:
            if code == '1' and bounded_curve is not None:
                mass, radius_kpc = bounded_curve
                label = r'f_{\max}(m)'
            else:
                path = detector_dir/'data'/'shark_fin'/f'dyr_fPBH={code}_STDRate.txt'
                mass, radius_kpc = np.loadtxt(path, unpack=True)
            event_curves.append((mass, radius_kpc, label))
    draw_event_radii(ax, event_curves, limits[1])
    ax.set_title('Binary inspiral', loc='left', fontsize=13, pad=7)
    ax.set_xticks(10.**np.arange(-14,1,2))
    ax.set_yticks([t for t in 10.**np.array([-18,-15,-12,-9,-6,-3,0,4]) if limits[0] <= t <= limits[1]])
    ax.grid(True, which='major', color='.86', lw=.6, ls='--')
    ax.set_axisbelow(True)
    ax.text(.045,.905,'> 1 event per year', transform=ax.transAxes, fontsize=11,
            ha='left', va='center', color='#272727')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--comparison-dir',type=Path,default=HERE.parent)
    p.add_argument('--data-dir',type=Path,default=HERE)
    p.add_argument('--output-dir',type=Path,default=HERE)
    args=p.parse_args()
    data=args.data_dir.resolve()
    comparison=args.comparison_dir.resolve()
    detectors=comparison.parents[1]
    sys.path[:0]=[str(comparison),str(detectors)]
    import GWDetectors as gw
    from plot_detector_reaches import abundance_radius_curves, styles

    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','text.usetex':False,
                         'axes.labelsize':12,'xtick.labelsize':9,'ytick.labelsize':9,'savefig.dpi':210})
    from AbundanceLimitedRemnants import remnant_bound_rows, save_remnant_bound_rows
    from InspiralRateRadius import inspiral_bound_curve, inspiral_event_radius_kpc
    bound_masses = np.geomspace(*MERGER_MASS_RANGE, 561)
    bound_rows = remnant_bound_rows(bound_masses, paper_normalized=True)
    remnant_curves = abundance_radius_curves(
        bound_masses, *(np.array([row[key] for row in bound_rows])
                        for key in ('galactic_radius_kpc', 'radius_f1_kpc', 'radius_f1em4_kpc')))
    args.output_dir.mkdir(exist_ok=True, parents=True)
    save_remnant_bound_rows(args.output_dir/'pbhbounds_remnant_event_radius.csv', bound_rows)
    chirp, inspiral_radius, _ = inspiral_bound_curve(detectors)
    inspiral_curves = abundance_radius_curves(
        chirp, inspiral_radius, inspiral_event_radius_kpc(chirp, 1., detectors),
        inspiral_event_radius_kpc(chirp, 1e-4, detectors))
    fig, (left,right)=plt.subplots(1,2,figsize=(13,5.95),sharex=True,sharey=True)
    fig.subplots_adjust(left=.066,right=.982,top=.932,bottom=.272,wspace=.12)
    omitted = {'ligo_data', 'mwb_efr', 'mwb_dmr', 'adv_ligo'}
    transition_styles = {key: value for key, value in styles.items() if key not in omitted}
    draw_transition_panel(left,read_csv(data/'reach.csv'),None,transition_styles,mass_limits=MERGER_MASS_RANGE,radius_column='paper_normalized_radius_kpc',event_curves=remnant_curves)
    left.set_xlabel(r'Remnant PBH mass $M_{\rm PBH}\ [M_\odot]$')
    limits = (1e-14, 1e6)  # kpc, shared by both panels
    draw_merger_panel(right,gw,styles,detectors,limits=limits,event_curves=inspiral_curves)
    right.set_xticks(10.**np.arange(-14, 1, 2))
    right.set_yticks(10.**np.arange(-14, 7, 2))
    right.set_ylim(*limits)
    right.set_ylabel('')
    handles,labels=left.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.009),ncol=4,frameon=False,
               fontsize=9,handlelength=2.45,columnspacing=2.)
    for ext in ('png','pdf'):
        fig.savefig(args.output_dir/f'reach_binary_mergers_and_transition_fa_1e18.{ext}')
    plt.close(fig)


if __name__=='__main__':
    main()
