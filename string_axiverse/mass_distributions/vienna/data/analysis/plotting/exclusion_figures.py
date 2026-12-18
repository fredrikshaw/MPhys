"""Overlay the tabulated Mehta, Marsh & Stott black-hole spin limits."""
from pathlib import Path
import argparse
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator, MultipleLocator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', required=True, type=Path,
                    help='Directory for regenerated files, separate from the archived results.')
parser.add_argument('--input', type=Path,
                    help='Optional regenerated combined_mass_inverse_fpert.npz.')
args = parser.parse_args()
stage = args.output_dir.resolve()
stage.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parent.parent
joint = root / 'decay_constants' / 'joint_distributions'
if stage == joint:
    parser.error('Choose a separate output directory to preserve the archive.')
source = args.input or (joint / 'combined_mass_inverse_fpert.npz')
with np.load(source, allow_pickle=False) as data:
    h = data['h11']
    m_edges = data['mass_log10_ev_edges']
    y_edges = data['inverse_fpert_log10_gev_inv_edges']
    density = data['joint_density_per_dex2']
    trend_mass = data['trend_median_log10_mass_ev']
    trend_inverse = data['trend_median_inverse_fpert_gev_inv']
    assert len(h) == 59 and data['counts'].sum() == 948967
    np.testing.assert_allclose((density * np.diff(m_edges)[:, None] * np.diff(y_edges)).sum(), 1)
    np.testing.assert_array_equal(data['trend_counts'].sum(axis=1), data['axions_per_hodge'])

# https://raw.githubusercontent.com/cajohare/AxionLimits/master/limit_data/fa/BlackHoleSpins_Mehta.txt
# The first column is m in eV and the second is 1/f in inverse GeV.
contour = np.loadtxt(Path(__file__).with_name('BlackHoleSpins_Mehta.txt'))
assert contour.shape == (178, 2) and np.all(contour > 0)
bottom = contour[:, 1] < 1e-25
breaks = np.flatnonzero(bottom[:-1] & bottom[1:]) + 1
regions = np.split(contour, breaks)
assert len(regions) == 4
for segment in regions:
    assert segment[0, 1] < 1e-25 and segment[-1, 1] < 1e-25
    print('Spin exclusion m [eV] and peak 1/f [1/GeV]:', segment[:,0].min(), segment[:,0].max(),segment[:,1].max())
assert np.array_equal(np.vstack(regions), contour)
font_manager.findfont('cmr10',fallback_to_default=False)
plt.rcParams.update({
    'font.family':'cmr10', 'mathtext.fontset':'cm', 'font.size':14,
    'axes.formatter.use_mathtext':True, 'axes.labelsize':17, 'legend.fontsize':12.5,
    'axes.linewidth':1.0, 'pdf.fonttype':42, 'savefig.facecolor':'white',
    'xtick.major.size':4, 'ytick.major.size':4, 'hatch.linewidth':0.65,
})
ylim = (1e-18, 2e-11)
qcd_y = np.array(ylim)
qcd_x = np.log10(qcd_y * (5.70e-6 * 1e12 / np.sqrt(.346)))
hodge_cmap = LinearSegmentedColormap.from_list('hodge', plt.get_cmap('inferno')(np.linspace(0.14,0.92,256)))
density_cmap = LinearSegmentedColormap.from_list('density', plt.get_cmap('magma_r')(np.linspace(0.09,0.93,256)))
density_cmap.set_bad('white')
hodge_norm = Normalize(1,100)
density_norm = LogNorm(vmin=1e-5,vmax=density.max())
exclusion_edge = '#075852'
exclusion_tint = (0.69, 0.92, 0.87, 0.63)
exclusion_hatch = '////'
def render(kind):
    fig, ax = plt.subplots(figsize=(8.36,6.95))
    left, bottom_y, side = 1.055, 0.79, 5.88
    ax.set_position([left/8.36,bottom_y/6.95,side/8.36,side/6.95])
    cax=fig.add_axes([(left+side+0.20)/8.36,bottom_y/6.95,0.23/8.36,side/6.95])
    if kind == 'pooled':
        mesh = ax.pcolormesh(m_edges, 10.0**y_edges, np.ma.masked_less_equal(density.T,0),
                            shading='flat',cmap=density_cmap,norm=density_norm,rasterized=True)
        cb = fig.colorbar(mesh,cax=cax,format=LogFormatterMathtext())
        cb.set_label(r'Joint probability density ($\mathrm{dex}^{-2}$)',fontsize=16,labelpad=6)
    else:
        for row, a in enumerate(h):
            ax.plot(trend_mass[row],trend_inverse[row],lw=0.94,marker='.',
                    ms=7 if a==1 else 4.5 if a==2 else 2.5,alpha=.95,
                    color=hodge_cmap(hodge_norm(a)))
        assert len(ax.lines) == len(h)
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=hodge_norm,cmap=hodge_cmap),cax=cax,
                        ticks=[1,10,20,30,40,50,60,70,80,90,100])
        cb.set_label(r'Hodge number $h^{1,1}$',fontsize=16,labelpad=8)
    cb.outline.set_linewidth(.8)
    ax.set_yscale('log')
    ax.set_xlim(m_edges[0],m_edges[-1])
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(FixedLocator(10.0**np.arange(-18,-10)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'$\log_{10}(m_a/\mathrm{eV})$')
    ax.set_ylabel(r'$1/f_{\mathrm{pert}}\; (\mathrm{GeV}^{-1})$')
    # Preserve the original order so that the narrow gaps and folds stay intact.
    for region in regions:
        vertices = np.column_stack((np.log10(region[:,0]),region[:,1]))
        ax.add_patch(Polygon(vertices, closed=True, zorder=4, linewidth=2.2,
                             edgecolor='white', facecolor='none', joinstyle='round'))
        ax.add_patch(Polygon(vertices, closed=True, zorder=5, linewidth=1.05,
                             edgecolor=exclusion_edge, facecolor=exclusion_tint,
                             hatch=exclusion_hatch, joinstyle='round'))
    qcd, = ax.plot(qcd_x,qcd_y,color='#006a8f',lw=2.05,linestyle=(0,(5,2.7)),zorder=6,
            path_effects=[patheffects.withStroke(linewidth=3.8,foreground='white')],label='QCD axion')
    handles = [qcd, Patch(facecolor=exclusion_tint,edgecolor=exclusion_edge,hatch=exclusion_hatch,
                          label='BH spin exclusions')]
    if kind == 'hodge_overlay':
        handles.append(Line2D([],[],color='#4e4650',lw=1.1,marker='.',label='Median per mass bin'))
    ax.legend(handles=handles,loc='upper right',frameon=False,handlelength=2.5)
    for spine in ax.spines.values():
        spine.set_zorder(8)
    ax.grid(False)
    fig.canvas.draw()
    assert len(ax.patches) == 2 * len(regions)
    assert np.isclose(ax.bbox.height,ax.bbox.width)
    assert contour[:,1].max() < ax.get_ylim()[1]
    for patch,region in zip(ax.patches[1::2],regions,strict=True):
        coords = patch.get_xy()[:len(region)]
        np.testing.assert_allclose(10.0**coords[:,0],region[:,0],atol=0,rtol=1e-12)
        np.testing.assert_array_equal(coords[:,1],region[:,1])
    # Keep the QCD and exclusion lines distinct from the density colour scale.
    stem = f'mass_inverse_fpert_{kind}_exclusions'
    for ext in ('png','pdf'):
        fig.savefig(stage/f'{stem}.{ext}',dpi=215,
                    metadata={'Title':'Axion mass and inverse perturbative decay constant',
                              'Subject':'BH spin exclusion contours: Mehta, Marsh and Stott, via AxionLimits (BlackHoleSpins_Mehta.txt).'} if ext=='pdf' else None)
    plt.close(fig)
for kind in ['pooled','hodge_overlay']:
    render(kind)
