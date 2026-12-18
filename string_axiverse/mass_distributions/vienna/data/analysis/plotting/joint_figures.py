"""Combine saved pairs, preserving the original logarithmic bins and cutoffs."""
import json
from pathlib import Path
import argparse
from zipfile import ZipFile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator, MultipleLocator
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', required=True, type=Path,
                    help='Directory for regenerated files, separate from the archived results.')
args = parser.parse_args()
stage = args.output_dir.resolve()
stage.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parent.parent
joint = root / 'decay_constants' / 'joint_distributions'
if stage == joint:
    parser.error('Choose a separate output directory to preserve the archive.')
with np.load(joint / 'mass_decay_joint_distributions.npz', allow_pickle=False) as d:
    h0 = d['h11'].astype(int)
    original_counts = d['counts']
    m_edges = d['mass_log10_edges']
    f_edges = d['fpert_log10_edges']
    groups = json.loads(d['metadata_json'].item())['groups']
    np.testing.assert_array_equal(original_counts.sum(axis=(1, 2)), d['axions_per_hodge'])
    np.testing.assert_allclose(original_counts / d['axions_per_hodge'][:, None, None],
                               d['joint_probability'])
assert 30 not in h0
with ZipFile(root.parent / 'previous_samples' / 'cornell' / 'h30_prepared_normalized.zip') as z:
    normalisation = json.loads(z.read('h30_prepared_normalized/manifest.json'))
with np.load(root / 'massdist_paired_decay_h30_local_archive.npz',allow_pickle=False) as d:
    info = json.loads(d['metadata_json'].item())['groups'][0]
    assert info['sample_sha256'] == normalisation['sample_sha256']
    assert info['h11'] == 30 and info['geometries'] == 1000

def load_pairs(path):
    with np.load(path,allow_pickle=False) as d:
        mask = d['within_mass_plot_cutoffs']
        m, f, h = (d[key][mask] for key in ('mass_ev','f_pert_gev','h11'))
        assert np.all(np.isfinite(m) & (m > 0) & np.isfinite(f) & (f > 0))
        np.testing.assert_allclose(2*(np.log10(m) - 9 - np.log10(f)),
                                   d['log10_abs_lambda_pbh'][mask], rtol=0, atol=5e-11)
        return np.log10(m), np.log10(f), h

standard = load_pairs(joint / 'paired_mass_decay_constants.npz')
local30 = load_pairs(root / 'massdist_paired_decay_h30_local_archive.npz')
assert set(local30[-1]) == {30}
m, f, h = (np.concatenate(v) for v in zip(standard, local30, strict=True))
hodges = np.unique(h)
np.testing.assert_array_equal(hodges, np.sort(np.r_[h0, 30]))
geometries = {g['h11']: g['geometries'] for g in groups}
geometries[30] = info['geometries']
counts = np.stack([np.histogram2d(m[h == a], f[h == a], bins=(m_edges, f_edges))[0]
                   for a in hodges]).astype(np.int64)
np.testing.assert_array_equal(counts[hodges != 30], original_counts)
assert counts.sum() == len(m)
np.testing.assert_array_equal(counts.sum(axis=0), np.histogram2d(m, f, bins=(m_edges, f_edges))[0])
assert not np.any(np.all(counts > 0, axis=0))

# Inverting a positive scale reverses the log-bin order, preserving per-dex density.
y_edges = -f_edges[::-1]
counts = counts[:, :, ::-1]
total = counts.sum(axis=0)
n_h = counts.sum(axis=(1, 2))
area = np.diff(m_edges)[:,None] * np.diff(y_edges)[None,:]
weights = n_h / n_h.sum()
probability = total / total.sum()
density = probability / area
probability_by_hodge = counts / n_h[:,None,None]
np.testing.assert_allclose(probability, np.einsum('h,hij->ij',weights,probability_by_hodge))
np.testing.assert_allclose((density * area).sum(), 1)
np.testing.assert_array_equal(total.sum(axis=1), np.histogram(m, bins=m_edges)[0])
np.testing.assert_array_equal(total.sum(axis=0), np.histogram(f, bins=f_edges)[0][::-1])
# The median Hodge number is conditional on both coordinates in each cell.
cumulative = np.cumsum(counts,axis=0)
median = 0.5*(hodges[np.argmax(cumulative > (total-1)//2,axis=0)].astype(float)
              + hodges[np.argmax(cumulative > total//2,axis=0)].astype(float))
median[total==0] = np.nan
print('Hodge numbers:', hodges, 'Geometries:', sum(geometries.values()), 'Paired axions:',len(m))
print('Positive bins:', (total>0).sum(), 'positive density range:', density[total>0].min(),density.max())
print('Hodge bin median extrema:',np.nanmin(median),np.nanmax(median))
print('Max bin:',np.unravel_index(density.argmax(),density.shape),int(total.max()))
print('Single-occupancy cells:', (total==1).sum(), 'n<5',(total[total>0]<5).sum())
trend_edges=np.r_[np.arange(-33.0,28.0,2),m_edges[-1]]
trend_mass=np.full((len(hodges),len(trend_edges)-1),np.nan)
trend_inverse=np.full_like(trend_mass,np.nan)
trend_counts=np.zeros_like(trend_mass,dtype=np.int64)
for row,a in enumerate(hodges):
    sel=h==a
    mx, gy = m[sel], 10.0**(-f[sel])
    which=np.searchsorted(trend_edges,mx,side='right')-1
    which[mx == trend_edges[-1]]=len(trend_edges)-2
    for col in np.unique(which):
        in_bin=which==col
        trend_mass[row,col]=np.median(mx[in_bin])
        trend_inverse[row,col]=np.median(gy[in_bin])
        trend_counts[row,col]=in_bin.sum()
np.testing.assert_array_equal(trend_counts.sum(axis=1),n_h)
assert np.all(np.sum(np.isfinite(trend_inverse),axis=1)>0)
assert np.sum(np.isfinite(trend_inverse[0]))==1
np.savez_compressed(stage / 'combined_mass_inverse_fpert.npz',
    h11=hodges, geometries=np.array([geometries[int(a)] for a in hodges]),
    axions_per_hodge=n_h, hodge_weights=weights,
    mass_log10_ev_edges=m_edges, inverse_fpert_log10_gev_inv_edges=y_edges,
    trend_mass_log10_ev_edges=trend_edges, trend_median_log10_mass_ev=trend_mass,
    trend_median_inverse_fpert_gev_inv=trend_inverse, trend_counts=trend_counts,
    counts_by_hodge=counts, counts=total, joint_probability=probability,
    joint_density_per_dex2=density, median_h11=median,
    metadata_json=json.dumps({
        'axes': ['log10(mass/eV)', 'log10((1/f_pert)/GeV^-1)'],
        'counts_by_hodge_dimensions': ['h11','mass_bin','inverse_fpert_bin'],
        'selection': 'Paired axion modes in the archived mass plot window. Both quartic signs included.',
        'weight': 'Each selected mode has weight 1/N. The per-Hodge mixture weights are N_h/N.',
        'median_h11': 'Median of the Hodge numbers for the paired modes in each bin. Empty bins have NaN.',
        'trends': 'Rows in h11 order and columns in trend_mass_log10_ev_edges bins. Missing bins have NaN medians.',
        'primary_source': str((joint / 'paired_mass_decay_constants.npz').relative_to(root)),
        'h30_source': 'massdist_paired_decay_h30_local_archive.npz',
        'h30_sample_sha256': info['sample_sha256'],
    },indent=2))

font_manager.findfont('cmr10',fallback_to_default=False)
plt.rcParams.update({
    'font.family':'cmr10','mathtext.fontset':'cm','font.size':14,
    'axes.formatter.use_mathtext':True,'axes.labelsize':17,'legend.fontsize':13,
    'axes.linewidth':1.0,'pdf.fonttype':42,'savefig.facecolor':'white',
    'xtick.major.size':4.0,'ytick.major.size':4.0,
})
mass_product = 5.70e-6*1e12/np.sqrt(.346)
qcd_y = np.array([1e-18,1e-11])
qcd_x = np.log10(qcd_y*mass_product)
np.testing.assert_allclose(10**qcd_x/qcd_y,mass_product)
hodge_cmap = LinearSegmentedColormap.from_list('hodge', plt.get_cmap('inferno')(np.linspace(0.14,0.92,256)))
density_cmap = LinearSegmentedColormap.from_list('density', plt.get_cmap('magma_r')(np.linspace(0.09,0.93,256)))
for cmap in [hodge_cmap,density_cmap]:
    cmap.set_bad('white')
hodge_norm = Normalize(1,100)
density_norm = LogNorm(vmin=1e-5,vmax=density.max())
xc = (m_edges[1:]+m_edges[:-1])/2
yc = (y_edges[1:]+y_edges[:-1])/2
smooth = gaussian_filter(probability, (1.0,0.8), mode='constant')
smooth /= smooth.sum()
ordered = np.sort(smooth.ravel())[::-1]
levels = ordered[np.searchsorted(np.cumsum(ordered),[.9,.5])]

def draw(kind):
    fig, ax = plt.subplots(figsize=(8.36,6.95))
    # Explicit margins give identical plot rectangles in the two files.
    left, bottom, side = 1.055, 0.79, 5.88
    ax.set_position([left/8.36,bottom/6.95,side/8.36,side/6.95])
    cax=fig.add_axes([(left+side+0.20)/8.36,bottom/6.95,0.23/8.36,side/6.95])
    if kind == 'hodge':
        mesh=ax.pcolormesh(m_edges,10.0**y_edges,np.ma.masked_invalid(median.T),
                           shading='flat',cmap=hodge_cmap,norm=hodge_norm,rasterized=True)
        cb = fig.colorbar(mesh,cax=cax,ticks=[1,10,20,30,40,50,60,70,80,90,100])
        cb.set_label(r'Median $h^{1,1}$ in each bin',fontsize=16,labelpad=8)
    elif kind == 'pooled':
        mesh=ax.pcolormesh(m_edges,10.0**y_edges,np.ma.masked_less_equal(density.T,0),
                           shading='flat',cmap=density_cmap,norm=density_norm,rasterized=True)
        cb=fig.colorbar(mesh,cax=cax,format=LogFormatterMathtext())
        cb.set_label(r'Joint probability density ($\mathrm{dex}^{-2}$)',fontsize=16,labelpad=6)
    else:
        for row, a in enumerate(hodges):
            ax.plot(trend_mass[row], trend_inverse[row], lw=0.94, marker='.',
                    ms=7 if a==1 else 4.5 if a==2 else 2.5, alpha=.95,
                    color=hodge_cmap(hodge_norm(a)))
        assert len(ax.lines) == len(hodges)
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=hodge_norm,cmap=hodge_cmap),cax=cax,
                        ticks=[1,10,20,30,40,50,60,70,80,90,100])
        cb.set_label(r'Hodge number $h^{1,1}$',fontsize=16,labelpad=8)
    cb.outline.set_linewidth(.8)
    ax.plot(qcd_x,qcd_y,color='#006a8f',lw=2.05,linestyle=(0,(5,2.7)),zorder=6,
            path_effects=[patheffects.withStroke(linewidth=3.8,foreground='white')],label='QCD axion')
    ax.set_yscale('log')
    ax.set_xlim(m_edges[0],m_edges[-1])
    ax.set_ylim(1e-18,1e-11)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(FixedLocator(10.0**np.arange(-18,-10)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'$\log_{10}(m_a/\mathrm{eV})$')
    ax.set_ylabel(r'$1/f_{\mathrm{pert}}\; (\mathrm{GeV}^{-1})$')
    if kind=='hodge':
        # A single contour locates the main probability mass on the composition map.
        ax.contour(xc, 10.0**yc, smooth.T, levels=[levels[0]], linewidths=1.2,
                   colors=['white'], zorder=4)
        outline=ax.contour(xc, 10.0**yc, smooth.T, levels=[levels[0]], linewidths=0.7,
                           colors=['#313139'], zorder=4)
        for item in (outline,):
            item.set_path_effects([patheffects.withStroke(linewidth=2.4,foreground='white')])
        ax.legend(handles=[ax.lines[-1],Line2D([],[],color='#313139',lw=1.15,
                    label='90% region')],loc='upper right',frameon=False,handlelength=2.5)
    elif kind=='curves':
        ax.legend(handles=[ax.lines[-1],Line2D([],[],color='#4e4650',lw=1.1,marker='.',
            label='Median per mass bin')],loc='upper right',frameon=False,handlelength=2.5)
    else:
        ax.legend(loc='upper right',frameon=False,handlelength=2.65)
    ax.grid(False)
    fig.canvas.draw()
    print(kind,'content bounds',fig.get_tightbbox(fig.canvas.get_renderer()).bounds)
    stem={'hodge':'mass_inverse_fpert_by_hodge','pooled':'mass_inverse_fpert_pooled',
          'curves':'mass_inverse_fpert_hodge_overlay'}[kind]
    for ext in ('png','pdf'):
        fig.savefig(stage/f'{stem}.{ext}',dpi=215)
    plt.close(fig)

for method in ['pooled','curves']:
    draw(method)
