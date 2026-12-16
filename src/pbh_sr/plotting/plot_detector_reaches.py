"""Plot four reach comparisons using a common channel for every detector in a panel."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator, NullFormatter

# Colour and marker together distinguish the analytic and tabulated models.
styles = {
    'ligo_o4a': ('LIGO O4a (simplified)', '#c86600', 'o', '-'),
    'ligo_data': ('LIGO (file PSD)', '#252525', 's', '-'),
    'adv_ligo': ('LIGO HF (analytic)', '#555555', 'x', '--'),
    'mwb_efr': ('MWB-EFR', '#105ba3', '^', '-'),
    'mwb_dmr': ('MWB-DMR', '#005d60', 'o', '--'),
    'mwb_dmr_broad': ('MWB (broadband)', '#16938b', 's', ':'),
    'mago_broad': ('MAGO (broadband)', '#6843a3', 'D', '-'),
    'lev_sc_1g': ('Lev. SC 1 g', '#327a3e', 'v', ':'),
    'lev_sc_30kg': ('Lev. SC 30 kg', '#68a13e', '^', '-'),
    'dmradio_m3_broad': ('DMRadio-m³ (broadband)', '#b64082', 'v', '--'),
    'dmradio_gut_broad': ('DMRadio-GUT (broadband)', '#80426a', 'P', '-'),
    'madmax_broad': ('MADMAX (broadband)', '#a32731', 'd', '-.'),
    'dali_ii': ('DALI II', '#dd7249', '>', '-'),
    'holometer': ('Holometer', '#83602e', '<', '-'),
}
order=[('1e18','annihilation'),('inf','annihilation'),('1e18','transition'),('inf','transition')]
radius_styles = [(1.0, "#992821", "-"), (0.1, "#bb611c", "--"), (0.001, "#987900", "-.")]


def abundance_radius_curves(mass, radius_fmax, radius_f1, radius_f1em4):
    """Mass, radius and legend text for the three one-year event references."""
    return [(mass, radius_fmax, r'f_{\max}(m)'),
            (mass, radius_f1, '1'),
            (mass, radius_f1em4, r'10^{-4}')]


def draw_event_radii(ax, curves, upper_limit):
    """Shade only the first reference. The others are fixed-abundance benchmarks."""
    mass, radius, _ = curves[0]
    ax.fill_between(mass, radius, upper_limit, facecolor='#dedede', edgecolor='none', zorder=0)
    for (mass, radius, fraction), style in zip(curves, ('-', '--', ':')):
        ax.plot(mass, radius, color='black', ls=style, lw=1.7, zorder=2.5,
                label=rf'$R_{{1\,\mathrm{{yr}}}},\ f_{{\rm PBH}}={fraction}$')


def panel(ax, rows, family, coupling, radii):
    for fraction, colour, line in radius_styles:
        ref = sorted((r for r in radii if float(r["f_pbh"]) == fraction),
                     key=lambda r: float(r["post_merger_mass_solar"]))
        ax.loglog([float(r["post_merger_mass_solar"]) for r in ref],
                  [float(r["legacy_radius_kpc"]) for r in ref],
                  color=colour, ls=line, lw=2, zorder=1.8)

    subset=[r for r in rows if r['family']==family and r['coupling']==coupling]
    channels={r['channel'] for r in subset}
    if len(channels)!=1:raise ValueError(f'Expected a single channel in {coupling} {family}')
    ch=channels.pop()
    signal=ch.replace('->',r'\to ') if family=='transition' else ch+'+'+ch
    fa='10^{18}\\,\\mathrm{GeV}' if coupling=='1e18' else r'\infty'
    ax.set_title(rf'${signal}$ {family}    ·    $f_a={fa}$',loc='left',fontsize=13,pad=7)
    ymin,ymax=1e-26,1e8
    for key,(label,color,marker,ls) in styles.items():
        samples=sorted((r for r in subset if r['detector']==key),key=lambda r:float(r['mass_solar']))
        mass=np.array([float(r['mass_solar']) for r in samples])
        reach=np.array([float(r['distance_kpc']) if r['status']=='eligible' else np.nan for r in samples])
        visible=reach>=ymin
        ax.loglog(mass,np.where(visible,reach,np.nan),ls=ls,color=color,marker=marker,ms=4.8,lw=1.25)
        for m,y in zip(mass[np.isfinite(reach)&~visible],reach[np.isfinite(reach)&~visible]):
            ax.annotate(f'{label}: {y:.1e} kpc',xy=(m,ymin), xytext=(-4,15),textcoords='offset points',
                        ha='right',color=color,fontsize=8,
                        arrowprops={'arrowstyle':'-|>','color':color,'lw':.9})
    ax.set(xlim=(5e-12,2e2),ylim=(ymin,ymax),xlabel=r'$M_{\rm PBH}\ [M_\odot]$',ylabel=r'$d_{\rm max}\ [\mathrm{kpc}]$')
    ax.xaxis.set_major_locator(FixedLocator(10.**np.arange(-11,2,2)))
    ax.xaxis.set_minor_locator(FixedLocator(10.**np.arange(-10,3,2)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-25,6,5)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(LogFormatterMathtext());ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.grid(True,which='major',color='.86',lw=.6,ls='--');ax.set_axisbelow(True)
def legend(fig,ncol,y):
    handles=[Line2D([],[],label=label,color=c,marker=m,ls=ls,lw=1.3,ms=5) for label,c,m,ls in styles.values()]
    handles.extend(Line2D([],[],color=c,ls=ls,lw=2,
                         label=rf"$R_{{1\,\mathrm{{yr}}}},\ f_{{\rm PBH}}={f:g}$")
                   for f,c,ls in radius_styles)
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,y),ncol=ncol,frameon=False,
               fontsize=8.5,handlelength=2.3,columnspacing=1.25)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path);parser.add_argument('output',type=Path);a=parser.parse_args()
    with a.data.open() as f:rows=list(csv.DictReader(f))
    from pbh_sr.pbh.merger_reference import read_merger_reference
    radii = read_merger_reference(a.data.parent/'merger_reference.csv')
    a.output.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','text.usetex':False,'axes.labelsize':12,'xtick.labelsize':9,'ytick.labelsize':9,'savefig.dpi':200})
    for c,k in order:
        fig,ax=plt.subplots(figsize=(8.3,6.55));fig.subplots_adjust(left=.125,right=.975,top=.935,bottom=.31)
        panel(ax,rows,k,c,radii);legend(fig,4,.015)
        for ext in ('pdf','png'):fig.savefig(a.output/f'reach_{k}_fa_{c}.{ext}')
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,9.9));fig.subplots_adjust(left=.087,right=.985,top=.955,bottom=.155,hspace=.37,wspace=.21)
    for ax,(c,k) in zip(axes.flat,order):panel(ax,rows,k,c,radii)
    legend(fig,5,.008)
    for ext in ('pdf','png'):fig.savefig(a.output/f'reach_all_four.{ext}')
    plt.close(fig)
if __name__=='__main__':main()
