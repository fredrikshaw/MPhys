"""Show the directly integrated time window [0,t_end] for every simulated mass and alpha."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LogNorm
from matplotlib.patches import Patch
import numpy as np

def main(folder):
    with (folder/'run_index.csv').open() as f:rows=list(csv.DictReader(f))
    masses=sorted({float(r['mass_solar']) for r in rows})
    alphas=sorted({float(r['alpha']) for r in rows})
    shapes=(len(alphas),len(masses)); ends=np.full(shapes,np.nan); status=np.full(shapes,-1)
    for r in rows:
        ij=alphas.index(float(r['alpha'])),masses.index(float(r['mass_solar']))
        ends[ij]=float(r['end_years'])
        status[ij]={'complete':0,'bosenova_threshold':1}.get(r['status'],2)
    assert len(rows)==ends.size and np.isfinite(ends).all() and np.all(ends>0)
    dm=np.diff(np.log10(masses))[0]; da=np.diff(alphas)[0]
    mass_edges=10.**np.linspace(np.log10(masses[0])-dm/2,np.log10(masses[-1])+dm/2,len(masses)+1)
    alpha_edges=np.linspace(alphas[0]-da/2,alphas[-1]+da/2,len(alphas)+1)
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','text.usetex':False,'pdf.fonttype':42})
    fig,(top,bot)=plt.subplots(2,1,figsize=(10.8,6.4),sharex=True)
    fig.subplots_adjust(top=.89,bottom=.13,left=.08,right=.86,hspace=.20)
    col=['#cedfd8','#d18a46','#846586']
    top.pcolormesh(mass_edges,alpha_edges,status,cmap=ListedColormap(col),norm=BoundaryNorm([-.5,.5,1.5,2.5],3),rasterized=True)
    top.legend(handles=[Patch(color=c,label=label) for c,label in zip(col,['Reached $10^9$ yr','Stopped at bosenova estimate','Numerically incomplete'])],
               frameon=False,ncols=3,loc='lower center',bbox_to_anchor=(.5,1.03))
    h=bot.pcolormesh(mass_edges,alpha_edges,ends,norm=LogNorm(max(1e-300,ends.min()),1e9),cmap='viridis',rasterized=True)
    bounds=bot.get_position();cax=fig.add_axes([.885,bounds.y0,.015,bounds.height])
    fig.colorbar(h,cax=cax,label='Resolved end time [yr]')
    for ax in (top,bot):
        ax.set_xscale('log');ax.set_ylabel(r'$\alpha_0$'); ax.set_yticks(alphas,[f'{a:.2f}' for a in alphas]);ax.tick_params(labelsize=8.5)
    bot.set_xticks(10.**np.arange(-14,3,2));bot.set_xlabel(r'Remnant PBH mass [$M_\odot$]')
    for ext in ('png','pdf'):fig.savefig(folder/f'qcd_time_coverage.{ext}',dpi=200)
    plt.close(fig)

if __name__=='__main__': main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
