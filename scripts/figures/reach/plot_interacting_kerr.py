"""Detector reach of self-interacting axions with Kerr superradiance.

All comparisons use the same detector set and frequency/observation cuts.
The default input is the result archive shipped with the source tree.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pbh_sr.paths import DATA_DIR, RUNS_DIR
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FuncFormatter

if __package__:
    from .plot_reduced_reach import fig,draw_band,pair,RADII
else:
    from plot_reduced_reach import fig,draw_band,pair,RADII


REF=DATA_DIR/"reference/reach"
LABEL=r"$10^{13}\leq f_a/\mathrm{GeV}\leq 10^{16}\qquad \tilde a_0=0.69$"
STYLE={"previous":("#2c4058","--"),"kerr":("#007875","-"),"number":("#bc560e","-."),"free":("#65469a","--")}


def style(tex):
    return {"font.family":"serif","font.serif":["Computer Modern Roman" if tex else "DejaVu Serif"],
            "text.usetex":tex,"mathtext.fontset":"cm","font.size":12}


def series(directory):
    with (directory/"best_reach_by_mass.csv").open() as f:
        rows=list(csv.DictReader(f))
    return {float(r["mass_solar"]):float(r["max_kpc"]) if r["max_kpc"] else np.nan for r in rows}


def comparison(lines, out, use_tex, title, ratio_label):
    """Upper panels are independent detector envelopes. Keep missing points as gaps."""
    x=np.array(sorted(lines[0][1]))
    ref=np.array([lines[0][1][m] for m in x])
    with plt.rc_context(style(use_tex)):
        f,(top,bot)=plt.subplots(2,1,figsize=(9.4,7.1),sharex=True,gridspec_kw={"height_ratios":[2.05,1.]})
        f.subplots_adjust(left=.122,right=.974,bottom=.108,top=.936,hspace=.09)
        ratios=[]
        for i,(label,data,key) in enumerate(lines):
            if set(data)!=set(x):
                raise ValueError("Mass grids do not agree")
            color,ls=STYLE[key]
            y=np.array([data[m] for m in x])
            top.plot(x,y,ls=ls,c=color,lw=2 if i==0 else 1.65,label=label)
            if i:
                ratio=y/ref
                ratios.extend(ratio[np.isfinite(ratio)])
                bot.plot(x,ratio,ls=ls,c=color,lw=1.5,marker=".",ms=3.5)
        top.set_yscale("log")
        top.set_ylabel(r"Best reach $d_{\max}$ [kpc]")
        top.set_title(title,loc="right",fontsize=12.5,pad=10)
        top.legend(loc="upper left",frameon=False,fontsize=10.5)
        bot.set(xlabel=r"$M_{\mathrm{PBH}}\ [M_\odot]$",ylabel=ratio_label)
        bot.axhline(1,ls="--",color="0.4",lw=.85,zorder=0)
        if ratios and (max(ratios)>4 or min(ratios)<.25):
            bot.set_yscale("log")
        for ax in (top,bot):
            ax.set(xscale="log",xlim=(1e-14,1.))
            ax.set_xticks(10.**np.arange(-14,1,2))
            ax.grid(color=".87",ls="--",lw=.6)
            ax.set_axisbelow(True)
        for ext in ("pdf","png"):
            f.savefig(out.with_suffix("."+ext),dpi=220)
        plt.close(f)


def coverage_plot(path, out, tex):
    # The categories report why the evolution ended. They are not distinct
    # physical phases, and a stop after a burst can hide later evolution.
    categories=["Completed","Recurrent dynamics","Computation limit","Collapse threshold","Other"]
    colors=["#d6ebe5","#3179a2","#dfab46","#a93750","#797e84"]
    key={"complete":0,"repeated_bursts":1,"multilevel_rebounds":1,"resolved_oscillations":1,
         "persistent_burst_train":1,"stiff_progress_limit":2,"step_budget":2,"wall_time_limit":2,
         "sample_budget":2,"bosenova_threshold":3}
    z=np.full((4,113,120),-1,dtype=int)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            index=(round(np.log10(float(row["fa_GeV"])))-13,round(8*np.log10(float(row["mass_solar"])))+112,
                   round(100*float(row["alpha"]))-1)
            if z[index]!=-1:raise ValueError("Duplicate coverage key")
            z[index]=key.get(row["status"],4)
    if z.min()<0:raise ValueError("Incomplete coverage grid")
    from matplotlib.patches import Patch
    with plt.rc_context(style(tex)):
        f,axes=plt.subplots(2,2,figsize=(10.7,7.6),sharex=True,sharey=True)
        f.subplots_adjust(left=.108,right=.973,bottom=.176,top=.94,hspace=.235,wspace=.10)
        for j,ax in enumerate(axes.flat):
            ax.imshow(z[j],origin="lower",extent=(.005,1.205,-14.0625,.0625),aspect="auto",interpolation="nearest",
                      cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(6)-.5,5))
            ax.set_title(r"$f_a=10^{"+str(13+j)+r"}\ \mathrm{GeV}$",loc="left",pad=7)
            ax.set_xticks(np.arange(.2,1.21,.2))
            ax.set_yticks(np.arange(-14,1,2))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:r"$10^{"+str(int(x))+r"}$"))
            if j>=2:ax.set_xlabel(r"$\alpha_0$")
            if j%2==0:ax.set_ylabel(r"$M_{\mathrm{PBH}}\ [M_\odot]$")
        f.legend(handles=[Patch(color=colors[i],label=categories[i]) for i in np.unique(z)],
                 ncol=5,loc="lower center",frameon=False,fontsize=10,bbox_to_anchor=(.54,.017))
        for ext in ("pdf","png"):f.savefig(out.with_suffix("."+ext),dpi=220)
        plt.close(f)


def fixed_couplings(root, out, tex):
    """Maximise over channels, detectors and alpha independently at each fixed fa."""
    with plt.rc_context(style(tex)):
        f,axes=plt.subplots(2,2,figsize=(11.2,8.2),sharex=True,sharey=True)
        f.subplots_adjust(left=.102,right=.975,bottom=.108,top=.943,hspace=.205,wspace=.09)
        for j,ax in enumerate(axes.flat):
            # One entry per mass. Missing candidates break the plotted line.
            for key,name in (("previous","Previous analytic"),("kerr","Relativistic Kerr")):
                entries={}
                with (root/key/f"{13+j}.csv").open() as fh:
                    for row in csv.DictReader(fh):
                        entries[float(row["mass_solar"])]=float(row["max_kpc"]) if row["max_kpc"] else np.nan
                x=np.array(sorted(entries))
                y=np.array([entries[m] for m in x])
                color,ls=STYLE[key]
                ax.plot(x,y,ls=ls,c=color,lw=1.9 if key=="previous" else 1.5,label=name)
            ax.set_title(r"$f_a=10^{"+str(13+j)+r"}\ \mathrm{GeV}$",loc="right",pad=6,fontsize=12.5)
            ax.set(xscale="log",yscale="log",xlim=(1e-14,1.),ylim=(1e-28,1.e3))
            ax.set_xticks(10.**np.arange(-14,1,2))
            ax.set_yticks(10.**np.arange(-28,3,5))
            ax.grid(which="major",color=".88",lw=.65,ls="--")
            ax.minorticks_off()
            ax.set_axisbelow(True)
            if j>=2:ax.set_xlabel(r"$M_{\mathrm{PBH}}\ [M_\odot]$")
            if j%2==0:ax.set_ylabel(r"Best reach [kpc]")
        axes[0,0].legend(loc="upper left",frameon=False,fontsize=10)
        for ext in ("pdf","png"):
            f.savefig(out.with_suffix("."+ext),dpi=220)
        plt.close(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=REF/"interacting_kerr")
    p.add_argument("--output",type=Path,default=RUNS_DIR/"redraw_interacting_kerr")
    p.add_argument("--no-tex",action="store_true")
    args=p.parse_args()
    root,out,tex=args.tables,args.output,not args.no_tex
    out.mkdir(exist_ok=True,parents=True)
    archive=REF/"reduced_escape/interacting"
    old=root/"previous" if (root/"previous/band_edges.csv").exists() else archive
    previous=fig.load_grid(old,"interacting")
    current=draw_band(root/"kerr",out/"interacting_kerr","interacting",LABEL+r"$\qquad$Kerr SR",tex)
    dense=pair(previous,current,out/"kerr_vs_previous")
    if old!=archive:
        original=fig.load_grid(archive,"interacting")
        pair(original,previous,out/"reference_retries")
        pair(original,current,out/"kerr_vs_archived")
    for name in ("complete","no_fallback","screened"):
        check=fig.load_grid(root/"kerr"/name,"interacting")
        pair(current,check,out/("vs_"+name))
    draw_band(root/"kerr/complete",out/"interacting_complete","interacting",LABEL+r"$\qquad$Completed runs",tex)
    draw_band(root/"kerr/screened",out/"interacting_screened","interacting",LABEL+r"$\qquad$Screened rates",tex)
    for name in ("common_eligible","common_complete"):
        if (root/"previous"/name/"edge_sources.csv").exists():
            pair(fig.load_grid(root/"previous"/name,"interacting"),
                 fig.load_grid(root/"kerr"/name,"interacting"),out/name)
    comparison([("Previous analytic",series(old),"previous"),("Relativistic Kerr",series(root/"kerr"),"kerr")],
               out/"reach_comparison",tex,LABEL,"Ratio to previous")
    comparison([("Free field",series(REF/"kerr_sr/free"),"free"),("Self-interacting",series(root/"kerr"),"kerr")],
               out/"field_comparison",tex,r"Kerr SR$\qquad\tilde a_0=0.69$","Ratio to free field")
    if (root/"number/coverage.json").exists():
        cfg=json.loads((root/"number/coverage.json").read_text())
        subset=cfg["cells"]==3217
        base=(root/"previous/matched" if old!=archive else REF/"reduced_escape/matched") if subset else old
        revised=root/"kerr/matched" if subset else root/"kerr"
        control=fig.load_grid(root/"number","interacting")
        pair(fig.load_grid(base,"interacting"),control,out/"normalization")
        pair(control,fig.load_grid(revised,"interacting"),out/"kerr_vs_number")
        comparison([("Previous analytic",series(base),"previous"),(r"Analytic $\times\,2$",series(root/"number"),"number"),
                    ("Relativistic Kerr",series(revised),"kerr")],
                   out/"normalization_check",tex,f'{cfg["cells"]:,} matched parameter points',"Ratio to previous")
    if (root/"fixed/peak_reaches.csv").exists():
        fixed_couplings(root/"fixed",out/"by_decay_constant",tex)
    coverage_plot(root/"kerr/coverage.csv",out/"stopping_conditions",tex)
    screened=series(root/"kerr/screened")
    complete=series(root/"kerr/complete")
    with (out/"reach_by_mass.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["mass_solar","previous_kpc","kerr_kpc","change_percent","old_channel","kerr_channel","detector","alpha","fa_GeV","status","peak_h_1kpc","frequency_hz","duration_years","screened_kpc","complete_only_kpc"])
        for a in dense:
            writer.writerow([a["mass_solar"],a["old_kpc"],a["new_kpc"],a["change_percent"],a["old_channel"],
                             a["new_channel"],a["new_detector"],a["new_alpha"],a["new_fa_GeV"],a["new_run_status"],
                             a["new_h_peak"],a["new_frequency_hz"],a["new_duration_yr"],screened[a["mass_solar"]],complete[a["mass_solar"]]])


if __name__=="__main__":
    main()
