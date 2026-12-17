"""Detector bands and paired changes for the reduced level models."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from pbh_sr.plotting.plot_detector_bands import _event_curves, plot_bands
import matplotlib.pyplot as plt
if __package__:
    from . import plot_physics_update as fig
else:
    import plot_physics_update as fig

REF = fig.previous.REFERENCE / "curvature211"
RADII = fig.previous.REFERENCE / "pbhbounds_remnant_event_radius.csv"


def draw_band(path, target, case, label, tex):
    data = fig.load_grid(path,case)
    plot_bands(*fig.band_arrays(data), RADII, target, use_tex=tex, coupling_label=label)
    return data


def change_stats(rows):
    paired = [r for r in rows if r["status"]=="both"]
    if not paired:
        return dict(pairs=0)
    differences = np.array([100*(r["reach_ratio"]-1.) for r in paired])
    old = max(rows, key=lambda r:r["old_kpc"] or 0.)
    new = max(rows, key=lambda r:r["new_kpc"] or 0.)
    worst = paired[int(np.argmax(abs(differences)))]
    return dict(pairs=len(paired),median_abs_pct=float(np.median(abs(differences))),
                max_abs_pct=float(max(abs(differences))),max_abs_mass=worst["mass_solar"],
                above_10pct=int(np.sum(abs(differences)>=10)),
                channel_changes=sum(r["old_channel"]!=r["new_channel"] for r in paired),
                old_max_kpc=old["old_kpc"],new_max_kpc=new["new_kpc"],
                max_change_pct=100*(new["new_kpc"]/old["old_kpc"]-1),
                new_max_mass=new["mass_solar"],new_max_alpha=new["new_alpha"],
                new_max_channel=new["new_channel"],new_max_detector=new["new_detector"])


def pair(old,new,out):
    _,detectors,envelope=fig.pair_grids(old,new,_event_curves(RADII)[0])
    out.mkdir(exist_ok=True,parents=True)
    stats={}
    for key,rows in (("by_detector",detectors),("by_mass",envelope)):
        with (out/(key+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        stats[key]=change_stats(rows)
    (out/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print(out.name,stats["by_mass"],flush=True)
    return envelope


def contrasts(choices,out,tex):
    # Each column compares the maximum over eligible detectors at each mass.
    with plt.rc_context({"font.family":"serif","font.serif":["Computer Modern Roman" if tex else "DejaVu Serif"],
                         "text.usetex":tex, "mathtext.fontset":"cm","font.size":11,"axes.linewidth":.8}):
        f,ax=plt.subplots(2,2,figsize=(11.8,6.7),sharex=True,sharey=False,
                         gridspec_kw={"height_ratios":[2.25,1.]})
        f.subplots_adjust(left=.08,right=.983,bottom=.115,top=.925,wspace=.175,hspace=.11)
        for col,(title,choices_col) in enumerate(choices):
            top,bot=ax[:,col]
            top.set_title(title,pad=9)
            for label,rows,side,color,style,width in choices_col:
                x=np.asarray([r["mass_solar"] for r in rows])
                y=np.asarray([r[side+"_kpc"] for r in rows],dtype=float)
                top.plot(x,y,color=color,ls=style,lw=width,label=label)
                if side=="new":
                    dy=np.asarray([r["change_percent"] for r in rows],dtype=float)
                    bot.plot(x,dy,color=color,ls="-",lw=1.1,marker=".",ms=2.9)
            top.set_yscale("log")
            top.set_ylim(1e-22,1.e4)
            top.set_yticks([10.**k for k in range(-20,5,4)])
            top.legend(loc="upper left",frameon=False,fontsize=9.6,handlelength=3)
            if col:
                bot.set_yscale("symlog",linthresh=.1,linscale=.9)
            else:
                span=max(1.1, max(abs(float(r["change_percent"] or 0)) for r in choices_col[-1][1])*1.1)
                bot.set_ylim(-span, span)
            bot.axhline(0,color="0.2",lw=.7,zorder=0)
            bot.set_xlabel(r"$M_{\rm PBH}\ [M_\odot]$",fontsize=13)
            if col:
                top.tick_params(labelleft=False)
            for a in (top,bot):
                a.set_xscale("log")
                a.set_xlim(1.e-14,1.)
                a.set_xticks(10.**np.arange(-14,1,2))
                a.grid(which="major",color=".87",lw=.6,ls="--")
                a.set_axisbelow(True)
                a.minorticks_off()
        bot=ax[1,1]
        lo,hi=bot.get_ylim()
        ticks=[v for v in (-100,-1,0,1,100,1e4,1e6,1e8,1e10,1e12,1e14,1e16,1e18,1e20,1e22,1e24) if lo<v<hi]
        def label(v):
            if abs(v)<=100:
                return "$"+f"{v:g}"+"$"
            return "$10^{"+str(int(np.log10(v)))+"}$"
        bot.set_yticks(ticks, [label(v) for v in ticks])
        top=ax[0,0]
        top.set_ylabel(r"$d_{\max}\ [\mathrm{kpc}]$",fontsize=13)
        ax[1,0].set_ylabel(r"Step change [\%]" if tex else "Step change [%]",fontsize=12)
        for ext in ("png","pdf"):
            f.savefig(out/("reach_changes."+ext),dpi=220)
        plt.close(f)


def save_mass_summary(out):
    """Put each stage of the experiment side by side for the same PBH mass."""
    stages = ("free_reduction", "interacting_reduction", "scattering_change",
              "extra_sampling", "combined_dense", "screening", "completion")
    records = {}
    for stage in stages:
        with (out/stage/"by_mass.csv").open() as f:
            records[stage] = {r["mass_solar"]: r for r in csv.DictReader(f)}
    values = []
    for mass, fr in records["free_reduction"].items():
        levels, rates, grid, both, screen, finish = (records[s][mass] for s in stages[1:])
        values.append(dict(
            mass_solar=mass, radius_1yr_kpc=fr["radius_kpc"],
            free_full_kpc=fr["old_kpc"], free_reduced_kpc=fr["new_kpc"],
            free_reduction_pct=fr["change_percent"], free_channel=fr["new_channel"],
            free_detector=fr["new_detector"], free_alpha=fr["new_alpha"],
            si_full_old_kpc=levels["old_kpc"], si_reduced_old_kpc=levels["new_kpc"],
            si_reduced_matched_kpc=rates["new_kpc"], si_reduced_dense_kpc=grid["new_kpc"],
            si_reduction_pct=levels["change_percent"], scattering_pct=rates["change_percent"],
            denser_sampling_pct=grid["change_percent"], si_combined_pct=both["change_percent"],
            si_channel=grid["new_channel"], si_detector=grid["new_detector"],
            si_alpha=grid["new_alpha"], si_fa_GeV=grid["new_fa_GeV"],
            si_status=grid["new_run_status"], si_screened_kpc=screen["new_kpc"],
            si_complete_only_kpc=finish["new_kpc"]))
    with (out/"by_mass.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--tables",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--stage",choices=("free","matched","full"),default="full")
    parser.add_argument("--no-tex",action="store_true")
    args=parser.parse_args()
    root,out,tex=args.tables,args.output,not args.no_tex
    out.mkdir(exist_ok=True,parents=True)
    free=draw_band(root/"free",out/"free","free",r"$f_a=\infty\qquad20$ levels, 59 transitions",tex)
    free_comparison=pair(fig.load_grid(REF/"free-multipole","free"),free,out/"free_reduction")
    if args.stage=="free":
        return
    label=r"$10^{13}\leq f_a/\mathrm{GeV}\leq10^{16}\qquad29$ levels, 100 transitions"
    def si(tag):
        return fig.load_grid(root/tag,"interacting")
    archived=fig.load_grid(REF/"interacting-multipole","interacting")
    first=si("reference") if (root/"reference/band_edges.csv").is_file() else archived
    if first is not archived:
        pair(archived,first,out/"reference_retries")
    control=si("control")
    matched=draw_band(root/"matched",out/"matched","interacting",label,tex)
    red=pair(first,control,out/"interacting_reduction")
    scat=pair(control,matched,out/"scattering_change")
    pair(first,matched,out/"combined_matched")
    pair(si("paired_old"),si("paired_new"),out/"scattering_both_complete")
    if args.stage=="matched":
        return
    full=draw_band(root/"interacting",out/"interacting","interacting",label,tex)
    filtered=draw_band(root/"screened",out/"screened","interacting",label+r" (screened)",tex)
    dense=pair(matched,full,out/"extra_sampling")
    pair(first,full,out/"combined_dense")
    pair(archived,full,out/"relative_to_published")
    pair(full,si("no_fallback"),out/"excluding_stationary")
    pair(full,filtered,out/"screening")
    pair(full,si("complete"),out/"completion")
    save_mass_summary(out)
    # For a compact visual comparison the lower axes show the relative change
    # at each step of the experiment, in the same order as the upper legend.
    contrasts([
        ("Free field",[
            ("Full model",free_comparison,"old","#272a34","--",2.5),
            ("Reduced model",free_comparison,"new","#126a8a","-",1.1)]),
        ("Self-interacting field",[
            ("Full model",red,"old","#272a34","--",2.5),
            ("Reduced model",red,"new","#126a8a","-",1.8),
            ("Updated scattering",scat,"new","#c65029","-.",1.4),
            ("Full parameter grid",dense,"new","#51843e","-",1.0)])],out,tex)


if __name__=="__main__":
    main()
