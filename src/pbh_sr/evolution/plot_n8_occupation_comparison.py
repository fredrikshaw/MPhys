"""Reproduce the occupation/spin comparison for all 32 evolved n=8 states.

The partial fa=1e10 case ends at its saved checkpoint; unsimulated time is
shaded. This script writes figures/plot metadata only, not strain tables.
"""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext
import numpy as np
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.run_n8_self_interaction_comparison import DEFAULT_OUTPUT, CASES
from pbh_sr.evolution.run_self_interaction_comparison import add_comparison_selectors
from pbh_sr.storage.run_storage import artifact
from pbh_sr.evolution.plot_self_interaction_comparison import PANEL_LABELS, comparison_archive, figure_prefix


def load_runs(directory, *, alpha=0.1, mass_solar=1e-6, spin=0.69, target_years=1e15, flat_211=False):
    runs=[]
    for case in CASES:
        settings, archive = comparison_archive(directory, case, alpha=alpha, mass_solar=mass_solar,
                                               spin=spin, max_n=8, target_years=target_years, flat_211=flat_211)
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=settings["archive_sha256"]:
            raise ValueError(f"Changed archive: {archive}")
        with np.load(archive,allow_pickle=False) as a:
            if bool(a.get("curvature_211", False)) != settings["curvature_211"]:
                raise ValueError(f"Saved 211 annihilation model disagrees with settings in {archive}")
            data={key:a[key].copy() for key in ("tau","ln_eps_all","astar","LEVELS","epsilon_seed")}
        data["years"]=data["tau"]*settings["mass_solar"]*sim.M_SUN_PLANCK*sim.T_PL_S/(settings["alpha_0"]*sim.YEAR_S)
        data["levels"]=[tuple(map(int,row)) for row in data["LEVELS"]]
        settings.setdefault("transition_model", "legacy")
        data["settings"]=settings
        runs.append(data)
    for key in ("mass_solar","alpha_0","initial_spin","max_n","levels","epsilon_seed","include_absorption","include_GW_losses","transition_model","curvature_211","requested_end_years","simulation_sha256"):
        if any(r["settings"][key]!=runs[0]["settings"][key] for r in runs):
            raise ValueError(f"Inconsistent physical comparison parameter: {key}")
    return runs


def styles(levels):
    palette=[tuple(.72*np.asarray(c)) for c in list(plt.get_cmap("tab20").colors)+list(plt.get_cmap("tab20b").colors)]
    out={state:(palette[k],("-","--","-.",":")[(state[0]-state[1]-1)%4]) for k,state in enumerate(levels)}
    out.update({(2,1,1):("#1764b1","-"),(3,1,1):("#c97a19","-."),
                (3,2,2):("#c62828","--"),(4,3,3):("#238b45","-"),
                (4,2,2):("#b15928","-."),(5,4,4):("#8e63c7",":"),
                (6,4,4):("#6a3d9a","--"),(8,4,4):("#e7298a","-"),
                (7,6,6):("#008080","--"),(8,6,6):("#4c72b0",":"),
                (5,3,3):("#66a61e","--"),(6,3,3):("#739b35","-."),
                (7,4,4):("#bdbd22","-."),(7,2,2):("#d95f02","--"),
                (8,3,3):("#1b9e77",":")})
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=DEFAULT_OUTPUT)
    add_comparison_selectors(parser)
    args = parser.parse_args()
    runs = load_runs(args.results, alpha=args.alpha, mass_solar=args.mass_solar, spin=args.spin,
                     target_years=args.target_years, flat_211=args.flat_211)
    start,end=1e-9,runs[0]["settings"]["requested_end_years"]
    seed=float(runs[0]["epsilon_seed"]);ymin=10**np.floor(np.log10(seed));ymax=1.
    plt.rcParams.update({"font.family":"serif","font.size":11,"mathtext.fontset":"stix", "text.usetex":False,"axes.linewidth":.9,"savefig.dpi":220})
    fig=plt.figure(figsize=(12,9))
    outer=fig.add_gridspec(2,2,left=.09,right=.98,bottom=.085,top=.985,hspace=.28,wspace=.22)
    xticks=10**np.linspace(np.log10(start),np.log10(end),7)
    yticks=10.**np.array([-64,-48,-32,-16,0])
    state_styles=styles(runs[0]["levels"]);mains=[];spins=[]
    for index,data in enumerate(runs):
        inner=outer[index//2,index%2].subgridspec(2,1,height_ratios=[1,4],hspace=.055)
        spin=fig.add_subplot(inner[0],sharex=spins[0] if spins else None,sharey=spins[0] if spins else None)
        ax=fig.add_subplot(inner[1],sharex=spin,sharey=mains[0] if mains else None)
        spins.append(spin);mains.append(ax)
        t=data["years"];positive=t>0;s=data["settings"];partial=s["termination_reason"]!="completed"
        if partial:
            for a in (ax,spin):a.axvspan(t[-1],end,facecolor="0.94",hatch="//",edgecolor="0.85",lw=0,zorder=0)
            ax.text(.91,.45,"Not\nsimulated",transform=ax.transAxes,ha="center",va="center",fontsize=9,color="0.4")
        spin.plot(t[positive],data["astar"][positive],color="black",lw=1.2)
        spin.axhline(data["astar"][-1],color="0.35",ls=":",lw=.8)
        sub=r"\mathrm{end}" if partial else "f"
        spin.text(.98,.92,rf"$\tilde{{a}}_{{{sub}}}={data['astar'][-1]:.3f}$",transform=spin.transAxes,ha="right",va="top",fontsize=10,bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":.8})
        spin.set(ylim=(-.025,.75),yticks=[0,.35,.69],ylabel=r"$\tilde{a}$")
        spin.tick_params(axis="x",which="both",labelbottom=False)
        for k,state in enumerate(data["levels"]):
            color,line=state_styles[state]
            ax.plot(t[positive],np.exp(data["ln_eps_all"][k,positive]),color=color,ls=line,lw=1.2)
        case_x,case_y=[(.27,.59),(.60,.50),(.28,.50),(.60,.50)][index]
        ax.text(case_x,case_y,PANEL_LABELS[index],transform=ax.transAxes,ha="center",va="center",fontsize=13)
        if index==0:
            for k,state in enumerate(data["levels"]):
                column,row=divmod(k,16)
                label="".join(map(str,state)) if max(state)<10 else ",".join(map(str,state))
                ax.text(.51+.125*column,.89-.048*row,rf"$\epsilon_{{{label}}}$",transform=ax.transAxes,color=state_styles[state][0],fontsize=9.5,ha="left",va="center")
        ax.set_yscale("log");ax.set_ylim(ymin,ymax)
        ax.yaxis.set_major_locator(FixedLocator(yticks));ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_ylabel(r"$\epsilon_i=N_i/(G M_0^2)$",fontsize=13);ax.set_xlabel(r"$t\;[\mathrm{yr}]$",fontsize=12)
        for a in (ax,spin):
            a.set_xscale("log");a.set_xlim(start,end);a.xaxis.set_major_locator(FixedLocator(xticks));a.xaxis.set_major_formatter(LogFormatterMathtext());a.grid(True,color=".86",ls="--",lw=.6);a.tick_params(labelsize=10)
    output = figure_prefix(args.results, "occupation_comparison", runs[0]["settings"])
    for extension in ("png", "pdf"):
        fig.savefig(output.parent / f"{output.name}.{extension}")
    validation={"all_32_levels_plotted_each_panel":[len(a.lines)==32 for a in mains],"matching_occupation_axes":all(a.get_xlim()==mains[0].get_xlim() and a.get_ylim()==mains[0].get_ylim() for a in mains),"matching_spin_axes":all(a.get_xlim()==spins[0].get_xlim() and a.get_ylim()==spins[0].get_ylim() for a in spins),"x_limits_years":[start,end],"epsilon_limits":[ymin,ymax],"partial_end_years":runs[-1]["years"][-1],"unsimulated_partial_region_shaded":True,"strain_tables_saved":False}
    artifact(output, "validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(json.dumps(validation,indent=2));plt.close(fig)


if __name__=="__main__":main()
