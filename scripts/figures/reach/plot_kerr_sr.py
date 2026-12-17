"""Draw the free-field reach and isolate the amplitude vs occupation factor."""
from pathlib import Path
import argparse,csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pbh_sr.paths import DATA_DIR,RUNS_DIR
if __package__:
    from .plot_reduced_reach import fig,draw_band,pair
else:
    from plot_reduced_reach import fig,draw_band,pair


def draw(rows,dest,tex):
    with plt.rc_context({"font.family":"serif","font.serif":["Computer Modern Roman" if tex else "DejaVu Serif"],
                         "text.usetex":tex,"mathtext.fontset":"cm","font.size":12}):
        f,(ax,bot)=plt.subplots(2,1,figsize=(9.4,7.1),sharex=True,
                                gridspec_kw={"height_ratios":[2.1,1.]})
        f.subplots_adjust(left=.12,right=.975,bottom=.105,top=.94,hspace=.08)
        data=rows[0]
        masses=np.array([r["mass_solar"] for r in data])
        for i,series,side,name,c,ls,lw in [
             (0,data,"old","Previous analytic","#333b4d","--",2),
             (1,rows[1],"new",r"Analytic $\times\,2$","#bc560e","-.",1.6),
             (2,data,"new","Relativistic Kerr","#007676","-",1.65)]:
            heights=np.array([r[side+"_kpc"] for r in series],dtype=float)
            ax.plot(masses,heights,label=name,c=c,ls=ls,lw=lw)
            if i:
                ratios=np.array([r["reach_ratio"] for r in series],dtype=float)
                bot.plot(masses,ratios,c=c,ls=ls,lw=lw)
        ax.set(yscale="log",ylim=(7e-21,2e3),ylabel=r"Best reach $d_{\max}$ [kpc]")
        ax.set_yticks(10.**np.arange(-20,4,4))
        bot.set(ylabel="Ratio to previous",xlabel=r"$M_{\rm PBH}\ [M_\odot]$")
        bot.axhline(1,lw=1.1,color=".35",ls="--")
        ax.legend(loc="upper left",frameon=False,fontsize=11)
        ax.set_title(r"$f_a=\infty\qquad\tilde a_0=0.69$",loc="right",pad=9,fontsize=13)
        for a in ax,bot:
            a.set(xscale="log",xlim=(1e-14,1.)); a.set_xticks(10.**np.arange(-14,1,2))
            a.grid(which="major",color=".87",ls="--",lw=.65); a.set_axisbelow(True)
        for ext in ("png","pdf"):
            f.savefig(dest/("reach_comparison."+ext),dpi=230)
        plt.close(f)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables",type=Path,default=DATA_DIR/"reference/reach/kerr_sr")
    parser.add_argument("--output",type=Path,default=RUNS_DIR/"kerr_sr_redraw")
    parser.add_argument("--no-tex",action="store_true")
    args=parser.parse_args()
    root,out=args.tables,args.output
    out.mkdir(exist_ok=True,parents=True)
    previous=DATA_DIR/"reference/reach/reduced_escape/free"
    old=fig.load_grid(previous,"free")
    new=draw_band(root/"free",out/"free_kerr","free",
        r"$f_a=\infty\qquad\tilde a_0=0.69\qquad$ Kerr superradiance",not args.no_tex)
    new_complete=draw_band(root/"free/complete",out/"free_complete","free",
        r"$f_a=\infty\qquad$ Kerr superradiance, completed runs",not args.no_tex)
    number=fig.load_grid(root/"number","free")
    direct=pair(old,new,out/"kerr_vs_previous")
    corrected=pair(old,number,out/"normalization")
    pair(number,new,out/"kerr_vs_number")
    pair(fig.load_grid(previous/"complete","free"),new_complete,out/"complete")
    draw([direct,corrected],out,not args.no_tex)
    with (out/"reach_by_mass.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["mass_solar","previous_kpc","double_analytic_kpc","kerr_kpc","change_percent","old_channel","kerr_channel","detector","alpha","status","peak_h_1kpc","frequency_hz","duration_years"])
        for a,b in zip(direct,corrected,strict=True):
            assert a["mass_solar"]==b["mass_solar"]
            w.writerow([a["mass_solar"],a["old_kpc"],b["new_kpc"],a["new_kpc"],a["change_percent"],
                       a["old_channel"],a["new_channel"],a["new_detector"],a["new_alpha"],a["new_run_status"],
                       a["new_h_peak"],a["new_frequency_hz"],a["new_duration_yr"]])

if __name__=="__main__":
    main()
