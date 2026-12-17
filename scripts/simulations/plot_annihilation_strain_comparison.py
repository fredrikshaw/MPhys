"""Four-panel annihilation-strain comparison from saved evolution archives.

Matches plot_self_interaction_comparison.py: shared axes, spin strips,
in-panel fa text and coloured state labels in the first panel only.
Default distance is 1 kpc. No ODE simulations are run by this script.
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext
import numpy as np

from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.plot_self_interaction_comparison import load_cases, PANEL_LABELS, STYLES, figure_prefix
from pbh_sr.evolution.run_self_interaction_comparison import DEFAULT_OUTPUT, add_comparison_selectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--distance-kpc", type=float, default=1.0)
    parser.add_argument("--start-years", type=float)
    parser.add_argument("--end-years", type=float)
    add_comparison_selectors(parser)
    args = parser.parse_args()
    if not np.isfinite(args.distance_kpc) or args.distance_kpc <= 0:
        parser.error("distance-kpc must be positive and finite")
    runs = load_cases(args.results, alpha=args.alpha, mass_solar=args.mass_solar, spin=args.spin,
                      target_years=args.target_years, flat_211=args.flat_211)
    start = args.start_years if args.start_years is not None else min(r[3] for r in runs)
    end = args.end_years if args.end_years is not None else runs[0][1]["requested_end_years"]
    if not np.isfinite(start) or not np.isfinite(end) or not 0 < start < end:
        parser.error("Require 0 < start-years < end-years")

    prepared, extrema = [], []
    for dim, settings, _, _ in runs:
        physical = sim.to_physical(dim, settings["mass_solar"], r_kpc=args.distance_kpc)
        expected = dim.eps_all*np.sqrt(8*dim.ann_coeff_all/dim.omega_ann_over_mu)
        if not np.allclose(expected, dim.h_dimless_all, rtol=1e-12, atol=0):
            raise ValueError("Saved annihilation strain does not match its coefficients")
        curves, peaks = [], {}
        for k, (n,l,m) in enumerate(dim.LEVELS):
            label = f"{n}{l}{m}"
            if not dim.ann_available[(n,l)]:
                raise ValueError(f"No annihilation formula for {label}")
            valid = ((physical.t_yr > 0) & (physical.N_all[k] >= 1-1e-12)
                     & np.isfinite(physical.h_all[k]) & (physical.h_all[k] > 0))
            visible = valid & (physical.t_yr >= start) & (physical.t_yr <= end)
            if not np.any(visible):
                raise ValueError(f"No valid strain samples for {label} in {settings['case']}")
            values = physical.h_all[k, visible]
            extrema.extend([float(values.min()),float(values.max())])
            curves.append((label, np.where(valid, physical.h_all[k], np.nan)))
            indices = np.flatnonzero(visible)
            peak_index = indices[np.argmax(values)]
            peaks[label] = {"strain": float(physical.h_all[k,peak_index]),
                            "time_years": float(physical.t_yr[peak_index])}
        prepared.append((dim, settings, physical, curves, peaks))
    ymin = float(10.0**(np.floor(np.log10(min(extrema)))-1))
    ymax = float(10.0**np.ceil(np.log10(max(extrema))))
    xticks = np.power(10.0, np.linspace(np.log10(start), np.log10(end), 7))
    yticks = np.power(10.0, np.arange(np.ceil(np.log10(ymin)/10)*10,
                                    np.log10(ymax)+0.1, 10))
    plt.rcParams.update({"font.family":"serif", "font.size":11,
                         "mathtext.fontset":"stix", "text.usetex":False,
                         "axes.linewidth":0.9, "savefig.dpi":220})
    fig = plt.figure(figsize=(12.0,9.0))
    outer = fig.add_gridspec(2,2,left=0.09,right=0.98,bottom=0.085,
                            top=0.985,hspace=0.28,wspace=0.22)
    strain_axes, spin_axes = [], []
    for index, (dim, settings, physical, curves, _) in enumerate(prepared):
        inner = outer[index//2,index%2].subgridspec(2,1,height_ratios=[1,4],hspace=0.055)
        spin_ax = fig.add_subplot(inner[0],sharex=spin_axes[0] if spin_axes else None,
                                 sharey=spin_axes[0] if spin_axes else None)
        ax = fig.add_subplot(inner[1],sharex=spin_ax,
                             sharey=strain_axes[0] if strain_axes else None)
        spin_axes.append(spin_ax)
        strain_axes.append(ax)
        positive = physical.t_yr > 0
        spin_ax.plot(physical.t_yr[positive],dim.astar[positive],color="black",lw=1.2)
        spin_ax.axhline(dim.astar[-1],color="0.35",ls=":",lw=0.8)
        spin_ax.text(0.98,0.92,rf"$\tilde{{a}}_f={dim.astar[-1]:.3f}$",
                     ha="right",va="top",transform=spin_ax.transAxes,fontsize=10,
                     bbox={"facecolor":"white","edgecolor":"none","alpha":0.85,"pad":0.8})
        spin_ax.set_ylim(-0.025,0.75)
        spin_ax.set_yticks([0,0.35,0.69])
        spin_ax.set_ylabel(r"$\tilde{a}$",fontsize=12)
        spin_ax.tick_params(axis="x",which="both",labelbottom=False)
        for label, curve in curves:
            color, line = STYLES[label]
            ax.plot(physical.t_yr[positive],curve[positive],color=color,ls=line,lw=1.6,
                    label=rf"$h_{{{label}}}^{{\mathrm{{ann}}}}$")
        ax.text(0.72,0.55,PANEL_LABELS[index],transform=ax.transAxes,
                ha="center",va="center",fontsize=13)
        if index == 0:
            for k, (label,(color,_)) in enumerate(STYLES.items()):
                ax.text(0.67,0.44-0.09*k,rf"$h_{{{label}}}^{{\mathrm{{ann}}}}$",
                        color=color,transform=ax.transAxes,fontsize=14,ha="left",va="center")
        ax.set_yscale("log")
        ax.set_ylim(ymin,ymax)
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_ylabel(rf"$h_i^{{\mathrm{{ann}}}}$ at ${args.distance_kpc:g}\,\mathrm{{kpc}}$",fontsize=13)
        ax.set_xlabel(r"$t\;[\mathrm{yr}]$",fontsize=12)
        for axis in (spin_ax,ax):
            axis.set_xscale("log")
            axis.set_xlim(start,end)
            axis.xaxis.set_major_locator(FixedLocator(xticks))
            axis.xaxis.set_major_formatter(LogFormatterMathtext())
            axis.grid(True,which="major",color="0.86",ls="--",lw=0.6)
            axis.tick_params(labelsize=10)
        if dim.termination_reason != "completed":
            ax.axvline(physical.t_yr[-1],color="0.3",ls=":",lw=0.8)
            ax.text(0.98,0.08,"Stopped at bosenova threshold",transform=ax.transAxes,
                    ha="right",fontsize=9,bbox={"facecolor":"white","edgecolor":"none"})
    output = figure_prefix(args.results, f"annihilation_strain_comparison_d{args.distance_kpc}kpc", runs[0][1])
    for extension in ("png","pdf"):
        fig.savefig(output.parent / f"{output.name}.{extension}")
    validation = {
        "distance_kpc":args.distance_kpc,"x_limits_years":[start,end],
        "strain_limits":[ymin,ymax],"spin_limits":[-0.025,0.75],
        "all_strain_axes_identical":all(a.get_xlim()==strain_axes[0].get_xlim() and a.get_ylim()==strain_axes[0].get_ylim() for a in strain_axes),
        "all_spin_axes_identical":all(a.get_xlim()==spin_axes[0].get_xlim() and a.get_ylim()==spin_axes[0].get_ylim() for a in spin_axes),
        "plotted_levels":list(STYLES),"curves_per_panel":[len(p[3]) for p in prepared],
        "policy":"All four levels; N>=1-1e-12; finite positive h; no relative-strain cutoff; NaN gaps",
        "source":"Existing saved annihilation-strain arrays; original GW formula/convention",
        "cases":[{"case":settings["case"],"end_years":float(physical.t_yr[-1]),
                  "termination_reason":dim.termination_reason,"peaks":peaks}
                 for dim,settings,physical,_,peaks in prepared],
    }
    output.with_name(output.name+"_validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(json.dumps(validation,indent=2))
    plt.close(fig)


if __name__ == "__main__":
    main()
