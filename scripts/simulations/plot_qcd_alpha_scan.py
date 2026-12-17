"""Rebuild occupation and peak-strain figures from the QCD alpha scan.
Choose a PBH mass with --mass-solar and optional alpha values with --alpha.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.comparison_gw_quadrature import compressed_angular_quadrature
from pbh_sr.rates import ParamCalculator, multipoles, spectrum
from pbh_sr.rates.ConvertedFunctions import ann_2p, ann_3d, trans_6g_5g
from pbh_sr.evolution.plot_n8_occupation_comparison import styles

from pbh_sr.evolution.qcd_alpha_scan_n8 import ALPHAS, accepted_files, qcd_prefix, trajectory_file, validate_qcd_metadata
from pbh_sr.storage.run_storage import DATA_ROOT, artifact, number
CHANNELS = ("211 ann.", "322 ann.", "644 → 544")
DEFAULT = DATA_ROOT
PARAMS = {"font.family":"serif","font.size":11,"mathtext.fontset":"stix","text.usetex":False,"savefig.dpi":210}


def load_run(folder, alpha, *, mass_solar=None, spin=None):
    input_file = trajectory_file(folder, "input.json")
    if not input_file.exists():
        raise FileNotFoundError(f"No QCD input metadata at {input_file}. Select a saved run with --alpha, --mass-solar and, if used, --tag.")
    cfg = json.loads(input_file.read_text())
    if cfg["alpha_0"] != alpha or (mass_solar is not None and mass_solar != cfg["mass_solar"]) or (spin is not None and spin != cfg["initial_spin"]):
        raise ValueError(f"Selected alpha, mass or spin differs from the metadata for {folder}")
    validate_qcd_metadata(cfg)
    archive = trajectory_file(folder, "evolution.npz")
    paths = [archive] if archive.exists() else accepted_files(folder)
    if not paths:
        raise FileNotFoundError(f"No saved evolution for alpha={alpha}")
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as a:
            if path == archive and bool(a.get("curvature_211", False)) != cfg.get("curvature_211", False):
                raise ValueError(f"211 annihilation model disagrees with input metadata for {path}")
            basis = [tuple(map(int,s)) for s in a["LEVELS"]]
            if parts and levels != basis:
                raise ValueError("Level ordering changed between checkpoints")
            levels = basis
            parts.append(tuple(np.asarray(a[k]) for k in ("tau","ln_eps_all","Mtil","astar")))
    terminal = trajectory_file(folder, "terminal_state.npz")
    if terminal.exists() and not archive.exists():
        with np.load(terminal,allow_pickle=False) as a:
            root = tuple(np.asarray(a[k]) for k in ("tau","ln_eps_all","Mtil","astar"))
        cutoff = root[0][0]
        clipped = []
        for t,e,q,spin in parts:
            valid=t<cutoff
            if np.any(valid):
                clipped.append((t[valid],e[:,valid],q[valid],spin[valid]))
        parts = clipped + [root]
    parts.sort(key=lambda v:v[0][0])
    t, logs, mass, spin = [np.concatenate(v,axis=-1) for v in zip(*parts)]
    # Repeated accepted boundary samples can occur between adjacent chunks.
    unique = np.r_[True,np.diff(t)>0]
    if np.any(np.diff(t)<0) or t[0]!=0:
        raise ValueError(f"Incomplete prefix or unordered accepted times in {folder}")
    M0 = cfg["mass_solar"] * sim.M_SUN_PLANCK
    years = t[unique] * M0*sim.T_PL_S/(alpha*sim.YEAR_S)
    stop = float(cfg.get("requested_end_years",1e15))
    settings = trajectory_file(folder, "run_settings.json")
    meta = json.loads(settings.read_text()) if settings.exists() else {}
    full = bool(np.isclose(years[-1],stop,rtol=1e-8,atol=0))
    status = meta.get("actual_status", "complete" if full else "partial")
    declared = meta.get("actual_end_years")
    if declared is not None and not np.isclose(years[-1],declared,rtol=1e-7,atol=0):
        raise ValueError(f"Saved endpoint does not agree with metadata for {folder}")
    return {"curvature_211":cfg.get("curvature_211",False),
            "bose":cfg.get("bose_enhancement",False), "order":cfg.get("spectrum_order",2),
            "model":cfg.get("transition_model","legacy"), "levels":levels,"t":years,"e":logs[:,unique],"q":mass[unique],"spin":spin[unique],
            "alpha":alpha,"mass_solar":cfg["mass_solar"],"F_QCD_GeV":cfg["F_QCD_GeV"],
            "fa_GeV":cfg["fa_GeV"],"M0":M0,"stop":stop,"full":full,"status":status,"path":str(folder)}


def angular_powers(q, alpha0, *, include_flat_211=True):
    # Reuse the simulation's kernels and angular integration weights.
    theta, weights = compressed_angular_quadrature()
    P = np.zeros((3,len(q)))
    for i in range(0,len(q),512):
        sl = slice(i,i+512)
        rg = q[sl,None]
        for j, kernel in enumerate((ann_2p,ann_3d,trans_6g_5g)):
            if j == 0 and not include_flat_211:
                continue
            P[j,sl] = np.sum(kernel(alpha0*rg,theta,G_N=1.,r_g=rg)*weights,axis=1)
    return P


def peak_strains(run):
    q, logs, levels = run["q"], run["e"], run["levels"]
    a0, M0 = run["alpha"], run["M0"]
    alpha = a0*q
    order = run["order"]
    w = np.stack([2*spectrum.energy(2,1,alpha,order), 2*spectrum.energy(3,2,alpha,order),
                  spectrum.gap(6,4,5,4,alpha,order)])
    curvature_211 = run.get("curvature_211", False)
    P = angular_powers(q, a0, include_flat_211=not curvature_211)
    rates = P/(a0**2*w*np.array([2,2,1])[:,None])
    if curvature_211:
        # The curved 211 coefficient is already angle-integrated and normalized for axion loss.
        rates[0] = ParamCalculator.calc_annihilation_rate(
            "2p", alpha, a0*w[0], G_N=1., r_g=q, curvature_211=True) / a0
    if run["model"] != "legacy":
        rates[2] = multipoles.dimensionless_rate(6,4,5,4,a0,q,run["model"],order)
    pairs = [((2,1,1),(2,1,1)),((3,2,2),(3,2,2)),((6,4,4),(5,4,4))]
    values = []
    for k,(first,second) in enumerate(pairs):
        l1 = logs[levels.index(first)]
        l2 = logs[levels.index(second)]
        one = M0**-2 if run["bose"] and first != second else 0.
        h = np.sqrt(np.exp(l1)*(np.exp(l2)+one))*np.sqrt(8*rates[k]/w[k])*M0/sim.KPC_PLANCK
        log_n_min = -2*np.log(M0)+np.log1p(-1e-12)
        eligible = (l1 >= log_n_min) & (l2 >= log_n_min)
        if not np.any(eligible) or not np.isfinite(h).all():
            raise ValueError("Invalid strain or missing one-axion initial state")
        peak = np.argmax(np.where(eligible,h,-np.inf))
        values.append(dict(alpha=a0,mass_solar=run["mass_solar"],F_QCD_GeV=run["F_QCD_GeV"],
                           fa_GeV=run["fa_GeV"],channel=CHANNELS[k],maximum_strain_1kpc=h[peak],
                           time_of_peak_years=run["t"][peak],saved_end_years=run["t"][-1],
                           end_reached=run["full"],run_status=run["status"],peak_at_initial_seed=bool(peak==0),
                           N_first_at_peak=float(np.exp(l1[peak]+2*np.log(M0))),
                           N_second_at_peak=float(np.exp(l2[peak]+2*np.log(M0)))))
    return values


def plot_occupations(runs, out):
    ncols = min(len(runs), 2)
    nrows = (len(runs) + ncols - 1) // ncols
    fig = plt.figure(figsize=(7*ncols, 4.2*nrows))
    grid = fig.add_gridspec(nrows,ncols,left=.085,right=.985,bottom=.06,top=.99,hspace=.26,wspace=.19)
    pal = styles(runs[0]["levels"])
    # Allow at least a decade before the first tenfold change in any level.
    left = 1e-9
    for run in runs:
        if not run["full"] and run["t"][-1] > 0:
            left = min(left,10.**(np.floor(np.log10(run["t"][-1]))-2))
        changes = np.flatnonzero(np.max(run["e"]-run["e"][:,0,None],axis=0)>np.log(10))
        if len(changes) and run["t"][changes[0]]>0:
            left = min(left,10.**(np.floor(np.log10(run["t"][changes[0]]))-1))
    end = max(run["stop"] for run in runs)
    left = min(left, end / 10)
    xs = np.unique(np.r_[left,10.**np.arange(6*np.ceil((np.log10(left)+2)/6),np.log10(end)-1,6),end])
    for ix,run in enumerate(runs):
        inner = grid[ix//ncols,ix%ncols].subgridspec(2,1,height_ratios=[1,4.5],hspace=.06)
        spin = fig.add_subplot(inner[0])
        ax = fig.add_subplot(inner[1],sharex=spin)
        t = run["t"]; positive=t>0
        if not run["full"]:
            for axis in (ax,spin):
                axis.axvspan(max(t[-1],left),end,color="#ededed",zorder=-4)
        spin.hlines(run["spin"][-1],left,t[-1],colors=".42",linestyles=":",lw=.7)
        spin.plot(t[positive],run["spin"][positive],c="k",lw=1.)
        a0 = run["spin"][0]
        spin.set_ylim(-.03,a0+.07); spin.set_yticks([0,round(a0/2,2),a0])
        spin.set_ylabel(r"$\tilde a$");spin.tick_params(labelbottom=False)
        spin.text(.98,.88,rf"$\tilde a_{{\rm end}}={run['spin'][-1]:.3f}$",transform=spin.transAxes,va="top",ha="right",fontsize=9,bbox={"fc":"white","ec":"none","alpha":.85,"pad":1})
        for k,st in enumerate(run["levels"]):
            color,ls=pal[st]
            ax.plot(t[positive],np.exp(run["e"][k,positive]),color=color,ls=ls,lw=1.)
        ax.set(yscale="log",ylim=(1e-65,1),ylabel=r"$\epsilon_i=N_i/(GM_0^2)$")
        ax.set_yticks(10.**np.array([-64,-48,-32,-16,0]))
        ax.text(.035,.92,rf"$\alpha_0={run['alpha']:g}$",transform=ax.transAxes,va="top",fontsize=13,bbox={"fc":"white","ec":"none","alpha":.85,"pad":1.5})
        if ix==0:
            for k,st in enumerate(run["levels"]):
                col,row = divmod(k,8)
                label = "".join(map(str,st)) if max(st)<10 else ",".join(map(str,st))
                ax.text(.43+.133*col,.44-.05*row,rf"$\epsilon_{{{label}}}$",color=pal[st][0],transform=ax.transAxes,fontsize=9.1)
        ax.set_xlabel(r"$t$ [yr]")
        for a in (spin,ax):
            a.set(xscale="log",xlim=(left,end));a.set_xticks(xs)
            a.grid(True,ls="--",lw=.5,c="0.86")
            a.set_axisbelow(True)
    if any(not run["full"] for run in runs):
        fig.text(.5,.012,"Grey regions are outside the saved trajectories.",ha="center",fontsize=10)
    for ext in ("png","pdf"): fig.savefig(artifact(out, f"qcd_occupations.{ext}"))
    plt.close(fig)


def plot_peaks(runs, rows, out):
    fig, ax = plt.subplots(figsize=(8.2,5))
    fig.subplots_adjust(left=.12,right=.97,top=.94,bottom=.19)
    for channel,c,marker in zip(CHANNELS,("#1764b1","#b82025","#70419a"),("o","s","D")):
        sub = [r for r in rows if r["channel"]==channel]
        for r in sub:
            ax.plot(r["alpha"],r["maximum_strain_1kpc"],marker=marker,mfc=c if r["end_reached"] else "white",mec=c,ms=7,mew=1.5,zorder=3)
            if r["peak_at_initial_seed"]:
                ax.plot(r["alpha"],r["maximum_strain_1kpc"],marker="x",color=("white" if r["end_reached"] else c),ms=4,mew=1.1,zorder=4)
    alphas = [r["alpha"] for r in runs]
    ax.set(xlim=(min(alphas)-.08,max(alphas)+.08),xticks=alphas,yscale="log",xlabel=r"Initial coupling $\alpha_0$",ylabel=r"Maximum recorded strain $h$ at 1 kpc")
    ax.grid(True,ls="--",lw=.6,c=".85")
    channels = [Line2D([],[],ls="none",marker=m,color=c,ms=7,label=label) for m,c,label in zip(("o","s","D"),("#1764b1","#b82025","#70419a"),(r"$211+211$ annihilation",r"$322+322$ annihilation",r"$644\to544$ transition"))]
    ax.legend(handles=channels,loc="best",framealpha=.91,fontsize=10)
    if any(not run["full"] for run in runs):
        fig.text(.5,.035,"Open markers: incomplete time windows. Crossed markers: maximum at the one-axion seed.",ha="center",va="bottom",fontsize=9)
    for ext in ("png","pdf"): fig.savefig(artifact(out, f"qcd_peak_strains.{ext}"))
    plt.close(fig)


def write_peak_table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=DEFAULT)
    parser.add_argument("--mass-solar", type=float, default=1e-6)
    parser.add_argument("--spin", type=float, default=.69)
    parser.add_argument("--alpha", type=float, nargs="+", choices=ALPHAS, default=ALPHAS)
    parser.add_argument("--flat-211", action="store_true", help="Select archived flat-space 211 runs")
    parser.add_argument("--tag", help="Run label supplied to the simulation or continuation")
    parser.add_argument("--outdir", type=Path, help="Directory for the figures and peak-strain summary")
    args=parser.parse_args()
    plt.rcParams.update(PARAMS)
    alphas = sorted(set(args.alpha))
    def selected(curvature_211):
        return [qcd_prefix(args.results, alpha, args.mass_solar, args.spin, args.tag,
                           curvature_211=curvature_211) for alpha in alphas]

    prefixes = selected(not args.flat_211)
    if not args.flat_211 and not any(trajectory_file(p, "input.json").exists() for p in prefixes):
        prefixes = selected(False)
    sources = prefixes
    # A deliberately selected historical scan root can still be replotted.
    selection_path = args.results / "plot_inputs.json"
    legacy = selection_path.exists() or (args.results / f"alpha_{alphas[0]:g}" / "input.json").is_file()
    if legacy:
        if args.tag:
            parser.error("Legacy scan folders do not support run tags")
        selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
        sources = [args.results / selection.get(f"{a:g}", f"alpha_{a:g}") for a in alphas]
    runs = [load_run(p, a, mass_solar=args.mass_solar, spin=args.spin) for p,a in zip(sources, alphas)]
    curvature_211 = runs[0]["curvature_211"]
    if any(run["curvature_211"] != curvature_211 for run in runs) or (args.flat_211 and curvature_211):
        parser.error("Choose a single 211 annihilation model for the entire QCD scan")
    prefixes = selected(curvature_211)
    per_run_rows = [peak_strains(run) for run in runs]
    for prefix, peaks in zip(prefixes, per_run_rows):
        prefix.parent.mkdir(parents=True, exist_ok=True)
        write_peak_table(artifact(prefix, "qcd_peak_strains.csv"), peaks)
    rows = [row for peaks in per_run_rows for row in peaks]
    directory = args.outdir or (args.results if legacy else prefixes[0].parent)
    directory.mkdir(parents=True, exist_ok=True)
    if len(prefixes) == 1:
        out = directory / prefixes[0].name
    else:
        group = "-".join(number(a) for a in alphas)
        label = f"_QCD_axion_M_{number(args.mass_solar)}Msun_n8_spin{number(args.spin)}"
        out = directory / (f"alphas_{group}" + label + (f"_{args.tag}" if args.tag else "")
                           + ("_curv211" if curvature_211 else ""))
    if len(prefixes) > 1 or args.outdir:
        write_peak_table(artifact(out, "qcd_peak_strains.csv"), rows)
    plot_occupations(runs,out)
    plot_peaks(runs,rows,out)


if __name__=="__main__":
    main()
