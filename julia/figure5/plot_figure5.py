"""Plot the CSV trajectories written by run_figure5.jl (Python >=3.11).

python3 plot_figure5.py                         # all completed couplings
python3 plot_figure5.py --fa 1e16               # one panel
python3 plot_figure5.py --output-root other_dir # another experiment

States are already epsilon=N/(G*M0^2). Do NOT multiply by m or divide by GM^2
again. This plot is Figure 5-style; agreement with the paper is not asserted.
"""
import argparse
from pathlib import Path
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import os
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.getenv("MPHYS_RUNS_DIR", ROOT / "runs")).expanduser().resolve() / "julia" / "figure5"
COLORS = {"211": "#d62728", "322": "#204caa", "411": "#24964d",
          "422": "#c39200", "433": "#49a9d3"}


def load_run(directory):
    with (directory / "parameters.toml").open("rb") as f:
        meta = tomllib.load(f)
    data = np.atleast_1d(np.genfromtxt(directory / "trajectory.csv", delimiter=",", names=True))
    names = data.dtype.names or ()
    if not {"time_years", "spin", "mass_solar"}.issubset(names):
        raise ValueError(f"Missing trajectory columns in {directory}")
    if len(data) < 2 or not all(np.all(np.isfinite(data[name])) for name in names):
        raise ValueError(f"Insufficient or non-finite data in {directory}")
    if np.any(np.diff(data["time_years"]) < 0) or not np.any(data["time_years"] > 0):
        raise ValueError(f"Invalid time ordering in {directory}")
    for name in names:
        if name.startswith("epsilon_") and np.any(data[name] <= 0):
            raise ValueError(f"Non-positive occupation in {directory}: {name}")
    if not np.isclose(data["time_years"][-1], meta["end_years"], rtol=1e-9):
        raise ValueError(f"Incomplete run in {directory}")
    return data, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=HERE / "output_1e-3_to_1e7")
    parser.add_argument("--figure-dir", type=Path, default=HERE / "figures_1e-3_to_1e7")
    parser.add_argument("--fa", type=float, nargs="+")
    args = parser.parse_args()
    panels = {}
    for path in args.output_root.glob("fa_*/Nmax_*/parameters.toml"):
        data, meta = load_run(path.parent)
        fa = float(meta["fa_GeV"])
        if args.fa and not any(np.isclose(fa, x, rtol=1e-8, atol=0) for x in args.fa):
            continue
        panels.setdefault(fa, {})[int(meta["Nmax"])] = (data, meta)
    if not panels:
        parser.error("No completed trajectories found. Run the Julia driver first.")
    for fa, runs in panels.items():
        if set(runs) != {3, 4}:
            parser.error(f"Need both Nmax=3 and Nmax=4 for fa={fa:g}")
        a, b = runs[3][1], runs[4][1]
        for key in ("mu_eV", "M0_solar", "spin0", "alpha0", "end_years", "repository_commit"):
            if a[key] != b[key]:
                parser.error(f"Mismatched {key} between the two runs for fa={fa:g}")
    couplings = sorted(panels, reverse=True)
    ncols = min(2, len(couplings))
    nblocks = (len(couplings) + ncols - 1) // ncols
    fig, axes = plt.subplots(2 * nblocks, ncols, figsize=(5 * ncols, 6.4 * nblocks),
                             squeeze=False, height_ratios=[1, 3] * nblocks, layout="constrained")
    for panel, fa in enumerate(couplings):
        row, col = divmod(panel, ncols)
        spin_ax, state_ax = axes[2 * row, col], axes[2 * row + 1, col]
        for nmax, style in ((3, "--"), (4, "-")):
            data, meta = panels[fa][nmax]
            mask = data["time_years"] > 0
            time = data["time_years"][mask]
            spin_ax.plot(time, data["spin"][mask], style, color="black", lw=1.35)
            for mode, color in COLORS.items():
                field = f"epsilon_{mode}"
                if field in data.dtype.names:
                    state_ax.plot(time, data[field][mask], style, color=color, lw=1.35)
        for n in (2, 3, 4):
            cap = 1024 * np.pi * (fa / 1.22e19)**2 / (9 * meta["alpha0"]**3) * (n / 2)**4
            if 1e-14 < cap < 2:
                state_ax.axhline(cap, color="black", ls=":", lw=0.8, alpha=0.6)
        spin_ax.set_title(rf"$f_a=10^{{{np.log10(fa):g}}}\,\mathrm{{GeV}}$")
        spin_ax.set_xscale("log")
        spin_ax.set_xlim(meta.get("save_start_years", 1.0), meta["end_years"])
        spin_ax.set_ylim(0, 1.03)
        state_ax.set(xscale="log", yscale="log", ylim=(1e-14, 2), xlabel=r"Time [yr]")
        state_ax.set_xlim(meta.get("save_start_years", 1.0), meta["end_years"])
        for ax in (spin_ax, state_ax):
            ax.grid(alpha=0.16, which="major")
        if col == 0:
            spin_ax.set_ylabel(r"$\tilde a$")
            state_ax.set_ylabel(r"$\epsilon_{nlm}=N_{nlm}/(GM_0^2)$")
    for panel in range(len(couplings), nblocks * ncols):
        row, col = divmod(panel, ncols)
        axes[2 * row, col].set_visible(False)
        axes[2 * row + 1, col].set_visible(False)
    mode_handles = [Line2D([], [], color=c, label=rf"$|{m}\rangle$") for m, c in COLORS.items()]
    axes[1, 0].legend(handles=mode_handles, loc="lower right", fontsize=9)
    axes[0, 0].legend(handles=[Line2D([], [], color="black", ls="--", label="Two levels"),
                               Line2D([], [], color="black", label="Five levels")], fontsize=8, loc="lower left")
    fig.suptitle("Cloud occupations and black-hole spin\nFigure 5-style baseline · current Axion_SR", fontsize=11)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        dest = args.figure_dir / f"figure5_style.{ext}"
        fig.savefig(dest, dpi=200)
        print(dest)
    plt.close(fig)


if __name__ == "__main__":
    main()
