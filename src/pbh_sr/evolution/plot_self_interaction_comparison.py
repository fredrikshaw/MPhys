"""Plot saved four-case runs: normalized occupation versus physical years.

The figure has four occupation panels, each with a small spin strip above.
Every occupation panel uses identical x/y limits, and every spin strip uses
identical x/y limits. No simulations are run by this plotting script.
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
from pbh_sr.evolution.run_self_interaction_comparison import (
    CASES, DEFAULT_OUTPUT, add_comparison_selectors, comparison_prefix,
)
from pbh_sr.storage.run_storage import artifact, number


PANEL_LABELS = [r"$f_a=\infty$", r"$f_a=10^{18}\,\mathrm{GeV}$",
                r"$f_a=10^{16}\,\mathrm{GeV}$", r"$f_a=10^{10}\,\mathrm{GeV}$"]
# Distinct colours and line patterns remain fixed in every panel.
STYLES = {"211": ("#1764b1", "-"), "311": ("#c97a19", "-."),
          "322": ("#c62828", "--"), "544": ("#8e63c7", ":")}


def comparison_archive(root, case, *, flat_211=False, **parameters):
    corrected = not flat_211
    prefix = comparison_prefix(root, case, curvature_211=corrected, **parameters)
    settings_path = artifact(prefix, "run_settings.json")
    if corrected and not settings_path.is_file():
        # Older suites predate the explicit 211 flag. Never reinterpret their rates.
        corrected = False
        prefix = comparison_prefix(root, case, curvature_211=False, **parameters)
        settings_path = artifact(prefix, "run_settings.json")
    default_archive = artifact(prefix, "evolution.npz")
    legacy_settings = root / case / "run_settings.json"
    if not settings_path.exists() and legacy_settings.is_file():
        settings_path = legacy_settings
        default_archive = legacy_settings.parent / "evolution.npz"
    settings = json.loads(settings_path.read_text())
    if settings.setdefault("curvature_211", False) != corrected:
        raise ValueError(f"Unexpected 211 annihilation model in {settings_path}")
    archive = settings_path.parent / settings.get("archive_filename", default_archive.name)
    return settings, archive


def figure_prefix(root, name, settings):
    # The four coupling cases share one figure. Give the group its own name.
    directory = DEFAULT_OUTPUT.parent / "figures" if root.resolve() == DEFAULT_OUTPUT.resolve() else root / "figures"
    directory.mkdir(parents=True, exist_ok=True)

    return directory / (f"{name}_fixed_fa_inf_1e18_1e16_1e10GeV_alpha{number(settings['alpha_0'])}_"
                        f"M{number(settings['mass_solar'])}Msun_spin{number(settings['initial_spin'])}_"
                        f"n{settings['max_n']}_end{number(settings['requested_end_years'])}yr"
                        + ("_curv211" if settings.get("curvature_211", False) else ""))


def load_cases(directory, *, alpha=0.1, mass_solar=1e-6, spin=0.69, target_years=1e15, flat_211=False):
    runs = []
    for case in CASES:
        settings, archive = comparison_archive(directory, case, alpha=alpha, mass_solar=mass_solar,
                                               spin=spin, max_n=3, target_years=target_years, flat_211=flat_211)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != settings["archive_sha256"]:
            raise ValueError(f"Archive changed since integration: {archive}")
        result = sim.load_dimensionless(archive)
        if result.curvature_211 != settings["curvature_211"]:
            raise ValueError(f"Saved 211 annihilation model disagrees with settings in {archive}")
        if settings.setdefault("transition_model", "legacy") != result.transition_model:
            raise ValueError(f"Saved transition model disagrees with settings in {archive}")
        years = result.tau * settings["mass_solar"] * sim.M_SUN_PLANCK * sim.T_PL_S / (result.alpha_0 * sim.YEAR_S)
        physical = sim.to_physical(result, settings["mass_solar"])
        if not np.allclose(years, physical.t_yr, rtol=1e-12, atol=0):
            raise ValueError("Time conversion mismatch")
        runs.append((result, settings, years, sim.automatic_plot_start_years(physical)))
    common_keys = ["mass_solar", "alpha_0", "initial_spin", "max_n", "levels",
                   "include_truncation_levels", "initial_axions_per_level", "epsilon_seed",
                   "include_absorption", "include_GW_losses", "transition_model", "curvature_211", "requested_end_years", "simulation_sha256",
                   "numerics_sha256", "late_tau", "late_rtol", "late_atol"]
    for key in common_keys:
        if any(r[1][key] != runs[0][1][key] for r in runs[1:]):
            raise ValueError(f"Comparison has inconsistent {key}")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start-years", type=float, help="Default: earliest automatic start across all four runs")
    parser.add_argument("--end-years", type=float, help="Display endpoint; default: requested integration endpoint")
    add_comparison_selectors(parser)
    args = parser.parse_args()
    runs = load_cases(args.results, alpha=args.alpha, mass_solar=args.mass_solar, spin=args.spin,
                      target_years=args.target_years, flat_211=args.flat_211)
    start = args.start_years if args.start_years is not None else min(r[3] for r in runs)
    end = args.end_years if args.end_years is not None else runs[0][1]["requested_end_years"]
    if not np.isfinite(start) or not np.isfinite(end) or not 0 < start < end:
        parser.error("Require 0 < start-years < end-years")
    seed = runs[0][0].epsilon_seed
    ymin = 10.0 ** np.floor(np.log10(seed))
    ymax = 1.0
    plt.rcParams.update({"font.family": "serif", "font.size": 11,
                         "mathtext.fontset": "stix", "text.usetex": False,
                         "axes.linewidth": 0.9, "savefig.dpi": 220})
    fig = plt.figure(figsize=(12.0, 9.0))
    outer = fig.add_gridspec(2, 2, left=0.09, right=0.98, bottom=0.085,
                            top=0.985, hspace=0.28, wspace=0.22)
    occupation_axes, spin_axes = [], []
    # Equal gaps in log time avoid a crowded extra tick beside the left edge.
    xticks = np.power(10.0, np.linspace(np.log10(start), np.log10(end), 7))
    bottom_decade = int(np.floor(np.log10(seed)))
    tick_step = max(1, int(np.ceil(abs(bottom_decade) / 4)))
    yticks = np.power(10.0, np.unique(np.r_[bottom_decade, np.arange(-tick_step * 3, 1, tick_step)]))
    for index, (result, settings, years, _) in enumerate(runs):
        inner = outer[index // 2, index % 2].subgridspec(2, 1, height_ratios=[1, 4], hspace=0.055)
        spin_ax = fig.add_subplot(inner[0], sharex=spin_axes[0] if spin_axes else None,
                                 sharey=spin_axes[0] if spin_axes else None)
        ax = fig.add_subplot(inner[1], sharex=spin_ax,
                             sharey=occupation_axes[0] if occupation_axes else None)
        spin_axes.append(spin_ax)
        occupation_axes.append(ax)
        positive = years > 0
        spin_ax.plot(years[positive], result.astar[positive], color="black", lw=1.2)
        spin_ax.axhline(result.astar[-1], color="0.35", ls=":", lw=0.8)
        spin_ax.text(0.98, 0.92, rf"$\tilde{{a}}_f={result.astar[-1]:.3f}$",
                     ha="right", va="top", transform=spin_ax.transAxes, fontsize=10,
                     bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.8})
        spin_ax.set_ylim(-0.025, 0.75)
        spin_ax.set_yticks([0, 0.35, 0.69])
        spin_ax.set_ylabel(r"$\tilde{a}$", fontsize=12)
        spin_ax.tick_params(axis="x", which="both", labelbottom=False)
        for k, (n, l, m) in enumerate(result.LEVELS):
            color, line = STYLES[f"{n}{l}{m}"]
            ax.plot(years[positive], result.eps_all[k, positive], color=color,
                    ls=line, lw=1.6, label=rf"$\epsilon_{{{n}{l}{m}}}$")
        ax.text(0.72, 0.59, PANEL_LABELS[index], transform=ax.transAxes,
                ha="center", va="center", fontsize=13, linespacing=1.5)
        if index == 0:
            for label_index, (label, (color, _)) in enumerate(STYLES.items()):
                ax.text(0.67, 0.44-0.09*label_index, rf"$\epsilon_{{{label}}}$",
                        color=color, transform=ax.transAxes, fontsize=14,
                        ha="left", va="center")
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_ylabel(r"$\epsilon_i=N_i/(G M_0^2)$", fontsize=13)
        ax.set_xlabel(r"$t\;[\mathrm{yr}]$", fontsize=12)
        for axis in (spin_ax, ax):
            axis.set_xscale("log")
            axis.set_xlim(start, end)
            axis.xaxis.set_major_locator(FixedLocator(xticks))
            axis.xaxis.set_major_formatter(LogFormatterMathtext())
            axis.grid(True, which="major", color="0.86", ls="--", lw=0.6)
            axis.tick_params(labelsize=10)
        # Flag a physical-model stop rather than inventing later evolution.
        if result.termination_reason != "completed":
            ax.axvline(years[-1], color="0.3", lw=0.8, ls=":")
            ax.text(0.98, 0.08, "Stopped at bosenova threshold", transform=ax.transAxes,
                    ha="right", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none"})
    output = figure_prefix(args.results, "occupation_comparison", runs[0][1])
    for extension in ("png", "pdf"):
        fig.savefig(output.parent / f"{output.name}.{extension}")
    validation = {
        "x_limits_years": [start, end], "epsilon_limits": [ymin, ymax],
        "spin_limits": [-0.025, 0.75],
        "all_occupation_axes_identical": all(ax.get_xlim() == occupation_axes[0].get_xlim() and ax.get_ylim() == occupation_axes[0].get_ylim() for ax in occupation_axes),
        "all_spin_axes_identical": all(ax.get_xlim() == spin_axes[0].get_xlim() and ax.get_ylim() == spin_axes[0].get_ylim() for ax in spin_axes),
        "occupation_curves_per_panel": [len(ax.lines) for ax in occupation_axes],
        "plotted_levels": list(STYLES),
        "formatting": {"overall_title": None, "panel_labels": "inside occupation panels",
                       "state_labels": "coloured epsilon subscripts inside first panel only",
                       "spin_symbol": r"\tilde{a}"},
        "cases": [{"case": s["case"], "termination_reason": d.termination_reason,
                   "end_years": float(t[-1]), "saved_samples": len(t),
                   "initial_axions_per_level": float(d.eps_all[0, 0] * (s["mass_solar"] * sim.M_SUN_PLANCK)**2),
                   "final_spin": float(d.astar[-1])} for d, s, t, _ in runs],
    }
    artifact(output, "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))
    plt.close(fig)


if __name__ == "__main__":
    main()
