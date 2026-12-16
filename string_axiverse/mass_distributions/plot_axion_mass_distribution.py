#!/usr/bin/env python3
"""Compare axion Compton wavelengths and a lognormal PBH gravitational radius.

The CSV is a representative trace of the dark, high-h11 curves, not the
authors' simulation data. Density is per logarithmic mass interval, not
cosmological dark-matter density. The original vertical scale is preserved.
The ordinary Compton wavelength is lambda_C = h/(m_a*c) = hc/(m_a*c^2).
Therefore log10(lambda_C/metre) = log10(hc/[eV metre]) - log10(m_a*c^2/eV).
The absolute logarithmic Jacobian is one: the density per dex is unchanged.
This uses h, not hbar (which would give the reduced Compton wavelength).

The default PBH input has central/median mass Mc=1e-6 solar masses and
widths sigma=0.1, 0.5 and 1 in log10(M), not ln(M). Its gravitational radius is rg=GM/c^2,
not the Schwarzschild radius 2GM/c^2. Since rg is proportional to M,
the density per log10 radius is Gaussian with the same width as log10 mass.
Both raw densities share the fixed axion vertical range 0 to 0.08 per dex.
The PBH peak may extend above the plot window; only drawing is clipped,
and its numerical density is neither capped nor rescaled.
The PBH PDF has unit area; it is not a dark-matter abundance constraint.

Red shading reproduces the three approximate axion BHSR mass bands drawn
in Mehta et al. (2021), Figure 4, converted to ordinary Compton wavelength.
These mass-only bands assume sufficiently weak self-interactions (see the
paper's sections 3.2-3.3); they are not exclusions for PBHs at the same rg.
Endpoints were read from the figure, not obtained from a new likelihood
calculation. No confidence level is assigned to these graphical bands.

Run massdist-plot --no-show from an installed checkout.
Use --no-pbh for the axion-only length plot; --axis mass for the original view.
Use --pbh-sigma-dex 0.1 0.5 1 and --pbh-mass-solar to change the PBH curves.
Use --no-bhsr to hide the source-paper exclusion bands.
Dependencies: numpy, scipy, matplotlib.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt

# Matplotlib bundles the genuine Computer Modern fonts; no external TeX is required.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 13,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "axion_mass_distribution_approximation.csv"
if __package__:
    from . import OUTPUT_DIR
else:
    OUTPUT_DIR = HERE

PLANCK_CONSTANT_J_S = 6.62607015e-34
LIGHT_SPEED_M_S = 299792458.0
EV_JOULES = 1.602176634e-19
HC_EV_METRES = PLANCK_CONSTANT_J_S * LIGHT_SPEED_M_S / EV_JOULES
LOG10_HC_EV_METRES = np.log10(HC_EV_METRES)
NOMINAL_GM_SUN_M3_S2 = 1.3271244e20  # IAU 2015 Resolution B3.
DEFAULT_PBH_MASS_SOLAR = 1e-6        # Median and mode in logarithmic mass.
DEFAULT_PBH_SIGMA_DEX = 0.5          # Standard deviation of log10(M/Mc).
DEFAULT_PBH_WIDTHS_DEX = (0.1, 0.5, 1.0)
BHSR_SOURCE = "https://arxiv.org/pdf/2103.06812"
# Approximate graphical endpoints of the red bands in Figure 4 (bottom).
# These are not the individual-BH 68% intervals listed in Table 1.
BHSR_MASS_BANDS_EV = (
    ("Stellar BHs", 7e-14, 2e-11),
    ("Supermassive BHs", 7e-20, 1e-16),
    ("M87*", 2.9e-21, 4.6e-21),
)


def axion_mass_density(log10_mass_ev):
    """Representative density per dex; return NaN outside the traced range.

    Input is log10(m_a/eV), using the natural-unit mass convention of the
    paper. No normalisation or extrapolation is imposed on the clipped tails.
    """
    x, density = np.loadtxt(DATA_FILE, delimiter=",", unpack=True)
    return PchipInterpolator(x, density, extrapolate=False)(log10_mass_ev)


def log10_compton_metres(log10_mass_ev):
    """Ordinary Compton wavelength in log10 metres, from log10 rest energy/eV."""
    return LOG10_HC_EV_METRES - np.asarray(log10_mass_ev)


def axion_compton_density(log10_length_m):
    """Density per log10 wavelength; the absolute change-of-variable Jacobian is 1."""
    mass, density = np.loadtxt(DATA_FILE, delimiter=",", unpack=True)
    length = log10_compton_metres(mass)[::-1]
    return PchipInterpolator(length, density[::-1], extrapolate=False)(log10_length_m)


def gravitational_radius_metres(mass_solar):
    """Return rg=GM/c^2 using the nominal solar gravitational parameter."""
    mass = np.asarray(mass_solar, dtype=float)
    if not np.all(np.isfinite(mass)) or np.any(mass <= 0):
        raise ValueError("PBH mass must be finite and positive.")
    return NOMINAL_GM_SUN_M3_S2 * mass / LIGHT_SPEED_M_S**2


def pbh_log_radius_density(log10_radius_m, central_mass_solar=DEFAULT_PBH_MASS_SOLAR,
                           sigma_dex=DEFAULT_PBH_SIGMA_DEX):
    """Unit-area density per dex of rg for a lognormal PBH mass distribution.

    central_mass_solar is the median mass and peak of dP/dlog10(M), not
    the arithmetic mean or the peak of dP/dM. No abundance factor is used.
    """
    if not np.isfinite(sigma_dex) or sigma_dex <= 0:
        raise ValueError("PBH sigma in dex must be finite and positive.")
    centre = np.log10(gravitational_radius_metres(central_mass_solar))
    z = (np.asarray(log10_radius_m, dtype=float) - centre) / sigma_dex
    return np.exp(-0.5 * z**2) / (sigma_dex * np.sqrt(2 * np.pi))


def bhsr_intervals(axis="compton"):
    """Ordered plot intervals; increasing mass means decreasing Compton length."""
    result = []
    for label, lower_mass, upper_mass in BHSR_MASS_BANDS_EV:
        interval = np.log10([lower_mass, upper_mass])
        if axis == "compton":
            interval = log10_compton_metres(interval)[::-1]
        elif axis != "mass":
            raise ValueError("axis must be 'compton' or 'mass'")
        result.append((label, float(interval[0]), float(interval[1])))
    return result


def make_plot(axis="compton", include_pbh=True, pbh_mass_solar=DEFAULT_PBH_MASS_SOLAR,
              pbh_sigma_dex=DEFAULT_PBH_WIDTHS_DEX, include_bhsr=True):
    anchors, _ = np.loadtxt(DATA_FILE, delimiter=",", unpack=True)
    x = np.linspace(anchors[0], anchors[-1], 1800)
    density = axion_mass_density(x)
    if axis == "compton":
        x = log10_compton_metres(x)[::-1]
        density = density[::-1]
        h0_cutoff, planck_cutoff = log10_compton_metres(anchors[[0, -1]])
        limits = tuple(log10_compton_metres(np.array([30.0, -35.0])))
        xlabel = r"$\log_{10}(L/\mathrm{m})$"
        ylabel = r"Density per logarithmic wavelength interval [dex$^{-1}$]"
        title = "Axion distribution in Compton wavelength"
        h0_label = r"$\lambda_C(H_0)$"
        planck_label = r"$\lambda_C(M_{\rm Pl})$"
        ticks = np.arange(-30, 21, 10)
    elif axis == "mass":
        h0_cutoff, planck_cutoff = anchors[[0, -1]]
        limits = (-35, 30)
        xlabel = r"$\log_{10}(m_a/\mathrm{eV})$"
        ylabel = r"Density per logarithmic mass interval [dex$^{-1}$]"
        title = "Approximate axion mass distribution"
        h0_label, planck_label = r"$H_0$ (source cutoff)", r"$M_{\rm Pl}$ (source cutoff)"
        ticks = np.arange(-30, 31, 10)
    else:
        raise ValueError("axis must be 'compton' or 'mass'")
    include_pbh = include_pbh and axis == "compton"
    if include_pbh:
        xlabel = r"$\log_{10}(L/\mathrm{m})$"
        ylabel = r"Density per logarithmic length interval [dex$^{-1}$]"
        title = "Axion Compton wavelength and PBH gravitational radius"
    fig, ax = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    ax.set_facecolor("white")
    ax.grid(color="#e6e6e6", linewidth=0.7)
    ax.set_axisbelow(True)
    if include_bhsr:
        for name, low, high in bhsr_intervals(axis):
            ax.axvspan(low, high, facecolor="#e85d66", alpha=0.23,
                       linewidth=0, zorder=0.5)
            # Keep the narrow M87 feature visible without widening the interval.
            if name == "M87*":
                ax.axvline(0.5 * (low + high), color="#bc4051", alpha=0.6, linewidth=0.6, zorder=0.6)
            ax.text(0.5 * (low + high), 0.033, name, rotation=90,
                    ha="center", va="bottom", fontsize=10.5, color="#9b3544", zorder=3)
    ax.fill_between(x, 0, density, color="#3d2b61", alpha=0.08)
    ax.plot(x, density, color="#281b42", linewidth=2.3,
            label="Axion approximation" if include_pbh else r"Representative high-$h^{1,1}$ shape")
    ax.axvline(h0_cutoff, color="#d18a00", linestyle="--", linewidth=1.2)
    ax.axvline(planck_cutoff, color="#b95860", linestyle="--", linewidth=1.2)
    for cutoff, label, colour in ((h0_cutoff, h0_label, "#a96f00"),
                                  (planck_cutoff, planck_label, "#a4434d")):
        left_side = cutoff < 0.5 * sum(limits)
        ax.annotate(label, xy=(cutoff, 0.045),
                    xytext=(5 if left_side else -5, 0), textcoords="offset points",
                    rotation=90, ha="left" if left_side else "right", va="center",
                    color=colour, fontsize=12)
    ax.set(xlim=limits, ylim=(0, 0.08), xlabel=xlabel, ylabel=ylabel)
    ax.set_xticks(ticks)
    ax.set_yticks(np.arange(0, 0.081, 0.02))
    handles, labels = ax.get_legend_handles_labels()
    if include_pbh:
        centre_radius = float(gravitational_radius_metres(pbh_mass_solar))
        centre = np.log10(centre_radius)
        mass_exponent = int(np.floor(np.log10(pbh_mass_solar)))
        mass_coefficient = pbh_mass_solar / 10.0**mass_exponent
        mass_label = rf"10^{{{mass_exponent}}}" if np.isclose(mass_coefficient, 1) else rf"{mass_coefficient:g}\times10^{{{mass_exponent}}}"
        styles = (("#19766b", "-"), ("#2c78b6", "-"), ("#b56c16", "-"))
        for i, width in enumerate(np.atleast_1d(pbh_sigma_dex)):
            # Each curve gets its own fine grid, including the exact centre.
            radius_grid = np.linspace(centre - 7 * width, centre + 7 * width, 1401)
            pbh_density = pbh_log_radius_density(radius_grid, pbh_mass_solar, width)
            colour, linestyle = styles[i % len(styles)]
            pbh_line, = ax.plot(radius_grid, pbh_density, color=colour, linestyle=linestyle,
                               linewidth=1.9, clip_on=True,
                               label=rf"PBH: $M_c={mass_label}M_\odot$, $\sigma_{{\log_{{10}}M}}={width:g}$")
            ax.fill_between(radius_grid, 0, pbh_density, color=colour, alpha=0.05, clip_on=True)
            handles.append(pbh_line)
            labels.append(pbh_line.get_label())
    ax.legend(handles, labels, loc="upper left", fontsize=10.5, frameon=True, facecolor="white", framealpha=0.95)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "figures")
    parser.add_argument("--axis", choices=("compton", "mass"), default="compton")
    parser.add_argument("--no-pbh", action="store_true", help="Show the axion distribution alone.")
    parser.add_argument("--pbh-mass-solar", type=float, default=DEFAULT_PBH_MASS_SOLAR)
    parser.add_argument("--pbh-sigma-dex", nargs="+", type=float, default=list(DEFAULT_PBH_WIDTHS_DEX),
                        help="One or more widths in log10 mass; default: 0.1 0.5 1.")
    parser.add_argument("--no-bhsr", action="store_true", help="Hide the BHSR mass bands from Figure 4.")
    args = parser.parse_args()
    try:
        for width in args.pbh_sigma_dex:
            pbh_log_radius_density(0, args.pbh_mass_solar, width)
    except ValueError as exc:
        parser.error(str(exc))
    if args.no_show:
        plt.switch_backend("Agg")
    include_pbh = not args.no_pbh and args.axis == "compton"
    fig = make_plot(args.axis, include_pbh, args.pbh_mass_solar, args.pbh_sigma_dex,
                    include_bhsr=not args.no_bhsr)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "axion_compton_wavelength_distribution_fig4_bottom" if args.axis == "compton" else "axion_mass_distribution_fig4_bottom"
    if include_pbh:
        stem = "axion_pbh_length_distributions"
    for extension in ("png", "pdf"):
        path = args.output_dir / f"{stem}.{extension}"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        print(path)
    if include_pbh:
        centre_radius = float(gravitational_radius_metres(args.pbh_mass_solar))
        centre = np.log10(centre_radius)
        # Union of the individual grids preserves resolution for all widths.
        grid = np.unique(np.concatenate([
            np.linspace(centre - 7 * width, centre + 7 * width, 1401)
            for width in args.pbh_sigma_dex
        ]))
        densities = [pbh_log_radius_density(grid, args.pbh_mass_solar, width)
                     for width in args.pbh_sigma_dex]
        np.savetxt(args.output_dir / "pbh_gravitational_radius_distribution.csv",
                   np.column_stack([grid] + densities), delimiter=",",
                   header="log10_gravitational_radius_metres," + ",".join(
                       f"density_per_dex_sigma_{width:g}" for width in args.pbh_sigma_dex))
        (args.output_dir / f"{stem}_parameters.json").write_text(json.dumps({
            "axion_length": "ordinary Compton wavelength h/(m_a*c)",
            "pbh_length": "gravitational radius G*M/c^2",
            "pbh_mass_central_solar": args.pbh_mass_solar,
            "pbh_central_mass_interpretation": "median mass and peak of density per log10 mass",
            "pbh_sigmas_log10_mass_dex": args.pbh_sigma_dex,
            "pbh_sigmas_ln_mass": [width * float(np.log(10)) for width in args.pbh_sigma_dex],
            "pbh_gravitational_radius_central_metres": centre_radius,
            "pbh_log10_radius_central": float(centre),
            "pbh_normalisation": "unit integral over log10 radius; no dark-matter fraction factor",
            "display": "one shared linear density scale, 0 to 0.08 per dex; PBH drawing clipped at plot boundary, data not capped or rescaled",
            "typography": "Computer Modern (cmr10 text, cm mathematics)",
            "background": "white",
            "font_sizes_pt": {"base": 13, "axis_labels": 14, "ticks": 12, "legend": 10.5, "title": 16},
            "pbh_line_style": "solid",
            "density_axis_limits": [0.0, 0.08],
            "pbh_peak_densities_per_dex": [float(pbh_log_radius_density(centre, args.pbh_mass_solar, width))
                                            for width in args.pbh_sigma_dex],
            "solar_mass_parameter_m3_s2": NOMINAL_GM_SUN_M3_S2,
            "constants_reference": "https://www.iau.org/static/resolutions/IAU2015_English.pdf",
            "bhsr_bands_shown": not args.no_bhsr,
            "bhsr_source": BHSR_SOURCE,
            "bhsr_interpretation": "Approximate graphical axion mass bands from Figure 4; conditional on weak enough self-interactions. Not PBH-radius exclusions and not a new likelihood calculation; no confidence level assigned.",
            "bhsr_bands": [{
                "label": name,
                "mass_min_eV": low,
                "mass_max_eV": high,
                "compton_length_min_m": HC_EV_METRES / high,
                "compton_length_max_m": HC_EV_METRES / low,
            } for name, low, high in BHSR_MASS_BANDS_EV],
        }, indent=2) + "\n")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
