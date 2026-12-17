"""Run four self-interaction cases, including the previous 544 closure mode.

From the repository root:
    python3 scripts/simulations/run_self_interaction_comparison.py
    python3 scripts/simulations/plot_self_interaction_comparison.py

Each case is integrated afresh; existing output requires --overwrite.
The underlying evolution equations in self_interacting_superradiance.py
are used without modification. GW losses and signed absorption stay on.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.comparison_numerics import comparison_integrator
from pbh_sr.storage.run_storage import DATA_ROOT, artifact, number, run_prefix


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = DATA_ROOT
CASES = {"off": np.inf, "fa18": 1e18, "fa16": 1e16, "fa10": 1e10}


def comparison_prefix(root, case, *, alpha, mass_solar, spin, max_n, target_years, curvature_211=True):
    return run_prefix(root, alpha=alpha, mass_solar=mass_solar, spin=spin, max_n=max_n,
                      fa_gev=CASES[case], tag=f"comparison_end{number(target_years)}yr"
                      + ("_curv211" if curvature_211 else ""))


def add_comparison_selectors(parser):
    parser.add_argument("--flat-211", action="store_true", help="Select archived flat-space 211 runs")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--spin", type=float, default=0.69)
    parser.add_argument("--mass-solar", type=float, default=1e-6)
    parser.add_argument("--target-years", type=float, default=1e15,
                        help="Requested integration duration of the saved runs")


def run_case(case, args):
    prefix = comparison_prefix(args.outdir, case, alpha=args.alpha, mass_solar=args.mass_solar,
                               spin=args.spin, max_n=3, target_years=args.end_years, curvature_211=not args.flat_211)
    archive = artifact(prefix, "evolution.npz")
    if archive.exists() and not args.overwrite:
        raise FileExistsError(f"{archive} already exists; use another --outdir or --overwrite")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    conversion = args.mass_solar * sim.M_SUN_PLANCK * sim.T_PL_S / (args.alpha * sim.YEAR_S)
    started = time.monotonic()
    with comparison_integrator(sim, late_tau=args.late_tau,
                              late_rtol=args.late_rtol, late_atol=args.late_atol,
                              alpha_0=args.alpha, initial_spin=args.spin) as balance_records:
        result = sim.run_dimensionless(
            a_star_0=args.spin, alpha_0=args.alpha, max_n=3,
            M_BH_solar=args.mass_solar, initial_axions=1,
            tau_end=args.end_years / conversion, fa_GeV=CASES[case],
            include_absorption=True, include_truncation_levels=True,
            transition_model=args.transition_model, curvature_211=not args.flat_211,
            solver_method=args.solver, rate_bounds="julia",
            samples_per_decade=200, max_log10_change=0.05,
            max_spin_change=1e-3, early_step_efolds=0.25,
        )
    if result is None:
        raise RuntimeError("No initially superradiant levels")
    expected = [(2, 1, 1), (3, 1, 1), (3, 2, 2), (5, 4, 4)]
    if result.LEVELS != expected:
        raise RuntimeError(f"Unexpected basis: {result.LEVELS}")
    if not np.allclose(result.eps_all[:, 0] / result.epsilon_seed, 1, rtol=1e-12):
        raise RuntimeError("Inconsistent initial occupations")
    if not np.all(np.isfinite(result.ln_eps_all)) or not np.all(np.diff(result.tau) > 0):
        raise RuntimeError("Invalid saved trajectory")
    sim.save_dimensionless(result, archive)
    settings = {
        "case": case, "archive_filename": archive.name, "fa_GeV": None if case == "off" else CASES[case],
        "self_interactions_enabled": case != "off",
        "mass_solar": args.mass_solar, "alpha_0": args.alpha,
        "initial_spin": args.spin, "max_n": 3,
        "levels": result.LEVELS, "displayed_levels": expected, "include_truncation_levels": True,
        "initial_axions_per_level": 1, "epsilon_seed": result.epsilon_seed,
        "occupation_normalization": "epsilon_i=N_i/(G*M_initial**2), hbar=c=1",
        "include_absorption": True, "include_GW_losses": True,
        "GW_transition_pairs": result.tr_pairs_idx,
        "solver": args.solver, "rtol": 1e-9, "atol": 1e-12,
        "late_tau": args.late_tau, "late_rtol": args.late_rtol, "late_atol": args.late_atol,
        "late_coordinate_scaling": "affine state scaling and local time; same RHS/Jacobian",
        "late_intervals": balance_records,
        "numerics_sha256": hashlib.sha256((HERE / "comparison_numerics.py").read_bytes()).hexdigest(),
        "requested_end_years": args.end_years,
        "actual_end_years": float(result.tau[-1] * conversion),
        "termination_reason": result.termination_reason,
        "channels": list(map(str, result.si_channel_labels)),
        "accepted_steps": result.solver_accepted_steps,
        "rhs_evaluations": result.solver_function_evaluations,
        "saved_samples": len(result.tau),
        "samples_per_decade": result.output_samples_per_decade,
        "max_log10_change": result.output_max_log10_change,
        "max_spin_change": result.output_max_spin_change,
        "final_spin": float(result.astar[-1]),
        "final_mass_ratio": float(result.Mtil[-1]),
        "peak_epsilon": dict(zip(("211", "311", "322", "544"), map(float, result.eps_all.max(axis=1)))),
        "elapsed_seconds": time.monotonic() - started,
        "transition_model": result.transition_model,
        "spectrum_order": result.spectrum_order,
        "curvature_211": result.curvature_211,
        "one_axion_epsilon": result.one_axion_epsilon,
        "bose_enhancement": bool(result.one_axion_epsilon),
        "model": "hydrogenic SR; tabulated quartic SI from Rates.zip; inherited GW strain conventions",
        "rate_bounds": result.rate_bounds, "SI_radial_table_reference_spin": 0.95,
        "simulation_source": str(Path(sim.__file__).resolve()),
        "simulation_sha256": hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    artifact(prefix, "run_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps({k: settings[k] for k in ("case", "actual_end_years", "termination_reason", "saved_samples", "final_spin")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-211", action="store_true", help="Use the previous flat-space 211 annihilation rate")
    parser.add_argument("--transition-model", choices=sim.MODELS, default="multipole")
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--spin", type=float, default=0.69)
    parser.add_argument("--mass-solar", type=float, default=1e-6)
    parser.add_argument("--end-years", type=float, default=1e15)
    parser.add_argument("--solver", choices=["BDF", "Radau"], default="BDF")
    parser.add_argument("--late-tau", type=float, default=1e25)
    parser.add_argument("--late-rtol", type=float, default=1e-7)
    parser.add_argument("--late-atol", type=float, default=1e-10)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for name in ("alpha", "mass_solar", "end_years", "late_tau", "late_rtol", "late_atol"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    for case in CASES if args.case == "all" else [args.case]:
        run_case(case, args)


if __name__ == "__main__":
    main()
