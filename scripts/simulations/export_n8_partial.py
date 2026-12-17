"""Export the accepted n=8 fa=1e10 trajectory from its own checkpoint.

Reintegrates the short initial interval before the checkpoint begins, then
uses the stored accepted states and original solver dense polynomials.
No continuation, interpolation fitted to old samples, or averaging is used.
The ordinary archive is explicitly marked partial for later analysis.
"""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import time

import numpy as np
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.rates import ParamCalculator
from pbh_sr.evolution.comparison_gw_quadrature import use_compressed_gw_quadrature
from pbh_sr.evolution.n8_numerics_precise import PhysicalDenseOutput
from pbh_sr.evolution.run_self_interaction_comparison import DEFAULT_OUTPUT, add_comparison_selectors, comparison_prefix
from pbh_sr.storage.run_storage import artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    add_comparison_selectors(parser)
    args = parser.parse_args()
    prefix = comparison_prefix(args.results, "fa10", alpha=args.alpha, mass_solar=args.mass_solar,
                               spin=args.spin, max_n=8, target_years=args.target_years, curvature_211=not args.flat_211)
    checkpoint = artifact(prefix, "integration_checkpoint.pkl")
    legacy = args.results / "fa10" / "integration_checkpoint.pkl"
    if not checkpoint.exists() and legacy.is_file():
        checkpoint = legacy
    with checkpoint.open("rb") as handle:
        saved = pickle.load(handle)
    tag = json.loads(saved["tag"])
    if tag.get("curvature_211", False) != (not args.flat_211):
        raise ValueError("Checkpoint uses a different 211 annihilation model")
    source_hash = hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest()
    if tag["source_sha256"] != source_hash or tag["case"] != "fa10" or tag["nmax"] != 8:
        raise ValueError("Checkpoint source or parameters do not match this exporter")
    prefix = comparison_prefix(args.results, "fa10", alpha=tag["alpha"], mass_solar=tag["mass"],
                               spin=tag["spin"], max_n=8, target_years=tag["end"], curvature_211=not args.flat_211)
    if artifact(prefix, "evolution.npz").exists():
        raise FileExistsError("A completed archive already exists for this run")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pieces = saved["pieces"]
    count = len(saved["state"])-2
    times = np.concatenate([origin+part.t for origin,part,_,_ in pieces])
    states = np.concatenate([ref[:,None]+scale[:,None]*part.y for _,part,ref,scale in pieces], axis=1)
    keep = np.r_[np.diff(times)>0, True]
    times, states = times[keep], states[:,keep]
    if not np.all(np.isfinite(states)) or not np.all(np.diff(times)>0):
        raise ValueError("Invalid checkpoint trajectory")
    original = sim.solve_ivp
    prefix_difference = []

    def accepted_checkpoint(fun, interval, initial, **options):
        if interval[1] <= saved["interval"][0]:
            return original(fun, interval, initial, **options)
        if interval != tuple(saved["interval"]):
            raise ValueError("The requested long interval differs from the checkpoint")
        np.testing.assert_allclose(initial, states[:,0], rtol=5e-10, atol=1e-12)
        prefix_difference.append(float(np.max(np.abs(initial-states[:,0]))))
        result = type(pieces[-1][1])(pieces[-1][1])
        result.t, result.y = times.copy(), states.copy()
        result.sol = PhysicalDenseOutput(pieces)
        result.status, result.success = 0, True
        result.message = "Returned accepted trajectory at the user-selected partial checkpoint"
        for key in ("nfev","njev","nlu"):
            result[key] = sum(part[key] for _,part,_,_ in pieces)
        event_count = len(options["events"]) if isinstance(options["events"],(tuple,list)) else 1
        result.t_events = [np.concatenate([origin+part.t_events[i] for origin,part,_,_ in pieces]) for i in range(event_count)]
        result.y_events = []
        for i in range(event_count):
            found = [ref[None,:]+scale[None,:]*part.y_events[i] for _,part,ref,scale in pieces if len(part.y_events[i])]
            result.y_events.append(np.concatenate(found,axis=0) if found else np.empty((0,count+2)))
        return result

    unit = tag["mass"]*sim.M_SUN_PLANCK*sim.T_PL_S/(tag["alpha"]*sim.YEAR_S)
    started = time.monotonic()
    sim.solve_ivp = accepted_checkpoint
    try:
        with use_compressed_gw_quadrature(ParamCalculator):
            result = sim.run_dimensionless(
                a_star_0=tag["spin"], alpha_0=tag["alpha"], max_n=8,
                M_BH_solar=tag["mass"], initial_axions=1,
                tau_end=tag["end"]/unit, fa_GeV=1e10,
                curvature_211=not args.flat_211,
                transition_model=tag.get("transition_model", "legacy"),
                include_absorption=True, include_truncation_levels=True,
                solver_method="BDF", rate_bounds="julia", samples_per_decade=200,
                max_log10_change=.05, max_spin_change=1e-3, early_step_efolds=.25)
    finally:
        sim.solve_ivp = original
    result.termination_reason = "partial: user-selected checkpoint after unresolved rapid population bursts"
    archive = artifact(prefix, "evolution_partial.npz")
    sim.save_dimensionless(result, archive)
    roundtrip = sim.load_dimensionless(archive)
    np.testing.assert_array_equal(result.tau,roundtrip.tau)
    np.testing.assert_array_equal(result.ln_eps_all,roundtrip.ln_eps_all)
    settings = {
        "case":"fa10", "fa_GeV":1e10, "run_status":"partial",
        "self_interactions_enabled":True, "mass_solar":tag["mass"],
        "alpha_0":tag["alpha"], "initial_spin":tag["spin"], "max_n":8,
        "levels":result.LEVELS, "include_truncation_levels":True,
        "initial_axions_per_level":1, "epsilon_seed":result.epsilon_seed,
        "include_absorption":True, "include_GW_losses":True,
        "requested_end_years":tag["end"], "actual_end_years":float(result.tau[-1]*unit),
        "termination_reason":result.termination_reason,
        "archive_filename":archive.name,
        "channels":list(map(str,result.si_channel_labels)),
        "GW_annihilation_levels":[s for s in result.LEVELS if result.ann_available[s[:2]]],
        "GW_annihilation_unavailable_levels":[s for s in result.LEVELS if not result.ann_available[s[:2]]],
        "curvature_211":result.curvature_211,
        "GW_transition_pairs":result.tr_pairs_idx, "transition_model":result.transition_model,
        "accepted_steps":result.solver_accepted_steps,
        "rhs_evaluations":result.solver_function_evaluations,
        "saved_samples":len(result.tau), "samples_per_decade":200,
        "max_log10_change":.05, "max_spin_change":1e-3,
        "final_spin":float(result.astar[-1]), "final_mass_ratio":float(result.Mtil[-1]),
        "peak_epsilon":dict(zip(map(sim._state_label,result.LEVELS),map(float,result.eps_all.max(axis=1)))),
        "solver":"BDF; accepted checkpoint with adaptive affine scaling and precise SR margins",
        "late_intervals":saved["records"],
        "prefix_endpoint_max_absolute_difference":prefix_difference[0],
        "source":"Own checkpoint: accepted states and original solver dense polynomials, plus reintegrated initial interval",
        "averaged":False, "extrapolated_in_time":False,
        "simulation_source":str(Path(sim.__file__).resolve()),
        "simulation_sha256":source_hash,
        "archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
        "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "export_seconds":time.monotonic()-started,
    }
    artifact(prefix, "run_settings.json").write_text(json.dumps(settings,indent=2)+"\n")
    print(json.dumps({k:settings[k] for k in ("run_status","actual_end_years","requested_end_years","saved_samples","final_spin","termination_reason")}),flush=True)


if __name__ == "__main__":
    main()
