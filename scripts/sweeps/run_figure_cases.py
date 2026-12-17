"""Generate the fixed-coupling archives used by the 1 kpc comparison plots."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import shutil
from pathlib import Path

import numpy as np

from pbh_sr.rates import spectrum, multipoles
from pbh_sr.paths import RUNS_DIR
from pbh_sr.evolution.native_grid import bundle_model, physics, physics_suffix
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.storage.run_storage import artifact, number, run_prefix

MASS, SPIN = 1e-6, 0.69


def input_bundle(folder, alpha):
    manifest = json.loads((folder / "manifest.json").read_text())
    cfg = next((item for item in manifest["alpha_inputs"] if item["alpha"] == alpha), None)
    if cfg is None:
        raise ValueError(f"No bundle for alpha={alpha}. Generate it using rates/native/generate_inputs.py --alphas.")
    bundle = folder / cfg["input_file"]
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != cfg["input_sha256"]:
        raise ValueError(f"Checksum mismatch for {bundle}")
    with bundle.open() as source:
        next(source)
        next(source)
        nlevels, npairs, _, _, lo, hi = next(source).split()
        levels = [tuple(map(int, next(source).split()[:3])) for _ in range(int(nlevels))]
        pairs = [tuple(map(int, next(source).split())) for _ in range(int(npairs))]
        coefficients = np.array([next(source).split() for _ in range(len(levels) + len(pairs))], float)
    if levels != sim._si_level_list(8, True) or pairs != list(map(tuple, manifest["transition_pairs"])):
        raise ValueError(f"Level or transition ordering differs from {bundle}'s manifest")
    return bundle, levels, pairs, coefficients, float(lo), float(hi), physics(manifest), bundle_model(manifest)


def save_case(scratch, status, alpha, fa, end, levels, pairs, coefficients, lo, hi, options, transition_model):
    raw = np.memmap(scratch / "trajectory.bin", dtype=np.float64, mode="r").reshape(-1, len(levels)+3)
    tau, logs, q, spin = raw[:, 0], raw[:, 1:-2].T, raw[:, -2], raw[:, -1]
    unit = MASS * sim.M_SUN_PLANCK * sim.T_PL_S / (alpha * sim.YEAR_S)
    t = tau * unit
    seed = (MASS * sim.M_SUN_PLANCK)**-2
    if len(t) != status["samples"] or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid saved time axis")
    if not np.isclose(t[-1], status["end_years"], rtol=1e-12, atol=0):
        raise ValueError("The trajectory and status report different final times")
    if status["status"] == "complete" and not np.isclose(t[-1], end, rtol=1e-12, atol=0):
        raise ValueError("Incomplete trajectory reported as complete")
    if q.min() < lo or q.max() > hi + 1e-9 or spin.min() < -1e-10 or spin.max() > SPIN + 1e-8:
        raise ValueError("Unphysical black-hole state or GW extrapolation")
    population_limit = np.log((SPIN + seed * sum(m for _, _, m in levels)) / np.asarray(levels)[:, 2])
    for left in range(0, len(raw), 32768):
        block = raw[left:left+32768]
        if not np.isfinite(block).all() or np.any(block[:, 1:-2] > population_limit + 1e-7):
            raise ValueError("Invalid trajectory populations")
    np.testing.assert_allclose(logs[:, 0], np.log(seed), rtol=0, atol=1e-10)

    x = 2*(q-lo)/(hi-lo) - 1
    scale = MASS * sim.M_SUN_PLANCK / sim.KPC_PLANCK
    mu_eV = alpha / (MASS * sim.M_SUN_PLANCK) * sim.HBAR_EV_S / sim.T_PL_S
    log_min = np.log(seed) + np.log1p(-1e-12)
    if physics(status) != options:
        raise RuntimeError("The native binary and rate manifest use different physics")
    result = dict(**options, transition_model=transition_model, LEVELS=levels, t_years=t, tau=tau, ln_eps_all=logs, Mtil=q, astar=spin,
                  alpha=alpha*q, alpha_0=alpha, fa_GeV=fa, mass_solar=MASS, initial_spin=SPIN,
                  mu_eV=mu_eV, epsilon_seed=seed, time_unit_years=unit, distance_kpc=1.,
                  requested_end_years=end, actual_end_years=float(t[-1]), actual_status=status["status"])
    for n in (2,3):
        i = levels.index((n,n-1,n-1))
        state = f"{n}{n-1}{n-1}"
        w = 2*spectrum.energy(n, n-1, alpha*q, options["spectrum_order"])
        rate = np.polynomial.chebyshev.chebval(x, coefficients[i])
        if options["spectrum_order"] == 4:
            rate *= spectrum.energy(n, n-1, alpha*q, 2) / (w/2)
        result[f"h_{state}_1kpc"] = scale * np.exp(logs[i]) * np.sqrt(8*rate/w)
        result[f"f_{state}_Hz"] = w * mu_eV / (2*np.pi*sim.HBAR_EV_S)
        result[f"eligible_{state}"] = logs[i] >= log_min
    i, j = levels.index((6,4,4)), levels.index((5,4,4))
    w = spectrum.gap(6,4,5,4,alpha*q,options["spectrum_order"])
    rate = np.polynomial.chebyshev.chebval(x, coefficients[len(levels) + pairs.index((i,j))])
    if options["spectrum_order"] == 4:
        rate *= multipoles.phase_correction(6,4,5,4,alpha*q, transition_model)
    one = seed if options["bose_enhancement"] else 0.
    result["h_644_to_544_1kpc"] = scale * np.sqrt(np.exp(logs[i])*(np.exp(logs[j])+one)) * np.sqrt(8*rate/w)
    result["f_644_to_544_Hz"] = w * mu_eV / (2*np.pi*sim.HBAR_EV_S)
    result["both_at_least_one_axion"] = (logs[i] >= log_min) & (logs[j] >= log_min)
    # The multi-million-sample low-alpha runs can exceed system RAM.
    eps = np.lib.format.open_memmap(scratch / "eps.npy", mode="w+", dtype=logs.dtype, shape=logs.shape)
    for row in range(len(levels)):
        np.exp(logs[row], out=eps[row])
    np.savez_compressed(scratch / "case.npz", eps_all=eps, **result)
    del eps


def native_segment(args, bundle, folder, alpha, fa, seconds, restart=None):
    cmd = [str(args.solver.resolve()), str(bundle.resolve()), str(folder),
           str(alpha), str(MASS), str(args.end_years), str(seconds), "3e-10", "3e-9",
           str(fa), args.burst_policy]
    if restart is not None:
        cmd.extend([str(restart), "2"])
    code = subprocess.run(cmd).returncode
    if code not in (0, 2):
        raise RuntimeError(f"Solver failed for alpha={alpha}, fa={fa}, exit code {code}")
    status = json.loads((folder / "status.json").read_text())
    reported_fa = status["fa_GeV"]
    if (np.inf if reported_fa is None else reported_fa) != fa:
        raise ValueError("The solver reported a different coupling; rebuild the fixed-coupling solver")
    if status.get("burst_policy", "off") != args.burst_policy:
        raise RuntimeError("Rebuild the native solver to enable the selected burst policy")
    if restart is not None and status.get("bdf_max_order") != 2:
        raise RuntimeError("Rebuild the solver with checkpoint and BDF order support")
    allowed = {"complete", "bosenova_threshold", "wall_time_limit", "interrupted", "disk_reserve",
               "burst_onset", "persistent_burst_train", "stiff_progress_limit", "step_budget", "sample_budget"}
    if status["status"] not in allowed:
        raise RuntimeError(f"Solver failed for alpha={alpha}, fa={fa}: {status}")
    return status


def recover_budget(args, bundle, scratch, alpha, fa, first, level_count):
    """Try one order-two BDF segment after a burst hits a step/output budget."""
    remaining = args.seconds - first.get("segment_elapsed_s", 0.)
    budget_stop = first["status"] in {"step_budget", "sample_budget"}
    if (args.burst_policy != "continue" or not budget_stop or "first_rebound_yr" not in first
            or (args.seconds > 0 and remaining <= 0)):
        return first
    restart = scratch / "latest_checkpoint.bin"
    resumed = scratch / "continuation"
    resumed.mkdir()
    second = native_segment(args, bundle, resumed, alpha, fa, max(remaining, 0.), restart)
    # Both segments contain the same accepted checkpoint. Verify all coordinates
    # and their reported sizes before appending, retaining the boundary only once.
    row_size = (level_count + 3) * np.dtype(np.float64).itemsize
    prefix, suffix = scratch / "trajectory.bin", resumed / "trajectory.bin"
    for path, report in ((prefix,first),(suffix,second)):
        if path.stat().st_size != row_size * report["samples"]:
            raise ValueError(f"Incomplete native segment: {path}")
    with prefix.open("rb") as a, suffix.open("rb") as b:
        a.seek(-row_size, 2)
        if a.read(row_size) != b.read(row_size):
            raise ValueError("The two native segments disagree at their common checkpoint")
        with prefix.open("ab") as joined:
            shutil.copyfileobj(b,joined)
    restart.rename(scratch / "intermediate_checkpoint.bin")
    for name in ("checkpoint.bin", "latest_checkpoint.bin"):
        if (resumed / name).exists():
            if (scratch / name).exists():
                raise ValueError(f"Restart would overwrite {name}")
            (resumed / name).rename(scratch / name)
    with (resumed/"burst_events.csv").open(newline="") as source, (scratch/"burst_events.csv").open("a",newline="") as dst:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(dst,fieldnames=reader.fieldnames)
        for row in reader:
            row["elapsed_s"] = first["segment_elapsed_s"] + float(row["elapsed_s"])
            writer.writerow(row)
    combined = dict(second, samples=first["samples"] + second["samples"] - 1,
                    segment_start_years=0., segments=[first,second])
    for field in ("accepted_steps", "segment_elapsed_s", "segment_rebound_events", "restarts"):
        combined[field] = first[field] + second[field]
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True, help="Built fixed-coupling solver")
    parser.add_argument("--inputs", type=Path, required=True, help="Generated bundles and manifest.json")
    parser.add_argument("--alpha", type=float, nargs="+", required=True)
    parser.add_argument("--fa", type=float, nargs="+", default=[np.inf,1e18,1e14,1e10])
    parser.add_argument("--figure", choices=("transition","annihilation"), required=True)
    parser.add_argument("--output", type=Path, default=RUNS_DIR)
    parser.add_argument("--end-years", type=float, default=1e9)
    parser.add_argument("--seconds", type=float, default=0., help="Wall limit per case, 0 for unlimited")
    parser.add_argument("--burst-policy", choices=("continue","stop","off"), default="continue",
                        help="Checkpoint and continue directly through rebounds, stop at onset, or disable burst monitoring")
    args = parser.parse_args()
    if not np.isfinite(args.end_years) or args.end_years <= 0:
        parser.error("--end-years must be finite and positive")
    if not np.isfinite(args.seconds) or args.seconds < 0 or any(not f > 0 for f in args.fa):
        parser.error("Use positive fa (or inf) and a finite nonnegative wall limit")
    kind = "transition644to544" if args.figure == "transition" else "annihilation211_322"
    tag = f"{kind}_1kpc_end{number(args.end_years)}yr"
    for alpha in args.alpha:
        bundle, *parameters = input_bundle(args.inputs, alpha)
        for fa in args.fa:
            prefix = run_prefix(args.output, alpha=alpha, mass_solar=MASS, fa_gev=fa,
                                max_n=8, spin=SPIN, tag=tag+physics_suffix(**parameters[-2]))
            archive = artifact(prefix,"populations.npz")
            settings = artifact(prefix,"run_settings.json")
            prefix.parent.mkdir(parents=True, exist_ok=True)
            if archive.exists() or settings.exists():
                raise FileExistsError(f"{prefix} already has outputs; select a fresh --output directory")
            scratch = prefix.with_name(prefix.name + ".running")
            scratch.mkdir()  # Claim this parameter combination before starting its solver.
            try:
                if archive.exists() or settings.exists():
                    raise FileExistsError(f"Output appeared while claiming {prefix}")
                first = native_segment(args,bundle,scratch,alpha,fa,args.seconds)
                status = recover_budget(args,bundle,scratch,alpha,fa,first,len(parameters[0]))
                save_case(scratch,status,alpha,fa,args.end_years,*parameters)
                metadata = dict(alpha_0=alpha, fa_GeV=None if np.isinf(fa) else fa, mass_solar=MASS,
                                initial_spin=SPIN, initial_axions_per_level=1, max_n=8, closure=True,
                                self_interactions_enabled=bool(np.isfinite(fa)), solver_status=status,
                                requested_end_years=args.end_years, actual_end_years=status["end_years"],
                                status=status["status"], archive_filename=archive.name)
                metadata["transition_model"] = parameters[-1]
                metadata.update(parameters[-2])
                metadata["burst_policy"] = args.burst_policy
                metadata["input_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
                metadata["solver_sha256"] = hashlib.sha256(args.solver.read_bytes()).hexdigest()
                sidecars = {}
                for basename in ("checkpoint.bin","latest_checkpoint.bin","intermediate_checkpoint.bin","burst_events.csv"):
                    source = scratch / basename
                    if source.is_file():
                        sidecars[basename] = artifact(prefix, basename)
                metadata["burst_files"] = {k: v.name for k, v in sidecars.items()}
                temp = scratch / "settings.json"
                temp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
                # The settings file is the completion marker for the archive and its sidecars.
                outputs = [(scratch / k, v) for k,v in sidecars.items()]
                outputs.extend([(scratch / "case.npz", archive), (temp, settings)])
                if any(destination.exists() for _,destination in outputs):
                    raise FileExistsError(f"Another output already exists for {prefix}")
                published = []
                try:
                    for source, destination in outputs:
                        source.replace(destination)
                        published.append((source,destination))
                except BaseException:
                    for source, destination in reversed(published):
                        destination.replace(source)
                    raise
                print(f"{status['status']}: {archive}",flush=True)
            except BaseException:
                print(f"Retained work files in {scratch}", file=sys.stderr)
                raise
            else:
                shutil.rmtree(scratch)


if __name__ == "__main__":
    main()
