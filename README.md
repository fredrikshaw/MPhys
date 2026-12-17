# Axion superradiance around primordial black holes

This repository contains the occupation and spin evolution, gravitational-wave calculations, detector reach and PBH merger model used for the MPhys project. The [string axiverse mass distributions](string_axiverse/mass_distributions/README.md) form a separate workflow with optional dependencies.

See [Physics updates](PHYSICS_UPDATES.md) for the evolution equations, archive conventions and validation.

## Start here

Use Python 3.11 or later. From a clone or an extracted source archive, run the following in the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/simulations/self_interacting_superradiance.py \
    --mass-solar 1e-6 --alpha 0.1 --spin 0.69 --max-n 3 \
    --fa 1e16 --solver BDF --end-years 1e-4
```

This is a short numerical check. The simulation starts with one axion per level. Use `--fa inf` for the free field. Check the saved settings for the basis, closure states and stopping time. See the [simulation guide](scripts/simulations/README.txt) for longer runs and plotting.

The Python solver reads the tables shipped in [rates_data](rates_data). It works offline once Python dependencies are installed. Regenerating a rate, running the Julia comparison and running native scans are separate tasks.

New simulations include the [leading Schwarzschild correction to 211 annihilations](PHYSICS_UPDATES.md#4-curvature-in-the-scalar-211-annihilation-line). Rebuild native solvers and regenerate the inputs for this change. See the [native guide](native/README.md#choosing-the-211-annihilation-model) for flat-space comparisons.

## GW transition models

The default `--transition-model multipole` uses 126 mass quadrupoles and
the two leading contributions to the 322 → 211 line. Use `legacy` for the
previous same-ℓ formulas or `all-leading` for 267 distinct downward pairs.
See the [rate derivation and sources](rates/gw/DERIVATION.md),
[free-field comparison](figures/reach/multipoles/RESULTS.md),
[self-interacting comparison](figures/reach/interacting_multipoles/RESULTS.md) and
[reproduction instructions](configs/reach/MULTIPOLES.md).

## Current detector reach

The new [free-field](figures/reach/kerr_sr/README.md) and [self-interacting](figures/reach/interacting_kerr/README.md) reach calculations use [signed Kerr superradiance rates](rates/kerr_sr/README.md). Select `--sr-model kerr` in the native sweep driver for either case. See the [interacting workflow](configs/reach/INTERACTING_KERR.md) for the rate and escape options, controls and stopping criteria.

```sh
python scripts/figures/reach/plot_kerr_sr.py --output runs/redraw-free-kerr --no-tex
python scripts/figures/reach/plot_interacting_kerr.py --output runs/redraw-interacting-kerr --no-tex
```

## Previous analytical growth rates

The [reduced-level scans and comparisons](figures/reach/reduced_escape/README.md) use 20 levels for the free field and 29 for the interacting field. The native peak solvers retain the 32-level default. See the [scattering calculation](rates/self_interactions/escape_grid/README.md) and [reproduction guide](configs/reach/REDUCED.md) for the optional spin-dependent rates, numerical checks and run settings.

Redraw the figures directly from the [saved reach tables](data/reference/reach/reduced_escape) after installing the project.

```sh
python scripts/figures/reach/plot_reduced_reach.py --tables data/reference/reach/reduced_escape --output runs/redraw-reduced --no-tex
```

## Full 32-level reference with the 211 correction

The [211 correction, example histories and updated detector bands](figures/reach/curvature211/README.md) use the same 32 levels and the same fourth-order frequencies as the earlier calculation. [Reproduction instructions](configs/reach/CURVATURE211.md).

```sh
python scripts/figures/reach/plot_physics_update.py --case interacting --model multipole --curvature-211 --no-tex
python scripts/figures/reach/plot_physics_update.py --case free --model multipole --curvature-211 --no-tex
```

Choose `--model all-leading` for the larger network. Each comparison has its own output directory.

## Fourth-order detector reach before the 211 correction

The [updated reach plots and scan notes](figures/reach/energy4/README.md) include the Bose terms, damping check and fourth-order spectrum. The links above document the previous multipole calculations, which supply the comparison curves. The two commands below redraw the earlier 127-line results without running the solver. Select `--model all-leading` for the 267-line comparison.

```sh
python scripts/figures/reach/plot_physics_update.py --case interacting --model multipole --no-tex
python scripts/figures/reach/plot_physics_update.py --case free --model multipole --no-tex
```

## Find a workflow

| Task | Starting point | Inputs or outputs |
| --- | --- | --- |
| Compute or extract rates | [rates](rates/README.md) | [rates_data](rates_data/README.md) |
| Evolve populations and compute strain | [scripts/simulations](scripts/simulations) | `runs/fixed_fa_*GeV/` and `runs/QCD_axion/` by mass |
| Run native scans | [native](native/README.md) and [scripts/sweeps](scripts/sweeps) | [reach configurations](configs/reach/README.md) |
| Recompute reach, event radii and paper figures | [scripts/reach](scripts/reach/README.md) | [reference data](data/reference) and [figures](figures/reach) |
| Compare the Julia Figure 5 model | [julia/figure5](julia/figure5/README.md) | `rates_data/julia/figure5/` and `runs/julia/figure5/` |
| Generate spectra or draw the reference distribution | [string_axiverse/mass_distributions](string_axiverse/mass_distributions/README.md) | `runs/string_axiverse/mass_distributions/` |
| Inspect the physics and file conventions | [src/pbh_sr](src/pbh_sr) | Python modules for rates, evolution, response, observables, detectors, PBHs, plotting and storage |
| Compare older approaches | [archive](archive/README.md) | Historical reference calculations |

The default runs directory is `runs/` in a source checkout. Set `MPHYS_RUNS_DIR` to an absolute path to store outputs elsewhere. Large trajectories, local builds and external checkouts stay out of Git. The installed wheel includes the Python runtime tables. Use a source checkout for the scripts, notebooks, native builds and Julia environment.

## Check the installation

```sh
python -m unittest discover -s tests
python scripts/figures/reach/plot_physics_update.py --case free --model multipole --no-tex --output-dir runs/preview
```

For publication typography, install LaTeX and omit `--no-tex`. For the continued-fraction plotting scripts use `python -m pip install -e '.[plots]'`. For spectra use `python -m pip install -e '.[axiverse]'` in an environment compatible with CYTools.

## Moving from the semester folders

The previous Python Simulation commands now live in `scripts/simulations/`. The independent free-field reference is `python -m pbh_sr.evolution.superradiance_simulation`. Semester 2 detector and PBH modules now live under `pbh_sr.detectors` and `pbh_sr.pbh`. Axion mass spectra use `string_axiverse.mass_distributions`. Old population archives can still be analysed. If a restart checkpoint requires the precise source revision that wrote it, retain that revision for resuming the run.
