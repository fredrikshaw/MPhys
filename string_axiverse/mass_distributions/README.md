# String axiverse mass distributions

The computed [Vienna sweep](vienna/) contains the mass arrays, geometry
checkpoints and plots for Hodge numbers 1–100. Redraw the curves offline from
the repository root with `python string_axiverse/mass_distributions/vienna/plot.py`.

## Other workflows

`MassDist.py` computes axion spectra from favorable
Kreuzer–Skarke polytopes using CYTools. `plot_axion_mass_distribution.py` draws
the reference distribution from the trace of [Mehta et al., Figure 4](https://arxiv.org/abs/2103.06812)
in `data/`. The accompanying JSON documents how that trace was extracted.
This plot requires no catalog download or new spectra.

## Run locally

From the repository root, install the optional dependencies and draw the
reference figure. The local spectrum and cluster workflows have been tested
with Python 3.12 and CYTools 1.4.12.

```sh
python -m pip install -e '.[axiverse]'
massdist-plot --no-show
```

Start small when computing spectra. The commands below sample the online
catalog unless you supply `--source-file` with a local KS text file or KS
Cornell Parquet file or directory.

```sh
massdist --h11 10 --n-polys 5 --workers 1 --no-plot
massdist-sweep --h11 10 30 --n-polys 5 --workers 1
```

With dependencies already installed, you can also run
`python -m string_axiverse.mass_distributions` or
`python -m string_axiverse.mass_distributions.MassDistSweep` from the checkout.
Use the same command options. `examples/` contains the two original CYTools
demonstrations.

## Find and reuse results

Package commands write under `runs/string_axiverse/mass_distributions/`.
Set `MPHYS_RUNS_DIR` to move the shared runs root or use `--output-dir` to
choose the exact output directory for one command.

- A single run saves a pickle of finite axion masses in eV.
- A sweep saves spectra, a plot and `sweep_summary.json` together in `pilot/`
  under a directory named for the sweep settings.
- The reference figure and derived PBH distribution are written to `figures/`.

Replot a trusted local sweep with
`massdist-sweep --plot-only /path/to/sweep_summary.json`. Keep each summary
beside its pickles when moving results. Vertex samples and resumable checkpoints
are cached separately under `~/.cache/massdist/` by default. Use `--cache-dir`
to change this location.

## Cluster runs

Use a counts JSON and a local KS Cornell Parquet catalog from the same snapshot.
The counts table needs a `counts` array with `h11` and `favorable_polytopes_N`
for each requested Hodge number. These inputs are supplied separately.

```sh
out=runs/string_axiverse/mass_distributions/cluster
massdist-cluster plan counts.json --h11 10 30 --cap 5 --output "$out/plan.json"
massdist-cluster prepare "$out/plan.json" --catalog /path/to/catalog --samples "$out/samples"
massdist-cluster run "$out/plan.json" --samples "$out/samples" --run-dir "$out/results" --all --workers 1
massdist-cluster collect "$out/plan.json" --run-dir "$out/results"
massdist-sweep --plot-only "$out/results/sweep_summary.json"
```

For a job array, replace `--all` with `--task-index` and the zero-based task
index, or omit both when `SLURM_ARRAY_TASK_ID` is set. Run `collect` after
the tasks finish.

The flat `MassDist*.py` files can still be copied together to a compute node
with the scientific dependencies installed. In a detached bundle use
`python MassDistCluster.py` and `python MassDistSweep.py` in place of the
installed commands. Direct single-run and sweep scripts retain the original
`mass_dist_pickles/` default next to the scripts for these bundles.
Keep the original code with any existing job whose plan checks its file hashes.
