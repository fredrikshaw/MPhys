# Vienna axion mass spectra

[View the plot](data/spectrum.png) · [Download the PDF](data/spectrum.pdf) · [Check coverage](data/status.json) · [Inspect the curve metrics](data/spectrum_metrics.json)

The 18 December snapshot has **95,424 geometry checkpoints** for Hodge
numbers 1–100. The solid lines cover the 98 completed samples. The two
dashed curves use the available results for 98 (988/1,000) and 99 (368/1,000).
The target is up to 100 favourable polytopes per Hodge number and up to
10 distinct triangulations per polytope. At small Hodge numbers some
polytopes have fewer eligible triangulations.

![Computed Vienna spectra](data/spectrum.png)

## Reproduce the figure offline

From this directory, with Python 3.12, NumPy, SciPy and Matplotlib installed, run

```sh
python3 plot.py
```

This reads the 100 small mass arrays in Git. It writes PNG, PDF and JSON
files under `figures/`. Use `--output-dir PATH` to choose another directory.
The saved figure under `data/` stays unchanged. Plotting works on macOS and
Linux without CYTools, a cluster connection or any geometry files.
The versions used to check the figure are in [tested_versions.json](tested_versions.json).

## Check the archives

Git LFS holds the geometry archives and large paired arrays (about 1.73 GB).
If your checkout has only Git LFS pointers, install Git LFS and run the
following from this directory.

```sh
git lfs install --local
git lfs pull --include="string_axiverse/mass_distributions/vienna/data/**"
python3 plot.py --verify
```

The verification checks archive integrity, sample and solver hashes,
per-polytope counts, mass-array sizes, checkpoint IDs where recorded, and
the metrics regenerated from the masses. It does not recompute the physics.
For a lightweight fresh clone, set `GIT_LFS_SKIP_SMUDGE=1` on the clone
command. You can draw the plot straight away and pull the archives later.

## What is saved

| Location | Contents |
| --- | --- |
| `data/hNNN_masses.npz` | Flat mass array in eV, geometry counts, sample hash and numerical settings. Retain NaN entries when indexing by geometry. |
| `data/hNNN_geometries.zip` | Selected vertices, catalogue provenance, run manifest and individual triangulation checkpoints. Small-case coverage certificates and run logs are included where available. |
| [inputs](data/inputs/) | Catalogue counts, archived selections, reconstructed Vienna prefixes and the next attempt numbers for 98 and 99. |
| [previous_samples](data/previous_samples/) | Superseded Cornell and unlabelled runs. Some earlier runs only have geometries or masses. |
| [analysis](data/analysis/) | Earlier figures, diagnostics, pilot runs, decay constants, joint distributions and their plotting scripts. |
| [runtime](runtime/) | Local sweep, recovery, retry and publication code. The solver in [bundle](runtime/bundle/) preserves the code hashes used by the archived runs. |
| [sirius6](runtime/sirius6/) | Scheduler, workers, transfer, staging and validation scripts. Queue files preserve earlier assignments. Use `data/status.json` for current progress. |

For example, load the masses for Hodge number 75 in Python with

```python
import numpy as np

with np.load("data/h075_masses.npz", allow_pickle=False) as sample:
    masses_ev = sample["masses_ev"].reshape(-1, 75)
    counts = sample["geometries_per_polytope"]
```

## Sampling and comparison

This is a numerical comparison with the bottom panel of
[Mehta et al., Figure 4](https://arxiv.org/pdf/2103.06812#page=22).
The plots pool finite positive masses within the cutoffs at each Hodge
number. The density uses 1,200 equal log bins from −33 to log₁₀(2.435 × 10²⁷),
Gaussian smoothing of width 2 dex with zero padding, then unit-area
normalisation. The visible limits are −33 to 30 and 0 to 0.08. The solver
uses the stretched union cone at unit stretch, 140 decimal digits,
a reduced Planck mass of 2.435 × 10²⁷ eV, kinetic factor 0.5 and W₀ = 1.
See the [comparison notes](data/figure4_comparison.md) for the earlier
passes. The parent folder's `massdist-plot` draws a separate reference trace.

The current curves use the [Kreuzer–Skarke Vienna catalogue](https://hep.itp.tuwien.ac.at/~kreuzer/CY/CYcy.html)
by Maximilian Kreuzer and Harald Skarke ([paper](https://arxiv.org/abs/hep-th/0002240)).
Three queries were complete, 55 used downloaded prefixes and 42 used
prefixes reconstructed in PALP query order. Samples from prefixes represent
that portion of the catalogue. Each archive records how its sample was drawn.
The reconstructed inputs are derived from
[the TU Wien Parquet data at the recorded revision](https://huggingface.co/datasets/calabi-yau-data/polytopes-4d/tree/60c0e119a03608418df538191f65da3f43b5b819)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The count table and earlier Cornell samples use
[KS Cornell](https://huggingface.co/datasets/aschachner/KS_Cornell).
Local paths have been removed from exported logs and metadata.

## Working with the scripts

The [plotting function](runtime/publish.py) is shared by the sweep and
`plot.py`. Keep the solver bundle unchanged when continuing an existing
sample. Hodge numbers 1–4 used an earlier small-case preparation step,
with the resulting checkpoints and manifests preserved.

For catalogue replay, install the repository's axiverse dependencies
with CYTools 1.4.12. To use the archived modules from this directory in Bash, run

```sh
export PYTHONPATH="$PWD/runtime:$PWD/runtime/sirius6:$PWD/runtime/bundle/massdist_sirius_h75_checkpointed"
python3 runtime/reconstruct_prefixes.py
```

The default replay verifies the saved selections offline. For an offline
restart package, `python3 runtime/sirius6/stage_dynamic.py` creates
`runtime/sirius6/dynamic_inputs.tar.gz` with the unfinished cases, masses,
counters and required scripts. It never submits a job or contacts a host.
The separate local recovery script uses `runtime/sirius6/local_recovery/`
as its working directory. The general sweep and transfer scripts are for
explicit new runs and can change results. Remote transfers require
`MASSDIST_SSH_HOST` and `MASSDIST_REMOTE_DIR`. No credentials or active
jobs are included.
