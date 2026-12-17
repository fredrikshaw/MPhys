# Detector reach and merger rates

Run these commands from the repository root after `python -m pip install -e .`.

## Current fourth-order analysis

See [the latest four comparisons](../../figures/reach/energy4/README.md). The original commands below still reproduce earlier models. The new standalone `plot_physics_update.py` command reads `data/reference/reach/energy4/` by default and compares each grid to its own pre-update multipole baseline.

## Earlier paper figures

```sh
python scripts/figures/reach/plot_channel_reach.py
```

This reads the versioned tables in `data/reference/reach/` and writes PNG and PDF copies of `free_field_channel_reach` and `channel_optimised_reach` to `figures/reach/`. No population archives or native solver are needed. The paper typography uses LaTeX and Computer Modern. Add `--no-tex` to use the built-in Matplotlib fonts, or `--output-dir runs/preview` to leave the checked-in figures untouched.

Use `--case free` or `--case interacting` for a single panel. `--case fixed_channel` reproduces the earlier shared-channel comparison. `python scripts/figures/reach/plot_reach_gain.py` plots the improvement relative to the fixed-channel benchmark.

## Recompute the bands from native peak files

The raw peak files remain outside Git. Supply their paths in order, with refined integrations last. The following commands assume the native scan CSVs have been collected under `runs/reach_peaks/`.

```sh
python scripts/reach/rank_channels.py --case free runs/reach_peaks/free/*.csv
python scripts/reach/rank_channels.py --case interacting runs/reach_peaks/interacting/*.csv
python scripts/reach/event_radii.py
python scripts/figures/reach/plot_channel_reach.py --input-dir runs/reach \
    --radii runs/reach/pbhbounds_remnant_event_radius.csv --output-dir runs/figures
```

The native CSV header is `fa,ia,k,channel,h,f,width,peak,lc,rc,last,count,status,end`. Here `fa` is log10 of the decay constant in GeV or `inf`, `ia` is 100 times the initial alpha and `k` is eight times log10 of the PBH mass in solar masses. Peak strain is evaluated at 1 kpc, frequency is in Hz and times are in years. Later files replace repeated peaks for the same channel and parameter set.

For each detector and mass, both annihilations and transitions are searched. The maximum is taken over the simulated channels and parameters. The lower edge uses the same winning channel, minimising over its eligible parameters. The SNR threshold is 8. The observed duration is capped at one year and must span at least the governing detector ring-up time. Unresolved endpoint peaks are discarded. A width censored on one side is accepted only if the observed part already reaches one year. Only completed free-field runs are used. A directly measured peak before an interacting run stopped can be retained, with its status and end time recorded. The bands describe the sampled grid and do not extrapolate beyond it.

Each case produces `band_edges.csv`, `best_reach_by_mass.csv` and `edge_sources.csv`. The interacting comparison additionally reads the earlier `fixed_channel/band_edges.csv` to report gains. The two optimised tables cover 113 masses and ten detectors each. Saved edge sources are sufficient to check the extrema. Full candidate counts require the raw scan.

## Inputs and older examples

- `data/detectors/` holds detector curves, component response models and their provenance. `data/pbh/PBHbounds/` contains the upstream review tables, provenance and licence. The upper-abundance convention is described in [the PBH abundance notes](../../data/pbh/pbh_abundance/README.md).
- `event_radii.py` recomputes the remnant and inspiral reference curves, including the local Galactic enhancement. The abundance limit is applied at the representative progenitor mass. The remnant calculation selects final spins of at least 0.6 with lognormal component width 0.5. The curves count mergers meeting the adopted selection, without a separate probability for forming a detectable cloud.
- `python scripts/reach/GWDetector_alpha.py` reads the historical alpha sweep in `data/reference/peaks/alpha_sweep/`. `python scripts/reach/FindBestSignals.py` and `python -m pbh_sr.detectors.DetectorReach` run the analytical examples, with their own source and SNR settings.
- For the [two original 140-run population sweeps](../../native/README.md), use `python -m pbh_sr.observables.measure_signal_peaks runs/peaks.csv --episodes`. Supply `--runs-dir` for a custom archive root and `--rate-inputs` for a precomputed ten-alpha bundle. `python -m pbh_sr.detectors.detector_filter runs/peaks.csv runs/legacy_reach` runs the earlier common-channel SNR 1 comparison. Its CSV format differs from the native peak scan above.
- The earlier strain examples in `scripts/reference/strain/` read the shared rate tables. Peak pickles are generated in `runs/reference/strain/` and figures go to `figures/reference/strain/`. Only open pickles you generated or otherwise trust.

Run `python -m unittest discover -s tests/detectors` to check the detector data, response times, event radii and saved band extrema.
