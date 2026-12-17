# Reproducing the detector scans after the physics changes

These figures compare each updated run against its own previous multipole network at commit `728c952`. See [the physics updates](../../PHYSICS_UPDATES.md) for the earlier changes and the [transition derivation](../../rates/gw/DERIVATION.md) for normalization. From the repository root after `python -m pip install -e .`, reproduce the band plots, old/new overlays, tables and summaries from the committed measurements.

```sh
for case in free interacting
do
    for model in multipole all-leading
    do
        python scripts/figures/reach/plot_physics_update.py \
            --case "$case" --model "$model" \
            --output-dir "runs/redraw/$case-$model"
    done
done
```

To plot without LaTeX, add `--no-tex`. The distance panels have the common range $10^{-20}$ to $10^6$ kpc. Numerical comparisons use the original data before display clipping. The comparison panels show the maximum over all eligible detector responses at each mass. The upper boundary of each detector band uses the most distant eligible source. Its lower boundary uses the smallest eligible distance for that same channel over the available values of $\alpha$ and $f_a$.

## Integrate from initial conditions

Compile `peaks-repeated`, `peaks-oscillations` and `peaks-interacting-oscillations` following [the native guide](../../native/README.md). Rebuild all executables when switching from old to new bundles. Use `--flat-211` to reproduce this pre-curvature calculation with the current generator. The older filenames and source conventions are available through Git and the pre-update results are still versioned separately.

```sh
BIN="$PWD/runs/native-work"
for model in multipole all-leading
do
    inputs="rates_data/native/reach/energy4/$model"
    python rates/native/generate_inputs.py "$inputs" --reach-grid --flat-211 --transition-model "$model"
    for case in interacting free
    do
        folder="runs/replication/$case-$model"
        if [ "$case" = interacting ]; then
            set -- --stop-repeated --stop-oscillations
        elif [ "$model" = multipole ]; then
            set -- --stop-repeated --seconds 3
        else
            set -- --stop-repeated --stop-oscillations --seconds 2
        fi
        python scripts/sweeps/reach_grid.py --case "$case" --bin-dir "$BIN" \
            --inputs "$inputs" --workers 7 --output "$folder" "$@"
        python scripts/reach/summarise_physics_update.py --scan "$folder" \
            --output-dir "$folder/tables"
        python scripts/figures/reach/plot_physics_update.py --case "$case" --model "$model" \
            --input "$folder/tables" --output-dir "$folder/figures"
    done
done
```

The commands produce new simulations. Adaptive step sequences, resource limits, hardware and numerical libraries can affect partial endpoints. The saved measurements in `data/reference/reach/energy4/` are the exact figure inputs.

## Run accounting

All runs start at spin 0.69 with one particle in each of 28 $m=\ell$ levels plus four closure states. Both bases retain 28 annihilation channels. The free grid has 120 initial alpha values from 0.01 to 1.20 at every mass. The interacting grid uses the [same 3,217 triples](interacting.csv) as before, sampled adaptively across $10^{13},10^{14},10^{15},10^{16}$ GeV. Only $10^{-11},10^{-6},1\,M_\odot$ include all 480 combinations. No neighbouring-parameter refinements or extrapolated late-time populations enter this comparison.

Use `coverage.csv` for the endpoint and stopping reason at each parameter combination. `coverage.json` gives the overall counts and build details. The local raw archive `runs/energy4/` includes the actual per-cell budgets, status logs, peak CSVs and rate manifests. The requested horizon is $10^9$ yr. The initial budgets are inherited from the historical SI grid or set to three seconds for free cells. Development validation identified cases affected by a failure before the first accepted solver step. These were re-integrated from the initial state after adding the restart safeguard. Whole runs were replaced, without choosing the larger of two peak measurements. The reruns used up to 18 seconds per interacting cell, six seconds for the 127-line free grid and two seconds for the 267-line free grid. The latter also applies to the remaining cells completed with the revised solver. `retry_audit.tsv` distinguishes retries from pending work.

The primary free envelope accepts complete histories and directly resolved peaks prior to identified oscillations. The interacting envelope follows the previous analysis and additionally admits resolved peaks before numerical progress and time limits. The ranker excludes failed states, endpoint maxima and peaks without a usable half-height duration. A one-sided width is used only if the one-year cap is established. `complete/` repeats each ranking with completed histories only. The SI `alpha_004_to_035/` check avoids the sharp upper boundary of the lowest scattering tables. It does not guarantee full validity of all other microscopic inputs.

`best_reach_by_mass.csv` gives the winning source and `band_edges.csv` holds the detector-specific bounds. Use `by_mass.csv` and `by_detector.csv` alongside the figures for direct updated-to-previous ratios. The earlier fixed-channel diagnostic in the original SI band schema has a different reference.

The SI coefficients still use the original tabulated support. At $\alpha_0=0.38$, 1,916 of the 2,934 channels start above their table and are set to zero. The instantaneous $\alpha=\alpha_0 q$ can bring channels back into range. For example, the first two scattering tables end near 0.354789. At 0.35 four entries start above their grids. The fourth-order formula also moves the formal escape threshold of five weak channels inside their original support. They involve $511$ or $522$ as an incoming state. The scattering overlaps and their tabulated support have not been recomputed. Treat the highest-$\alpha$ results and fine features in sparsely sampled intervals as model dependent.
