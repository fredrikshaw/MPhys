# Reproducing the self-interacting reach comparison

[Results and limits](../../figures/reach/interacting_multipoles/RESULTS.md) · [Multipole coefficients](../../rates/gw/DERIVATION.md)

Run from the repository root after installing the package. The mass grid spans $10^{-14}$ to $1\,M_\odot$ in eighth decades. The [adaptive sample](interacting.csv) supplies the 3,217 triples used in each run. The 120 possible alpha values range from 0.01 to 1.20 and the four $f_a$ values are $10^{13},10^{14},10^{15},10^{16}$ GeV. Each integration uses spin 0.69, one quantum per state, 28 $m=\ell$ states up to $n=8$ plus four closure levels, signed horizon exchange, the original SI tables and 28 annihilation channels.

## Redraw the figures from saved measurements

```sh
python scripts/figures/reach/plot_channel_reach.py --case interacting-multipole
python scripts/figures/reach/plot_channel_reach.py --case interacting-all-leading
python scripts/figures/reach/compare_multipoles.py --case interacting --lines 127 \
    --new data/reference/reach/interacting-multipole/band_edges.csv \
    --control data/reference/reach/interacting-same-l/band_edges.csv \
    --output-dir figures/reach/interacting_multipoles
python scripts/figures/reach/compare_multipoles.py --case interacting --lines 267 \
    --new data/reference/reach/interacting-all-leading/band_edges.csv \
    --control data/reference/reach/interacting-same-l/band_edges.csv \
    --output-dir figures/reach/interacting_multipoles/all_leading
```

The implicit old curve uses the original channel-optimised self-interacting table under `data/reference/reach/interacting/`. For every detector and mass, the upper edge maximises reach across eligible signals. The lower edge minimises reach over eligible parameters for that same channel. In the comparison figures each curve then selects the detector with the largest reach. The distance axis starts at $10^{-20}$ kpc. The ratio and data tables are computed before display clipping. The `reach_ratio` column in the older band format compares with an earlier fixed-channel calculation. Use `by_mass.csv` and `by_detector.csv` for the direct old-to-new comparison.

## Recompute the peaks

Use the [native build guide](../../native/README.md) to build `peaks-interacting-oscillations` with SUNDIALS 5. The grid driver verifies the per-alpha bundles and records run settings in `scan.json`. Use a fresh directory for each run.

```sh
for model in multipole all-leading same-l
do
    python rates/native/generate_inputs.py "rates_data/native/reach/$model" \
        --reach-grid --transition-model "$model"
    python scripts/sweeps/reach_grid.py --case interacting --bin-dir runs/native-work \
        --inputs "rates_data/native/reach/$model" --workers 7 \
        --stop-repeated --stop-oscillations --output "runs/new_interacting/$model"
    python scripts/reach/rank_channels.py --case interacting \
        --output-dir "runs/ranked/$model" "runs/new_interacting/$model/"*.csv
done
```

The peak scan saves measured strains at 1 kpc, instantaneous frequencies, times and amplitude widths, along with status logs. It discards individual trajectories after measuring peaks. To reproduce a chosen history, use `native/interacting/solver.cpp` with the corresponding rate bundle. For the 127-line run seven workers were used. The other two runs used eight. The original cell-specific wall budgets and additional rebound checks apply. Adaptive steps and wall-time truncation can change individual measurements. A progressively oscillating mode is not assumed to have a fixed period. For deliberate stops the first measured interval is retained without any later continuation.

The original branch state is identified by local commit `7782a11`. The previous plotted tables are held fixed. Some older integrations targeted longer endpoints and their original stopping policies differ. None of the original plotted extrema require a run ending after one billion years. For a stricter test use only cells that completed to the same endpoint in both models. With the local archives present, run

```sh
python scripts/reach/check_interacting_scan.py \
    --scan runs/interacting_multipoles/multipole \
    --previous runs/original_reach_peaks/interacting \
    --neighbours runs/interacting_multipoles/neighbour-multipole \
    --output runs/coverage_check
```

The optional `--neighbours` data come from repeating the native driver with `--neighbour-of` followed by the three `best_reach_by_mass.csv` files under `interacting`, `interacting-multipole` and `interacting-all-leading`. This evaluates each winning pair at the adjacent mass when that combination is absent from the primary grid. Each of the three versions uses the same 41 extra input triples and five seconds per additional cell. Recreate the historical coefficients with `--transition-model legacy`. The neighbour measurements are kept separate from the primary tables to preserve the original sampling grid.

The local `runs/interacting_multipoles/` archive contains peak tables and job logs for all three model scans, additional neighbour tests, input manifests, tighter-tolerance checks and representative occupation histories. The tracked `checks/` subdirectories hold coverage, per-coupling envelopes, the matched complete subset and the sampling test. All runs use the original one-year cap, SNR 8, ring-up veto and abundance-limited merger curves.
