# Reproducing the free-field transition comparison

Run commands from the checkout root after `python -m pip install -e .`. The [rate derivation](../../rates/gw/DERIVATION.md) specifies the truncations. The [results](../../figures/reach/multipoles/RESULTS.md) include the observation windows, convergence checks and limitations.

## Redraw without integrating

```sh
python scripts/figures/reach/plot_channel_reach.py --case multipole
python scripts/figures/reach/plot_channel_reach.py --case all-leading
python scripts/figures/reach/compare_multipoles.py \
    --new data/reference/reach/multipole/band_edges.csv \
    --control data/reference/reach/same-l/band_edges.csv \
    --output-dir figures/reach/multipoles
python scripts/figures/reach/compare_multipoles.py \
    --new data/reference/reach/all-leading/band_edges.csv \
    --output-dir figures/reach/multipoles/all_leading
```

The implicit reference is `data/reference/reach/free/band_edges.csv`. Both figures use the original remnant event radii and the original electronic response and ring-up filtering. Add `--no-tex` if TeX is unavailable. The run status in a comparison is obtained from the sibling `edge_sources.csv`. The band figures use the original lower limit of $10^{-20}$ kpc. Comparison distance panels use the same lower limit. The ratio panels and numerical tables retain every eligible maximum.

## Regenerate the scans

Prepare the peak executables in [native/README.md](../../native/README.md). The programs below save per-channel peak data and job logs. They keep each full population history in memory only for that integration. Use the native population solver or the Python evolution program to retain complete trajectories. Use fresh output directories, since an existing grid is protected against overwrites.

```sh
python rates/gw/generate_multipoles.py
BIN="$PWD/runs/native-work"
for model in multipole same-l all-leading
do
    python rates/native/generate_inputs.py "rates_data/native/reach/$model" \
        --reach-grid --transition-model "$model"
done
python scripts/sweeps/reach_grid.py --case free --bin-dir "$BIN" \
    --inputs rates_data/native/reach/multipole --workers 6 --stop-repeated \
    --output runs/replication/multipole
python scripts/sweeps/reach_grid.py --case free --bin-dir "$BIN" \
    --inputs rates_data/native/reach/same-l --workers 3 \
    --output runs/replication/same-l
python scripts/sweeps/reach_grid.py --case free --bin-dir "$BIN" \
    --inputs rates_data/native/reach/all-leading --workers 7 \
    --stop-repeated --stop-oscillations --seconds 2 \
    --output runs/replication/all-leading
```

The 56-line control used the historical free restart list first. Where the standard solver reported `unresolved_step`, the corresponding cells were rerun with the robust build. To repeat those retries in a new scan, use the following from the checkout root.

```sh
OUT="$PWD/runs/replication/same-l"
awk '$4=="unresolved_step" {print $2,0,$3,1,20}' "$OUT"/free_*.log "$OUT"/robust_*.log > "$OUT/retry.jobs"
if test -s "$OUT/retry.jobs"
then
    (cd rates_data/native/reach/same-l && "$BIN/peaks-robust" "$OUT/retry.csv" < "$OUT/retry.jobs" > "$OUT/retry.log")
fi
```

Inspect the status logs before ranking. A numerical failure or wall-time stop is excluded from the free-field reach. The default free ranking accepts completed histories only. The explicit flag below also accepts time-resolved peaks from the deliberately stopped burst or oscillation histories. No late-time signal is inferred. The six-rebound guard checks the five previous intervals in one mode for consistency within a factor of 1.4, at least 0.5 dex of decline and recovery above 100 times the seed, and time for 32 further periods. The broader scan additionally monitors multilevel and damped oscillations as specified in the native guide. These criteria do not guarantee future periodicity.

```sh
for model in multipole same-l all-leading
do
    python scripts/reach/rank_channels.py --case free --include-burst-peaks \
        --output-dir "runs/reranked/$model" "runs/replication/$model/"*.csv
done
python scripts/figures/reach/plot_channel_reach.py --case free \
    --input-dir runs/reranked/multipole --output-dir runs/preview
python scripts/figures/reach/compare_multipoles.py \
    --new runs/reranked/multipole/free/band_edges.csv \
    --control runs/reranked/same-l/free/band_edges.csv \
    --output-dir runs/preview
```

The local study keeps the three peak selections, status logs, input manifests and representative population histories under `runs/multipole_reach/`. The checked-in summaries are in `data/reference/reach/{multipole,same-l,all-leading}/`. Two more directories with the suffix `-complete` retain the completed-only comparison. The source hashes of the previous solver belong to commit `40c38e6`. New integrator builds may differ slightly because step sizes, output knots and numerical restarts are adaptive.
