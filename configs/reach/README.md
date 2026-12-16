# Detector scans

The JSON records describe the original SNR 8 comparison and its reference hashes. `ia` is 100 times the initial alpha, `k` is eight times the base-ten logarithm of mass in solar units and `fa` is the base-ten logarithm of the decay constant in GeV. Both grids use signed absorption, a spin of 0.69, one initial axion per level and the 32-state basis with closure through the n = 8 model.

The free grid contains all 13,560 combinations. Its 191 recorded restart cells use the robust build directly. The interacting CSV contains 3,217 distinct combinations from the earlier adaptive calculation. It includes the original anchors and subsequent checks. The stage column identifies the last selection of each cell. This reproduces the sampled parameter grid without rerunning the original selection search. A five-second budget is used for earlier imported rows without a recoverable time budget. Wall-clock stops, burst onset and earlier partial histories can change the measured extrema on a fresh run. Use the versioned edge tables for the exact paper plots.

## Run the grid

Build the peak executables in the [native guide](../../native/README.md). Run from the checkout root. Use `--limit 3` and a separate `--output runs/smoke` directory for a quick check. The full scans are compute intensive.

```sh
python rates/native/generate_inputs.py rates_data/native/reach --reach-grid
python scripts/sweeps/reach_grid.py --case free --bin-dir runs/native-work --workers 4
python scripts/sweeps/reach_grid.py --case interacting --bin-dir runs/native-work --workers 4
```

Each native worker writes a CSV, its job list and a log of completed and stopped integrations. Inspect those logs before [ranking and plotting](../../scripts/reach/README.md). The peak-only programs retain directly measured peaks and durations. For complete time series use the [evolution programs](../../scripts/simulations/README.txt).
