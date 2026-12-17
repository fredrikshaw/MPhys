# Interacting clouds with signed Kerr superradiance

The [analysis](../../figures/reach/interacting_kerr/README.md) compares each mass against the [previous interacting grid](../../data/reference/reach/reduced_escape/interacting/). The [free-field calculation](../../figures/reach/kerr_sr/README.md) uses the same [Kerr table and signed interpolation](../../rates/kerr_sr/README.md). To reproduce the figures from the [saved reach tables](../../data/reference/reach/interacting_kerr/), install the project and run

```sh
python3 scripts/figures/reach/plot_interacting_kerr.py --output runs/redraw-interacting-kerr --no-tex
```

Omit `--no-tex` to use LaTeX. Intermediate comparisons contain both the per-detector maxima and the most distant eligible signal at each mass. Time in the peak tables is measured in years from the initial seed, frequency is in Hz and the reference strain is evaluated at 1 kpc.

## Physical settings

* `--sr-model analytic` retains the earlier signed approximation. `analytic-number` doubles those rates as a normalization control. `kerr` uses $\Gamma_N/\mu=2\,\mathrm{Im}(GM\omega)/\alpha$ and the corresponding real energy in the horizon fluxes. The first two use the same fourth-order real spectrum as the previous approximation.
* The GW power, transition gaps and scattering energy accounting keep the previous prescriptions. The grid includes 25 annihilations, 100 GW transitions and 2,180 quartic scattering channels. The [reduction](REDUCED.md) omits 611, 711 and 811 and keeps all four high-$n$ closure states. The same four [spin-dependent escape rates](../../rates/self_interactions/escape_grid/README.md) are used throughout. No gravitational self-scattering or occupation-dependent frequency shift is included.
* With `--escape-fallback stationary` the real-frequency solution is used at nodes where the complex-frequency outgoing wave is unavailable. Each run retains the [rate flags](REDUCED.md#escape-coefficients). `no_fallback` excludes the affected trajectories. `screened` admits only escape flags 0 and 16. These are tests of the escape tables. They do not guarantee the accuracy of a broad damped state's description by a single population.
* Spin starts at 0.69, with one particle per level. Each of the four decay constants $10^{13},10^{14},10^{15},10^{16}$ GeV is evaluated at all 120 couplings from 0.01 through 1.20 and all 113 masses from $10^{-14}$ through $1\,M_\odot$ spaced by 1/8 decade. The target is $10^9$ yr. Peak histories stop at repeated bursts, sustained oscillations, the estimated bosenova threshold or numerical limits. Threshold crossings are excluded throughout. They mark the boundary of this perturbative model. The integration does not simulate the collapse.
* Eligibility requires SNR 8 and a duration at least as long as the detector ring-up time. Effective integration is capped at one year. A one-sided width is usable only if that cap is established. Endpoint maxima and extrapolated bursts are excluded.

## Run from the initial seed

Use the SUNDIALS 5 setup in the [native guide](../../native/README.md). Give each run a fresh destination. The normalisation control uses the historical 3,217 parameter choices. The main analysis always compares all 54,240 new cells to the 54,240 previously calculated cells.

```sh
work="$PWD/runs/interacting-kerr-reproduction"
mkdir -p "$work/bin"
lib="$SUNDIALS_PREFIX/lib"
build_interacting() {
    c++ -O3 -std=c++17 -I"$SUNDIALS_PREFIX/include" -L"$lib" -Wl,-rpath,"$lib" \
        -DPBH_SR_REPEATED_BURSTS -DPBH_SR_OSCILLATIONS "$@" \
        -lsundials_cvode -lsundials_nvecserial -lsundials_sunmatrixdense -lsundials_sunlinsoldense
}
build_interacting -DPBH_SR_REDUCED native/interacting/peaks.cpp -o "$work/bin/peaks-interacting-oscillations-reduced"
build_interacting native/interacting/peaks.cpp -o "$work/bin/peaks-interacting-oscillations"
python3 rates/native/generate_inputs.py "$work/inputs" --reach-grid --transition-model multipole
run_interacting() {
    python3 scripts/sweeps/reach_grid.py --case interacting --inputs "$work/inputs" \
        --bin-dir "$work/bin" --escape-grid --escape-fallback stationary \
        --stop-repeated --stop-oscillations --workers 7 "$@"
}
run_interacting --sr-model kerr --reduced --all-pairs --output "$work/kerr"
run_interacting --sr-model analytic-number --reduced --output "$work/number"
```

The native peak solver records a marker next to its CSV when a non-default growth model is active. The generator checks all input bundles. Hardware and wall-time budgets can affect how much of a burst-limited signal is measured. Reintegrate time-limited contenders from the initial seed before interpreting a large change.

## Retry and rank

```sh
sr="$PWD/rates_data/superradiance/kerr/growth.bin"
esc="$PWD/rates_data/self_interactions/escape_grid/extended.csv"
prev="$PWD/data/reference/reach/reduced_escape"
retry_case() {
    python3 scripts/reach/validate_interacting_kerr.py retry --inputs "$work/inputs" \
        --bin-dir "$work/bin" --workers 2 "$@"
}
retry_case --scan "$work/kerr" --output "$work/retry" --seconds 18 \
    --winners "$prev/interacting/coverage.csv" "$prev/interacting/best_reach_by_mass.csv"
retry_case --scan "$work/number" --output "$work/number_retry" --seconds 18 \
    --winners "$prev/matched/coverage.csv" "$prev/matched/best_reach_by_mass.csv"
python3 scripts/reach/retry_reduced.py failures --corrected "$work/kerr" --escape-grid "$esc" \
    --kerr-table "$sr" --inputs "$work/inputs" --bin-dir "$work/bin" --output "$work/numerical"
python3 scripts/reach/retry_reduced.py select "$work/kerr" "$work/retry" "$work/selected" --steps "$work/numerical"
python3 scripts/reach/retry_reduced.py select "$work/number" "$work/number_retry" "$work/number_selected"
python3 scripts/reach/summarise_interacting_kerr.py --kerr "$work/selected" \
    --number "$work/number_selected" --output "$work/tables"
python3 scripts/figures/reach/plot_interacting_kerr.py --tables "$work/tables" --output "$work/figures"
```

The comparison in the repository uses eight longer reference runs where the previous scan timed out at a newly selected point. The untouched archive has its own comparison. The release used the same retry and selection rules on batches while the main scan ran. See the coverage records for actual endpoints. For fixed-coupling panels, run the following with the same reference streams used to rank the joint comparison.

~~~sh
analytic="$PWD/runs/interacting_kerr/selected/previous"
python3 scripts/reach/summarise_interacting_kerr.py --kerr "$work/selected" \
    --number "$work/number_selected" --reference-raw "$analytic" --output "$work/tables"
python3 scripts/reach/compare_kerr_fa.py --kerr "$work/selected" \
    --reference-raw "$analytic" --output "$work/tables/fixed"
python3 scripts/figures/reach/plot_interacting_kerr.py --tables "$work/tables" --output "$work/figures"
~~~

The optional `--reference-raw runs/reduced_escape/selected/corrected` argument to the summariser also reoptimizes the original analytic and numerical Kerr grids on shared eligible points and shared completed histories. It requires the earlier raw output streams. Those comparison tables are included with the results. A retry supersedes a timed run only using its endpoint or stop reason. Numerical failures are eligible for replacement by a valid resolved interval.

## Validation

```sh
winners="$work/tables/kerr/best_reach_by_mass.csv"
run_interacting --sr-model kerr --winners-from "$winners" --seconds 30 --output "$work/full"
run_interacting --sr-model analytic-number --winners-from "$winners" --reduced --seconds 30 --output "$work/count"
for tag in full count
do
    python3 scripts/reach/validate_interacting_kerr.py check --scan "$work/$tag" \
        --winners "$winners" --output "$work/tables/checks/$tag"
done
python3 scripts/reach/check_kerr_thresholds.py --scan "$work/selected" --inputs "$work/inputs" \
    --exe "$work/bin/peaks-interacting-oscillations-reduced" --output "$work/thresholds"
```

The 32-level test reoptimizes over detectors and channels at each selected $(M_0,\alpha_0,f_a)$ only. The transition model then has all 127 lines. The normalization test at the winners has the same basis as the primary Kerr scan. Neither test is a second 54,240-point maximization.

The Python interacting simulator accepts `--sr-model kerr` and `--sr-model analytic-number`, and `run_dimensionless` accepts the corresponding `sr_model` keyword. Its scattering inputs retain the original Python convention. Use the native scan commands above for the spin-dependent escape comparison. The native full-trajectory executable accepts `PBH_KERR_GRID`, `PBH_ESCAPE_GRID` and `PBH_ESCAPE_FALLBACK`, with the grid files and policy given above. Its status file records the growth model and segment escape flags. Checkpoints reject changes of the selected rate model or tables.
