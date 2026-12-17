# Optional reduced level models for detector reach

Use `scripts/sweeps/reach_grid.py --reduced` to evolve a smaller system from the same 32-level input bundles. The original model is the default. These options apply to the two native peak solvers. The full-trajectory solvers retain their established output layout.

| Case | Evolved levels | Annihilations | Transitions from the 127-line network | Quartic scattering channels |
| --- | ---: | ---: | ---: | ---: |
| Full free field | 32 | 28 | 127 | 0 |
| Reduced free field | 20 | 20 | 59 | 0 |
| Full interacting field | 32 | 28 | 127 | 2,934 |
| Reduced interacting field | 29 | 25 | 100 | 2,180 |

Both reductions remove 611, 711 and 811. The free calculation also removes 511, 822, 633, 733, 844 and the four closure states with quantum numbers (9,8,8), (11,10,10), (13,12,12) and (15,14,14). All interactions with an omitted level are removed, including loss terms. The remaining states and GW transition phases are indexed consistently. The reductions were chosen using a sample of matched runs and a 10% target for the dominant signals. Individual weak spectral lines can disappear entirely.

## Redraw the saved results

Run this command from the repository root after installing the project. The [reference data](../../data/reference/reach/reduced_escape) include the detector bands, peak metadata and run coverage. The [numerical checks](../../data/reference/reach/reduced_escape/checks) compare the two level sets, rate prescriptions and solver resolutions. The large native streams stay in the local runs directory.

```sh
python3 scripts/figures/reach/plot_reduced_reach.py --tables data/reference/reach/reduced_escape --output runs/redraw-reduced --no-tex
```

## Build and run

Use the SUNDIALS 5 and project setup in the [native guide](../../native/README.md). Set `SUNDIALS_PREFIX` first. Use fresh output folders. Build the original peak executables too for the matched reference check.

```sh
work="$PWD/runs/reduced-reproduction"
mkdir -p "$work/bin"
lib="$SUNDIALS_PREFIX/lib"
build_reach_peak() {
  c++ -O3 -std=c++17 -I"$SUNDIALS_PREFIX/include" -L"$lib" -Wl,-rpath,"$lib" \
      -DPBH_SR_REPEATED_BURSTS "$@" -lsundials_cvode -lsundials_nvecserial \
      -lsundials_sunmatrixdense -lsundials_sunlinsoldense
}
build_reach_peak -DPBH_SR_ROBUST -DPBH_SR_REDUCED native/free/peaks.cpp \
    -o "$work/bin/peaks-repeated-reduced"
build_reach_peak -DPBH_SR_OSCILLATIONS -DPBH_SR_REDUCED native/interacting/peaks.cpp \
    -o "$work/bin/peaks-interacting-oscillations-reduced"
build_reach_peak -DPBH_SR_OSCILLATIONS native/interacting/peaks.cpp \
    -o "$work/bin/peaks-interacting-oscillations"
grid="$PWD/rates_data/self_interactions/escape_grid/extended.csv"
c++ -O2 -std=c++17 native/tests/escape_grid.cpp -o "$work/bin/verify-escape"
"$work/bin/verify-escape" "$grid"
python3 rates/native/generate_inputs.py "$work/inputs" --reach-grid --transition-model multipole
run_reach_peak() {
  python3 scripts/sweeps/reach_grid.py --inputs "$work/inputs" --bin-dir "$work/bin" \
      --workers 7 --stop-repeated "$@"
}
run_reach_peak --case free --reduced --seconds 3 --output "$work/free"
run_reach_peak --case interacting --stop-oscillations --output "$work/reference"
run_reach_peak --case interacting --stop-oscillations --reduced --output "$work/control"
run_reach_peak --case interacting --stop-oscillations --reduced --all-pairs \
    --escape-grid "$grid" --escape-fallback stationary --output "$work/corrected"
```

The free grid contains 13,560 points. The original interacting grid contains 3,217 points. `--all-pairs` adds the 51,023 missing combinations to cover $f_a=10^{13},10^{14},10^{15},10^{16}$ GeV at every mass and coupling. `--extra-only` generates the complement separately. New combinations start with the same three-second budget per integration, while the original combinations retain the historical budgets. Budgets and endpoints depend on CPU load. Use `--seconds` to override the budget. The comparison uses the current version 5 input bundles, fourth-order energies, the corrected 211 loss, signed absorption, one particle per state and initial spin 0.69. Time runs to $10^9$ years or a recorded stop. Recurrent bursts are never extrapolated.

## Escape coefficients

`--escape-grid` switches on four contact contributions calculated in the Kerr background. In each of the following reactions the fourth particle is an escaping axion.

* $322+322\to211+\infty$
* $322+544\to211+\infty$
* $544+544\to211+\infty$
* $544+544\to311+\infty$

The remaining scattering tables and their boundaries are unchanged. The [calculation and validation](../../rates/self_interactions/escape_grid/README.md) describe the original 48,000 coefficients. The supplied `extended.csv` appends 400 evaluations at $\alpha=0.007$ using the same solver. These allow the instantaneous coupling to drop below the smallest initial value, 0.01. All 400 pass the original numerical checks. For reproducibility, `low_alpha.jl` takes the directory containing `sweep.jl` in this checkout and a CSV output filename. Append its data rows to the original grid. The combined SHA-256 is `906a393fcc7a772dd857ef30551741241eb8c772cb8d13091aaef9d1dcf527f0`.

The dimensionless coefficient is sampled at the evolving spin and $\alpha_0 q$, with $q=M(t)/M_0$. The code interpolates log rate in log coupling and linear spin before multiplying by $(M_{\rm Pl}/f_a)^4 q^{-4}$. The energy gap is interpolated first to decide whether the outgoing axion can escape. The closed side has zero flux. At a mixed cell an open point uses only open-side coefficients, with weights renormalized. These cells carry a flag. If the complex-frequency WKB solution is unavailable, the default `--escape-fallback stop` ends the resolved interval. Explicit `--escape-fallback stationary` allows the real-frequency diagnostic from the table at the missing nodes. It remains an approximation.

Each `.csv.flags` row records the coupling exponent, alpha index, mass index and a bit mask accumulated at accepted steps. The summary adds the following fields to `coverage.csv`.

| Bit | Meaning |
| ---: | --- |
| 1 | Sensitive to the extraction radius, numerical resolution or frequency prescription |
| 2 | Broad or distorted bound state |
| 4 | WKB solution unavailable |
| 8 | Cell straddles the escape threshold |
| 16 | At least one physical escape channel closed |
| 32 | Query outside the supported coordinates |

A zero flag indicates that all four coefficients passed the checks along the resolved history. A flag of 16 alone is also admitted by the screened selection. This does not validate the other 2,176 scattering terms, the omitted states or the late-time evolution. The `no_fallback` comparison excludes any run touching bit 4. The screened maximum can be smaller simply because its parameter set is smaller.

## Compare the results

The reference comparison can use the native streams from `runs/curvature211/interacting-multipole` when the input manifest matches. The following commands repeat wall-time stops where another matched variant reached the end or a physical or oscillation stop. A later endpoint or physical stop replaces a whole trajectory independently of the amplitude. Failed ODE steps are retried independently from the seed with 100 times tighter relative and absolute tolerances. A valid resolved interval is preferred to an integration failure. The same choices can be made while a larger scan continues by using the 3,217 matched records for the retry step.

```sh
retry_reach() { python3 scripts/reach/retry_reduced.py "$@"; }
retry_reach retry --reference "$work/reference" --control "$work/control" \
    --corrected "$work/corrected" --escape-grid "$grid" --bin-dir "$work/bin" \
    --inputs "$work/inputs" --output "$work/retry" --workers 2
for case in reference control
do
    retry_reach select "$work/$case" "$work/retry/$case" "$work/selected/$case"
done
retry_reach failures --corrected "$work/corrected" --escape-grid "$grid" \
    --bin-dir "$work/bin" --inputs "$work/inputs" --output "$work/step_retry"
retry_reach select "$work/corrected" "$work/retry/corrected" "$work/selected/corrected" \
    --steps "$work/step_retry"
python3 scripts/reach/summarise_physics_update.py --scan "$work/free" \
    --output-dir "$work/tables/free"
python3 scripts/reach/summarise_reduced.py --reference "$work/selected/reference" \
    --control "$work/selected/control" --corrected "$work/selected/corrected" \
    --output "$work/tables"
python3 scripts/figures/reach/plot_reduced_reach.py --tables "$work/tables" \
    --output "$work/figures"
```

Use `--no-tex` if needed. Distances use SNR 8, a one-year observation cap, and the detector ring-up veto. The largest eligible reach is selected independently for each detector and mass. The lower edge uses the minimum eligible reach for that winning channel. Peaks at the last sample are excluded. A missing half-height crossing is acceptable only if the measured width already exceeds the observation cap. The original detector filters admit resolved signals prior to recurring bursts and, for the interacting scan, prior to time or progress stops. The `complete` tables give a separate selection. The `paired_old` and `paired_new` tables use only parameter triples completing in both reduced models.

`free_reduction` and `interacting_reduction` measure the effect of the basis, `scattering_change` measures the four updated rates on the same interacting cells, and `extra_sampling` measures the additional parameter combinations. `combined_dense` includes all three changes. `by_mass.csv` uses each model's best detector at that mass. `by_detector.csv` compares the same detector. Missing signals have no numerical ratio. The event-rate curves are unchanged.
