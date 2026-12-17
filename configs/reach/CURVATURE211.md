# Reproducing the 211 comparison

The [analysis](../../figures/reach/curvature211/README.md) compares the two fourth-order calculations on identical parameter grids. The only change in the fitted rates is the 211 annihilation coefficient. [Derivation and references](../../PHYSICS_UPDATES.md#4-curvature-in-the-scalar-211-annihilation-line) · [input and output checksums](curvature211.json).

## Redraw the stored measurements

Run the following from the repository root after installing the project. Append `--no-tex` if LaTeX is unavailable. Each case produces the optimised bands, a comparison with its flat-space reference, and the numerical comparisons by mass and detector.

```sh
for model in multipole all-leading
do
    for case in free interacting
    do
        python scripts/figures/reach/plot_physics_update.py --curvature-211 \
            --case "$case" --model "$model" --output-dir "runs/redraw211/$case-$model"
    done
done
```

## Reintegrate the populations

Rebuild the three peak executables as in the [native guide](../../native/README.md). Use the same [grid instructions as the previous calculation](ENERGY4.md#integrate-from-initial-conditions), with these changes.

1. Use a fresh input folder for each transition basis and omit `--flat-211` when generating the new inputs. The new manifest must give `bundle_version=5` and `curvature_211=true`. Version 4 with `--flat-211` reproduces the reference law.
2. Keep the physical settings and the stopping options. Use a new output folder. Reusing a flat-space trajectory with new coefficients would miss the feedback on higher levels.
3. Add `--curvature-211` when plotting the new tables. For example, after compiling `peaks-repeated` into `runs/native-work`, the 127-transition free-field calculation is

```sh
inputs=rates_data/native/reach/curvature211/multipole
folder=runs/replication211/free-multipole
python rates/native/generate_inputs.py "$inputs" --reach-grid --transition-model multipole
python scripts/sweeps/reach_grid.py --case free --inputs "$inputs" \
    --bin-dir runs/native-work --workers 7 --stop-repeated --seconds 3 --output "$folder"
python scripts/reach/summarise_physics_update.py --scan "$folder" --output-dir "$folder/tables"
python scripts/figures/reach/plot_physics_update.py --case free --model multipole \
    --curvature-211 --input "$folder/tables" --output-dir "$folder/figures"
```

## Time limits and output selection

The target is $10^9$ years. The inherited per-cell time budgets were used for the interacting scans. Free jobs used 3 seconds for 127 lines and 2 seconds for 267 lines. When a wall-time stop replaced a completed or burst-limited reference run, the entire calculation was retried once from the seed. The budget was doubled, with a minimum of 6 seconds for the free field or 18 seconds for the interacting field. A further check identified one case where both runs timed out and the new endpoint preceded the earlier winning peak. That 267-line interacting point ($M_0=10^{-11.5}M_\odot$, $\alpha_0=0.05$, $f_a=10^{16}$ GeV) was rerun with a 35-second budget. It reached the target. A retry reaching a physical or oscillation stop, or a later time, supersedes the original trajectory without comparing amplitudes. No intervals were spliced. Coverage and signal widths can vary with hardware.

The local `runs/curvature211/<case>-<model>/` folders contain `selected.csv`, `selected.jobs`, `selected.log`, the input manifest, run settings and a retry audit. The scan stores the measured peaks, widths and endpoints. Full time series were saved separately for the two diagnostic evolutions. The committed `data/reference/reach/curvature211/` tables include every endpoint, band edges and source parameters. Their `complete/` folders use only trajectories reaching the target. The interacting `alpha_004_to_035/` subsets check the effect of limiting the initial coupling. This cut cannot guarantee interpolation support for every scattering coefficient.

The same peak and ring-up filters were used in both models. The free-field ranking excludes timeouts. The interacting ranking also allows resolved peaks before a resource stop, matching the previous comparison. A peak at the final sample is excluded. If a half-maximum crossing is missing, a width is usable only when the resolved span already meets the one-year cap. For `annihilation_211.csv`, select the rows with `channel == "211"` before applying the same filters and maximising the distance at each mass. An absent mass has no eligible 211 signal.

## Feedback check

The free-field example uses input 18 (zero-based), $M_0=10^{-7/8} M_\odot$, $\alpha_0=0.19$, and the 127-line basis. Use `solver-free` with the v4 and v5 inputs in turn. Select $10^9$ yr, relative tolerance $3\times 10^{-10}$ and absolute tolerance $3\times10^{-9}$. For the first row of [the diagnostic figure](../../figures/reach/curvature211/feedback.pdf), apply the strain formula to the instantaneous 211 occupation, mass and energy. The second row shows the three directly integrated occupations. In the table the control rows with `transition_322_211=0` set only the polynomial coefficients of the $322\to211$ pair to zero in private copies of the two input files. All production grids keep this transition.

The maxima were checked by recompiling the corresponding peak executables with the additional `-DPBH_SR_TIGHT` flag and passing the two tighter tolerances after the output filename. The measured full width is the time above half of the peak **strain** around the selected maximum. Only detector integration uses the one-year cap.
