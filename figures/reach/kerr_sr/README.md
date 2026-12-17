# Free-field detector reach with relativistic superradiance

[Detector bands](free_kerr.pdf) · [Change in best reach](reach_comparison.pdf) · [Growth and absorption](sr_rates.pdf) · [Reach by mass](reach_by_mass.csv) · [Per-level rates](levels_spin069.csv) · [Maximum rates](rate_peaks.csv) · [Numerical method](../../../rates/kerr_sr/README.md)

## Results

| Signed growth prescription | Winning transition | Initial coupling | Best reach at one solar mass |
| --- | --- | ---: | ---: |
| Previous analytic | 544 → 322 | 0.61 | 186.98 kpc |
| Analytic with occupation factor of two | 544 → 322 | 0.54 | 87.60 kpc |
| Kerr, with real horizon energy | 655 → 433 | 0.88 | 57.15 kpc |

All three maxima use LIGO O4a. The new best signal peaks around $4.97\times10^7$ yr after the merger at 459.35 Hz with strain $4.02\times10^{-25}$ at 1 kpc and FWHM 0.527 yr. Its half-height crossings are both resolved. The integration stops at recurrent bursts. A repeat at one solar mass with tenfold tighter solver tolerances and fivefold denser output finds the same channel and coupling, reaching 57.47 kpc. Restoring 32 levels at each of the 113 winning parameter choices gives 57.09 kpc at the optimum and a maximum absolute relative reach difference below 0.49% at those choices.

The maximum decreases by 69.44%, while 97 of the 113 individual masses improve. The winning channel changes at 21 masses. At fixed populations the GW calculation is unchanged. Signed SR rates and horizon energy transfer alter the competition, timing and simultaneous populations of the emitting levels. The intermediate comparison doubles the old signed growth and absorption terms to separate the amplitude convention from remaining Kerr corrections. Its maximum is 53.15% lower than the old result. The Kerr maximum is a further 34.76% lower. These are independently optimized signals.

## Interpretation

The calculation keeps the previous spin 0.69, 20 free-field levels and 59 GW transitions, single-particle seeds, fourth-order GW frequencies, corrected 211 annihilation, SNR 8, detector ring-up veto, one-year cap and Galactic event-rate curves. Each model samples 120 initial couplings and 113 masses between $10^{-14}$ and $1\,M_\odot$. The [reference](../../../data/reference/reach/reduced_escape/free) is the previous reduced free-field calculation. No additional cloud self-gravity is included.

For Kerr, 4,362 trajectories reached $10^9$ yr. The other 9,198 stopped after directly observed recurring bursts. The main plot accepts measured peaks with resolved durations using the same principal cuts as the reference. Later unobserved bursts can alter the maxima. [Completed trajectories only](free_complete.pdf) give a maximum of 20.96 kpc from 644 → 544 at 0.76. This selection removes entire parameter points and cannot estimate their late-time peaks. A single time-limited cell at $\alpha=0.96$, $M=10^{-6} M_\odot$ was rerun from the seed at tighter tolerances, yielding a repeatable burst stop. The coefficient tables include broad damped levels and the GW expressions retain the previous approximations, especially relevant to interpreting high-coupling results.

## Reproduce

After installing the project, redraw from the [saved tables](../../../data/reference/reach/kerr_sr). Append `--no-tex` without LaTeX.

```sh
python3 scripts/figures/reach/plot_kerr_sr.py --output runs/kerr-redraw
python3 rates/kerr_sr/compare.py --output runs/kerr-redraw
```

For new integrations build the [reduced free executable](../../../configs/reach/REDUCED.md) with the updated source and generate the version 5 multipole input bundles. In that environment, with `work` set to a new folder containing `bin` and `inputs`, use

```sh
for model in kerr analytic-number
do
    folder="$work/$model"
    tag=free
    if [ "$model" = analytic-number ]; then tag=number; fi
    python3 scripts/sweeps/reach_grid.py --case free --reduced --sr-model "$model" \
        --inputs "$work/inputs" --bin-dir "$work/bin" --stop-repeated \
        --workers 6 --seconds 3 --output "$folder"
    python3 scripts/reach/summarise_physics_update.py --scan "$folder" --output-dir "$work/tables/$tag"
done
python3 scripts/figures/reach/plot_kerr_sr.py --tables "$work/tables" --output "$work/figures"
```

`--sr-model analytic` remains the native default. Job timing depends on hardware. Check coverage before comparing peaks. The optional `--kerr-table` accepts the output of the grid generator.
