# Detector reach with Bose production and fourth-order energies

[Physics changes and derivation](../../../PHYSICS_UPDATES.md) · [Reproduction guide](../../../configs/reach/ENERGY4.md) · [Summary table](scan_summary.csv)

The comparison uses the previous 127- and 267-line models on the same grids. The three physics changes were applied together. The ratios measure their combined effect. Each detector may select its own channel. The figures keep the SNR threshold at 8, the one-year integration cap and the detector ring-up cut. Curves below $10^{-20}$ kpc are hidden on the distance panels only.

## Updated detector bands

| | 127 lines | 267 lines |
| --- | --- | --- |
| Interacting | [Detector reach](interacting-multipole/channel_optimised_reach.pdf) · [Table](interacting-multipole/by_mass.csv) | [Detector reach](interacting-all-leading/channel_optimised_reach.pdf) · [Table](interacting-all-leading/by_mass.csv) |
| Free field | [Detector reach](free-multipole/free_field_channel_reach.pdf) · [Table](free-multipole/by_mass.csv) | [Detector reach](free-all-leading/free_field_channel_reach.pdf) · [Table](free-all-leading/by_mass.csv) |

## Grid maxima

| Case | Lines | Peak transition | $M_0/M_\odot$ | $\alpha_0$ | Before (kpc) | Updated (kpc) | Change |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [Interacting](interacting-multipole/comparison.pdf) | 127 | 544 → 322 | 1 | 0.38 | 96.76 | 115.93 | +19.8% |
| [Interacting](interacting-all-leading/comparison.pdf) | 267 | 544 → 322 | 1 | 0.38 | 96.76 | 115.93 | +19.8% |
| [Free](free-multipole/comparison.pdf) | 127 | 422 → 322 | 0.13335 | 0.19 | 6,038.37 | 6,972.96 | +15.5% |
| [Free](free-all-leading/comparison.pdf) | 267 | 422 → 322 | 0.13335 | 0.19 | 3,842.42 | 6,762.12 | +76.0% |

All four maxima come from runs that reached one billion years. They survive the completed-only selection. Repeating them with tenfold tighter solver tolerances and fivefold finer output changes the reach by less than 0.1%. The winning detector at the global maxima is LIGO O4a. No maximum reaches the abundance-limited one-event-per-year radius.

* The self-interacting maximum at $f_a=10^{16}$ GeV shifts from $\alpha_0=0.34$ to 0.38. Its 127-line signal peaks 18.39 years after merger at 67.86 Hz. The strain at 1 kpc is $1.045\times10^{-23}$ and the amplitude width is 2.94 days. Restricting the initial coupling to $0.04\leq\alpha_0\leq0.35$ gives 113.76 kpc. The full-grid maximum is conditional on the inherited SI rate-table cutoffs.
* For free axions the 127-line winner remains $422\to322$. With 267 lines this transition replaces $522\to322$. The two calculations differ in when the states coexist. Although each maximum increases, the reach decreases at most sampled masses.
* The model is a small-$\alpha$ expansion. In particular, formal level reversals in the high-$\alpha$ tail test the code's direction convention, and are not robust relativistic predictions.

## Numerical coverage

| Case | Target reached | Total points | Winning runs complete | Median new/old ratio |
| --- | ---: | ---: | ---: | ---: |
| Interacting 127 | 1,390 | 3,217 | 72/113 | 1.0007 |
| Interacting 267 | 1,601 | 3,217 | 79/113 | 1.0007 |
| Free 127 | 2,963 | 13,560 | 66/113 | 0.7455 |
| Free 267 | 5,621 | 13,560 | 112/113 | 0.7472 |

Open markers flag winners measured before a stop. Stopping a run leaves later peaks unknown. Changes in the median include changes in the measured windows. The adaptive SI grid also has variable density in mass. Only three masses sample all 480 pairs of $\alpha_0$ and $f_a$. The [saved tables](../../../data/reference/reach/energy4/) include coverage for each run and completed-only rankings. Peak strain tables are retained locally for the full scans. The validation archive also holds representative population histories.

## Checks on the occupation floor and oscillations

[Floor sensitivity](sensitivity.csv) · [Damping check](damping_check.pdf)

In the $10^{-6}M_\odot$, $\alpha_0=0.10$, $f_a=10^{16}$ GeV example, the old simulation stopped at 3.10 years. The updated calculation passes through the damped oscillations and reaches $10^9$ years. The figure shows the directly integrated transient and the measured peak-to-trough changes of $211$. Only excursions above the monitor threshold are logged.

For the 127-line self-interacting example at $\alpha_0=0.19$, the first recorded rebound occurs near 44,416 yr for floors $10^{-95}$, $10^{-150}$ and $10^{-230}$. This measures the first logged recovery in any level, not the first crest in a prescribed state. At $\alpha_0=0.30$ with a free field, the first rebound occurs near 109.79 Myr for the two deepest floors. Raising the floor to $10^{-95}$ moves it to 90.74 Myr. A sufficiently high imposed floor can still dominate a physical source. For interacting $\alpha_0=0.30$, the later burst-stop time changes substantially with floor even though the highest transition peak is much more stable. Individual late burst periods should not be treated as converged merely because the leading reach is stable.
