# Detector reach with self-interacting axions

The maximum reach increases from 12.81 to 96.76 kpc on the original self-interacting parameter grid. All four grid maxima below occur in completed runs at $M_{\rm PBH}=1\,M_\odot$, $f_a=10^{16}$ GeV and use the LIGO O4a response. This mass is the upper boundary of the scan.

| Model | Winning line | Initial $\alpha$ | Reach (kpc) | Relative to original maximum |
| --- | --- | ---: | ---: | ---: |
| Original 56 | $422\to322$ | 0.37 | 12.8067 | 1 |
| Same 56 recomputed with the mass quadrupole | $422\to322$ | 0.37 | 6.4150 | 0.501 |
| 126 mass quadrupoles plus $322\to211$ | $544\to322$ | 0.34 | 96.7564 | 7.555 |
| All 267 leading pairs | $544\to322$ | 0.34 | 96.7564 | 7.555 |

[127-line detector bands](channel_optimised_reach.pdf) · [Comparison](interacting_reach_comparison.pdf) · [267-line detector bands](all_leading/channel_optimised_reach.pdf) · [Broader comparison](all_leading/interacting_reach_comparison.pdf)

## Why the reach increases

The 127-line maximum is 15.08 times the maximum obtained by recomputing the old 56 pairs alone. The $544\to322$ transition was absent in the former same-$\ell$ implementation. With self-interactions, both clouds were already present simultaneously. At the new optimum the maximum $\epsilon_{544}\epsilon_{322}$ changes from $1.8136\times10^{-9}$ in the original evolution to $1.8167\times10^{-9}$ in the 127-line evolution, just 0.17%. Opening this radiation channel therefore matters far more at this point than the change of the occupations. The ensemble of other lines can still affect other parameters.

At 1 kpc the winning signal peaks at $h=8.8643\times10^{-24}$, 28.04 yr after the start. Its peak frequency is 45.13 Hz and its amplitude FWHM is 0.01218 yr, about 4.45 days. The previous winning line had $h=1.4690\times10^{-25}$ at 39.76 Hz and a duration of about 1,507 yr. The previous line benefits from the full one-year integration, whereas the new one is limited by its shorter duration. A tenfold tighter solver tolerance and fivefold finer output spacing give 96.7553 kpc at the new optimum, a change of about 0.0011%.

At $1\,M_\odot$ the abundance-limited radius is 77,026 kpc. The closest approach anywhere on the new grid is 0.126% of the radius at the same mass. Both calculations therefore remain well below the one-event-per-year curve in the adopted merger model.

## How far the result generalises

The strongest eligible signal improved at 98 of 113 masses and weakened at 15. The median ratio of new to previous reach at fixed mass is 5.65. Both expanded calculations selected $f_a=10^{16}$ GeV for every overall winner. The 127-line calculation selected $433\to211$ at 61 masses, $766\to644$ at 18 and $544\to322$ at 12. The 267-line envelope selected the same channels and differed by less than 0.001% at every mass. Individual detector bands are more sensitive. Of the 863 detector–mass combinations with eligible peaks in both expanded scans, 23 upper edges differed by over 10% when measured relative to the 267-line value. Lower edges depend particularly strongly on the available weak signals.

**Sampling matters.** The previous adaptive design supplies 3,217 combinations of $\alpha$, $f_a$ and mass. Only $10^{-11},10^{-6},1\,M_\odot$ have all 480 combinations of coupling and alpha. The main figures compare the same sampled points. In a separate direct test, 41 additional combinations from neighbouring mass winners were evaluated at 35 masses. These increased the updated reach at ten masses and left the overall maximum unchanged. At $1.33\times10^{-4}\,M_\odot$, for example, the sampled reach increased from $8.63\times10^{-5}$ to $1.82\times10^{-2}$ kpc when $\alpha=0.02$ was added. That point uses a peak measured before a burst stop. Sharp dips should not be interpreted as intrinsic gaps in detectability.

**The main comparison includes measured partial intervals.** The detector reach uses SNR 8, a one-year cap and a ring-up veto. An endpoint maximum is excluded. A missing half-height crossing is accepted only if the observed width already establishes the one-year cap. No bursts were averaged or extrapolated. Open symbols indicate a winning source with a partial time series. Of the 113 winners, 47 come from complete histories for 127 lines and 64 for 267 lines. All other winners in those two envelopes precede a repeated-burst stop.

| New network | Reached $10^9$ yr | Burst or oscillation stops | Time or progress limits | Completed by both old and new at $10^9$ yr |
| --- | ---: | ---: | ---: | ---: |
| Recalculated 56 | 1,797 | 1,240 | 180 | 1,793 |
| 127 | 1,153 | 1,892 | 172 | 1,145 |
| 267 | 1,290 | 1,744 | 183 | 1,286 |

Requiring completed runs on both sides retains the same overall maxima. It also changes the candidate pool. Such a restricted envelope should not be treated as a fully evolved version of the interrupted runs. No new run reached the code's single-level bosenova threshold over its measured interval. The largest ratios were 0.245 for 127 lines and 0.137 for 267 lines. This diagnostic does not test all sources of nonperturbative corrections.

**Rate validity.** The comparison retains the earlier hydrogenic spectrum, signed horizon rates, self-interaction table boundaries and strain convention. At the new optimum, only one of the 2,934 scattering channels starts below its grid and none above. At the previous optimum, 1,913 channels start above their grids and are set to zero. At $\alpha=0.01$ and 0.02 all scattering channels start below their grids and are extrapolated. Coverage is evaluated at the time-dependent $\alpha$. Quantitative conclusions in those regimes are conditional on this prescription. The comparison tests the effects of changing the GW network within this model.

[By mass](by_mass.csv) · [By detector and mass](by_detector.csv) · [Numerical summary](summary.json) · [267-line table](all_leading/by_mass.csv) · [Sampling checks](../../../data/reference/reach/interacting-multipole/checks/) · [Rate derivation](../../../rates/gw/DERIVATION.md) · [Reproduction guide](../../../configs/reach/INTERACTING_MULTIPOLES.md)
