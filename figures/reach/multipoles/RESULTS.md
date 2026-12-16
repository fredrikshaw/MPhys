# Free-field detector reach with multipole transitions

The maximum computed reach moves from 0.234 kpc to 6.04 Mpc when the 56 original same-$\ell$ rates are replaced by the 126 hydrogenic mass quadrupoles and the leading $322\to211$ line. The increase is strongly dependent on the included transitions. Adding the rest of the leading odd-parity terms gives 3.84 Mpc and selects a different line. These are optimistic grid maxima under the original detector assumptions. Neither reaches the abundance-limited one-event-per-year radius.

[Updated detector bands](free_field_channel_reach.pdf) · [Comparison with the previous calculation](free_reach_comparison.pdf) · [Broader network](all_leading/free_field_channel_reach.pdf) · [Broader network comparison](all_leading/free_reach_comparison.pdf)

## What changed

All cases keep the original initial spin 0.69, free field, signed horizon rates, one-axion seeds, $n\le8$ with $m=\ell$ and four closure modes, and the same annihilation model. The grid has 120 alpha values from 0.01 to 1.20 and 113 masses from $10^{-14}$ to $1\,M_\odot$. Both annihilations and transitions compete. At each mass and for each detector, the best channel and alpha determine the upper edge. For that channel the minimum eligible reach over alpha determines the lower edge. The envelope in the comparison figure selects the best detector too.

| Transition network | Best channel | Initial alpha | Mass in solar masses | Reach in kpc |
| --- | --- | ---: | ---: | ---: |
| Previous 56 lines | 644 → 544 | 0.75 | 1.000 | 0.23383 |
| Same 56, recalculated | 644 → 544 | 0.75 | 1.000 | 0.47244 |
| 126 mass quadrupoles and 322 → 211 | 422 → 322 | 0.19 | 0.13335 | 6038.37 |
| All 267 leading pairs | 522 → 322 | 0.18 | 0.13335 | 3842.42 |

All four maxima use the LIGO O4a response and come from runs that reached $10^9$ years. The 127-line peak occurs at 1,920 yr, at 38.05 Hz, with $h_{\rm peak}(1\,{\rm kpc})=7.27\times10^{-23}$ and an amplitude FWHM of 1.655 yr. The 267-line peak is at 46.75 Hz, with $h_{\rm peak}=3.81\times10^{-23}$ at 1 kpc and FWHM 5.344 yr. Both reach the one-year exposure cap. Repeating the winning integrations with a tenfold tighter relative tolerance and fivefold finer sampling changed the strains by 0.022% and 0.0064% respectively.

The ratio of the 127-line and historical grid maxima is 25,824. They occur at different masses. At the same mass of $0.13335\,M_\odot$, the historical envelope was 0.04164 kpc and the recalculated 56-line control gave 0.08411 kpc. The 127-line reach at that mass is 145,023 times the original reach, or 71,792 times the control. At $10^{-6}\,M_\odot$ the increase is much smaller, from $2.96\times10^{-7}$ to $4.78\times10^{-6}$ kpc, a factor of 16.1. The closest approach to the solid event-radius curve is at $0.1\,M_\odot$, where the 127-line reach is 13.1% of that radius. The broader model reaches at most 8.20% of its corresponding event radius.

## Why the strongest line changes

The $422\to322$ line was already in the original basis. Its power depends on coexistence of the two clouds. The new $322\to211$ channel depletes $322$ while $211$ is abundant. This delays the growth of $322$ and allows $422$ to populate. Once $211$ is reabsorbed, a substantial $422$ cloud overlaps the growing $322$ cloud. At the winning point the peak occupation product $\epsilon_{422}\epsilon_{322}$ in the first 3,000 yr changes from about $3.13\times10^{-34}$ with mass quadrupoles alone to $5.94\times10^{-3}$ with $322\to211$ included. The high strain is a consequence of this population transfer. At fixed populations the recalculated same-$\ell$ rates are generally smaller than the previous rates.

That mechanism depends on which competing losses are present. A diagnostic addition of $422\to211$ alone to the 127-line network reduces the $422\to322$ peak at the same parameters from $7.27\times10^{-23}$ to $5.70\times10^{-37}$. In the 267-pair calculation the strongest signal instead involves the next radial state. The 127-line answer should be treated as a channel-truncation study. The broader calculation also has finite basis and multipole cutoffs. Neither establishes convergence to the complete relativistic result.

## Observation limits

The SNR threshold is 8. Effective observation time is the shorter of one year and the contiguous amplitude FWHM. Signals shorter than ring-up are excluded. Missing half-height crossings are accepted only if the measured duration already establishes the one-year cap and the peak lies inside the measured interval. No later bursts are extrapolated.

* **127 lines.** Of 13,560 runs, 3,603 reached the target and 9,957 stopped at a repeated burst pattern. The strongest eligible signal is $422\to322$ at 110 of 113 masses and $544\to322$ at three. At 77 masses the best signal comes from a complete integration, at 36 from a partial one. The open circles on the comparison figure identify the latter. Requiring only completed runs leaves the same overall peak but drops 11 masses with no eligible signal.
* **267 lines.** Of 13,560 runs, 5,723 reached the target, 6,263 stopped at repeated bursts and 1,574 at smaller sustained oscillations. At 112 masses the best signal comes from a completed integration. The remaining peak is from a partial interval. The stopping criteria differ between the sensitivity scan and the primary scan, so endpoint counts alone cannot be interpreted as a physical burst-rate measurement.
* **Recalculated 56 lines.** All 13,560 runs reached the target, including 60 retried with a more conservative integration restart.

The reported comparisons use the largest directly measured, eligible peaks. A stopped model can produce a larger peak later. A missing signal means no eligible measurement in the scanned interval. The [derivation](../../../rates/gw/DERIVATION.md) gives the amplitude convention and rate assumptions. The [reproduction guide](../../../configs/reach/MULTIPOLES.md) explains the numerical cuts and archive layout.

[Per mass](by_mass.csv) · [Per detector and mass](by_detector.csv) · [Summary](summary.json) · [Broader model by mass](all_leading/by_mass.csv) · [Broader model per detector](all_leading/by_detector.csv)
