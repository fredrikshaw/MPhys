# Interacting detector reach with Kerr superradiance

[Detector bands](interacting_kerr.pdf) · [Comparison with analytical rates](reach_comparison.pdf) · [Fixed decay constants](by_decay_constant.pdf) · [Free and interacting fields](field_comparison.pdf) · [Results by mass](reach_by_mass.csv) · [Reproduction guide](../../../configs/reach/INTERACTING_KERR.md)

The best reach is **115.72 kpc** for the $544\to322$ transition in LIGO O4a at $M_0=1\,M_\odot$, $\tilde a_0=0.69$, $\alpha_0=0.38$ and $f_a=10^{16}$ GeV. The previous analytical growth model gave 115.93 kpc at the same point. The peak strain at 1 kpc increases from $1.0453\times10^{-23}$ to $2.8034\times10^{-23}$ and the full width at half maximum decreases from 0.008039 yr to 0.001114 yr. The two changes nearly cancel in the detector reach. The new peak occurs after 2.57 yr, compared with 18.39 yr previously. The GW frequency changes from 67.863 to 67.856 Hz.

## Dependence on coupling

Each line below is optimised independently over 113 masses, 120 values of $\alpha_0$, all retained GW channels and the detector set. The old and new calculations use the same signed absorption, 29-level basis, 100 transitions, 25 annihilations, four updated escape coefficients, SNR threshold of 8, ring-up veto and one-year observation cap. The real Kerr frequency enters the SR horizon flux. GW frequencies and the other kinematic factors retain the same fourth-order prescription. No gravitational self-scattering was added.

| $f_a$ [GeV] | Previous [kpc] | Kerr [kpc] | Change | Winning Kerr transition | Kerr $M_0/M_\odot$ | Kerr $\alpha_0$ |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| $10^{13}$ | 0.0005924 | 0.001101 | +85.9% | $433\to211$ | 0.422 | 0.18 |
| $10^{14}$ | 0.05923 | 0.11008 | +85.9% | $433\to211$ | 0.422 | 0.18 |
| $10^{15}$ | 5.841 | 9.923 | +69.9% | $433\to211$ | 0.562 | 0.18 |
| $10^{16}$ | 115.934 | 115.716 | −0.19% | $544\to322$ | 1 | 0.38 |

The first two Kerr maxima precede recurrent bursts. The $10^{15}$ GeV peak and both half-height crossings were measured before a wall-time stop. A tighter repeat found the same reach to within 0.001% before a step limit. The $10^{16}$ GeV optimum is from a run that reached $10^9$ years. These are the largest measured signals. Later peaks in partial histories remain unknown. See [fixed-coupling maxima](../../../data/reference/reach/interacting_kerr/fixed/peak_reaches.csv) and [tighter repeats](../../../data/reference/reach/interacting_kerr/checks/tight_checks.csv).

## Changes across masses

The median absolute change in the best reach is 1.68%. The change reaches 10% at 42 of 113 masses and the winning channel changes at 19. The largest decrease is 58.4% at $0.178\,M_\odot$. The largest increase is 54.8% at $4.22\times10^{-12}\,M_\odot$. The best reach remains at least a factor of about 666 below the solid one-event-per-year merger radius.

Eight old integrations ended at their time budget at points selected by the new scan. They were repeated with more time. Two reached the target and six later hit the step budget. At $1.78\times10^{-12}\,M_\odot$ this changed an apparent 7.32-fold increase to a 1.50-fold increase. The [primary comparison](kerr_vs_previous/by_mass.csv) uses the longer reference histories. The [unchanged archive comparison](kerr_vs_archived/by_mass.csv) and [effect of retries alone](reference_retries/by_mass.csv) are separate.

The [normalization control](normalization_check.pdf) uses the 3,217 historical parameter triples, plus a separate check at the [113 selected points](../../../data/reference/reach/interacting_kerr/checks/count/comparisons.csv). Doubling the old signed formula accounts for the distinction between amplitude and occupation growth. The maximum for that control is 115.84 kpc. The [32-level check](../../../data/reference/reach/interacting_kerr/checks/full/comparisons.csv) restored all levels at the 113 Kerr winners. The largest change in reach was 0.0145% or less and every winning channel was unchanged. This tests the selected parameters only.

## Limits and numerical checks

* [Stopping conditions](stopping_conditions.pdf) are recorded for all 54,240 Kerr runs. Of these, 24,419 reached $10^9$ years, 23,007 stopped at recurrent dynamics, 5,721 reached numerical or time limits and 1,093 reached the estimated bosenova threshold. No missing intervals were filled by averaging or extrapolation. Of the 113 mass-wise maxima, 51 came from completed histories and 62 from recurrent histories.
* The [completed-only plot](interacting_complete.pdf) retains the global optimum. The [common complete comparison](common_complete/by_mass.csv) uses the 21,026 parameter triples that reached the target in both models. At 110 masses both models have eligible signals in that subset.
* All 1,093 threshold cases were excluded from the reach calculation. [Tighter integrations](../../../data/reference/reach/interacting_kerr/checks/thresholds.csv) reproduced the same trigger in the $988$ closure state. All were at $\alpha_0\ge1.07$ and $M_0\le3.17\times10^{-9}M_\odot$. All also carried the broad-level warning in the escape calculation. These are limits of the perturbative population model. No collapse was simulated.
* Removing the 2,802 trajectories touching a real-frequency fallback leaves the best reach unchanged at every mass. Some individual detector results change. The [stricter screen](interacting_screened.pdf) gives 84.32 kpc from $644\to322$ at $\alpha_0=0.30$, because the 0.38 optimum has a sensitivity flag. For the main winners, 97 were unflagged and 16 were sensitive. None used a broad-level or real-frequency fallback coefficient.
