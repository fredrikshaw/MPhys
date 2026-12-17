# Detector reach with the 211 curvature correction

[Rate and references](../../../PHYSICS_UPDATES.md#4-curvature-in-the-scalar-211-annihilation-line) · [Reproduction](../../../configs/reach/CURVATURE211.md) · [All maxima and checks](scan_summary.csv) · [Earlier flat 211 results](../energy4/README.md)

The two scans for each network use identical initial parameters and transition coefficients. In the new calculation the leading Schwarzschild 211 annihilation flux is used in both the population equations and the GW amplitude. The initial spin is 0.69 and the 28 co-rotating states with $m=\ell$ through $n=8$ are evolved with four additional closure states. The free field spans 120 initial couplings from 0.01 to 1.20 at each of 113 masses. For self-interactions the same 3,217 sampled triples are used, with $f_a$ from $10^{13}$ to $10^{16}$ GeV in decade steps. This is a discrete search. Most interacting masses have incomplete sampling of the parameter plane.

## Measured reach

Every distance is in kpc at SNR 8. The shorter of the amplitude FWHM and one year is used for integration. The detector ring-up cut is applied separately. Each maximum is taken over detectors, channels, masses and available parameters. The completed-only column requires the full $10^9$ yr even when the measured signal ended earlier.

| Model and bands | Comparison | Previous | Updated | Updated channel | Initial $\alpha$ | Completed only | Tighter solver |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| [Free 127](free-multipole/free_field_channel_reach.pdf) | [Before and after](free-multipole/comparison.pdf) | 6,972.96 | 187.13 | 544 → 322 | 0.61 | 9.40 | 186.94 |
| [Interacting 127](interacting-multipole/channel_optimised_reach.pdf) | [Before and after](interacting-multipole/comparison.pdf) | 115.93 | 115.93 | 544 → 322 | 0.38 | 115.93 | 115.93 |
| [Free 267](free-all-leading/free_field_channel_reach.pdf) | [Before and after](free-all-leading/comparison.pdf) | 6,762.12 | 349.58 | 544 → 433 | 0.78 | 348.05 | 354.41 |
| [Interacting 267](interacting-all-leading/channel_optimised_reach.pdf) | [Before and after](interacting-all-leading/comparison.pdf) | 115.93 | 115.93 | 544 → 322 | 0.38 | 115.93 | 115.93 |

Both free-field maxima occur before later burst stops. The peak and both half-maximum crossings are resolved in each case. Later peaks cannot be excluded. In the 127-line model the best completed run is the 211 annihilation. In the 267-line model the completed $833\to433$ signal and the $544\to433$ signal from a partial run are close in reach. The latter is sensitive at the percent level to numerical resolution. With a further tenfold tightening, their reaches are 348.05 and 353.37 kpc, respectively.

The 211 approximation is controlled at small $\alpha$. The high-coupling maxima, particularly the free-field $\alpha_0=0.78$ result, also depend on extrapolating the low-order spectrum and multipole model. The interacting maxima depend on the supplied scattering tables and their cutoffs. Neither the old nor the new runs include self-energy shifts. None of the updated measured maxima reaches the abundance-limited one-merger-per-year radius.

Across the 113 masses the interacting envelope changes by less than 0.023% in either network. At the low-mass end of the 267-line free-field comparison, the large ratio reflects a tiny baseline. At $7.50\times10^{-13} M_\odot$ the best signal changes from $311\to211$ at $1.52\times10^{-29}$ kpc to $322\to211$ at $1.64\times10^{-16}$ kpc. The absolute reach remains negligible. The lower edge of the plotted distance range is $10^{-20}$ kpc.

## The 211 line alone

These distances select only 211 annihilations before the detector optimisation. Each linked table lists the old and updated distance by mass, including the peak time, width and stopping status. A missing mass means there is no eligible 211 signal on the sampled grid. The final column gives the median ratio of the best reach **across all channels** at the same mass.

| Network | Old 211 [kpc] | Updated 211 [kpc] | All-channel median ratio |
| --- | ---: | ---: | ---: |
| [Free 127](free-multipole/annihilation_211.csv) | 0.0034204 | 9.3986 | 0.058594 |
| [Interacting 127](interacting-multipole/annihilation_211.csv) | 7.9096e-06 | 0.13943 | 1 |
| [Free 267](free-all-leading/annihilation_211.csv) | 0.0034204 | 9.3986 | 0.046017 |
| [Interacting 267](interacting-all-leading/annihilation_211.csv) | 7.9096e-06 | 0.13943 | 1 |

## Why the free-field maximum falls

![Strain and occupations at the previous 127-line optimum](feedback.png)

[Figure PDF](feedback.pdf) · [Tighter integrations and single-channel controls](feedback.csv)

At the previous optimum ($M_0=0.13335 M_\odot$, $\alpha_0=0.19$, 127 lines), both runs reach a billion years. The peak 211 occupation changes by about 0.1%. The strain at 1 kpc rises from $3.02\times10^{-28}$ to $7.37\times10^{-25}$ and its FWHM falls from 1,894 yr to 1.42 yr. The upper panels use logarithmic time to show the early signal. The lower panels use linear time to show when the higher states grow.

The loss of 322 to the 211 daughter is proportional to $\epsilon_{322}(\epsilon_{211}+\epsilon_1)$. With slow 211 depletion, this drain delays 322, and 422 can extract spin first. Their large populations briefly coexist. Faster 211 annihilation weakens the drain, so 322 grows and spins down the hole before 422 can build up. The maximum $\epsilon_{422}$ falls from 0.172 to $8.7\times10^{-32}$ at this point. The $422\to322$ peak drops from $8.34\times10^{-23}$ to $2.27\times10^{-38}$. In the diagnostic calculation with only $322\to211$ disabled, even the old flat-space model gives a $422\to322$ strain of just $1.54\times10^{-38}$. That channel is enabled in every production run. The example illustrates the competition at one point in the free grid.

## Coverage

| Model and mass table | Reached target | Grid size | Retried | Complete winners / 113 | Largest bosenova ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Free 127](free-multipole/by_mass.csv) | 3,621 | 13,560 | 0 | 93 | n/a |
| [Interacting 127](interacting-multipole/by_mass.csv) | 1,391 | 3,217 | 50 | 72 | 0.1172 |
| [Free 267](free-all-leading/by_mass.csv) | 5,621 | 13,560 | 0 | 96 | n/a |
| [Interacting 267](interacting-all-leading/by_mass.csv) | 1,604 | 3,217 | 35 | 82 | 0.1293 |

The [reference tables](../../../data/reference/reach/curvature211) separate the directly measured peaks from the completed-only selection. Coverage files list the endpoint and reason for every stop. No burst train was averaged or continued by extrapolation. A measured ratio below unity only tests the bosenova criterion during the resolved interval.
