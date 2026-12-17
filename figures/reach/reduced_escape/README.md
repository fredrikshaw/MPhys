# Detector reach with reduced level sets

The [free-field](free.pdf) and [interacting](interacting.pdf) figures use initial spin 0.69. The [comparison figure](reach_changes.pdf) shows the maximum over detectors. On its lower row, each colour gives the percentage change from the preceding calculation in the legend. The free-field axis is linear. The interacting axis is symmetric logarithmic near large changes. [One row per mass](by_mass.csv) gives the numerical results. [Reproduction guide](../../../configs/reach/REDUCED.md).

## What changed

The reference is the 127-transition calculation with fourth-order energies, Bose production and the leading curvature correction to the 211 annihilation rate. The same SNR threshold of 8, ring-up veto, one-year observing cap, Galactic density enhancement and abundance bounds apply throughout. Band maxima are independently optimised for each detector and mass. Minima use the same channel as that detector's maximum.

| Comparison | Median absolute change in best reach | Largest absolute change | Masses changing by at least 10% |
| --- | ---: | ---: | ---: |
| Free, 32 to 20 levels, 13,560 matched cells | 0.0206% | 0.9853% | 0/113 |
| Interacting, 32 to 29 levels, 3,217 matched cells | 0.000223% | 0.0321% | 0/113 |
| Four updated escape rates, 29 levels, same 3,217 cells | 0.00167% | 177.87% | 12/113 |
| Expanding from 3,217 to 54,240 interacting cells at fixed rates | 0% | 19,876.94% | 33/113 |
| Interacting, full original model to reduced dense scan | 4.73% | 19,876.94% | 45/113 |

The original grid received the same time-limit checks before this comparison. Relative to the untouched archived interacting figure, 46/113 masses change by at least 10%. At $2.37\times10^{-12} M_\odot$ a timed-out reference integration stopped just before a winning peak. The longer rerun recovered it.

The two primary maxima use LIGO O4a and the $544\to322$ transition at $1\,M_\odot$. The free maximum is 186.98 kpc at $\alpha_0=0.61$, compared with 187.13 kpc previously. The interacting maximum is 115.93 kpc at $\alpha_0=0.38$, $f_a=10^{16}$ GeV. Updating the four rates changes that maximum by 0.00015%, below the resolution of the numerical checks. Even the best free and interacting reaches are respectively factors of approximately 412 and 664 below the solid one-event-per-year curve at their closest relative approach.

## Interpreting the changes

* The chief effect at $1.78\times10^{-12} M_\odot$ is a change in duration. At $\alpha_0=0.02$, $f_a=10^{16}$ GeV, the $433\to211$ peak strain falls by 3.4%, while its FWHM increases by a factor of 8.27. DALI II reach increases from $1.58\times10^{-15}$ to $4.38\times10^{-15}$ kpc. Matched time intervals and tighter solver tolerances reproduce the effect in both bases.
* At $1.33\times10^{-4} M_\odot$, the expanded scan finds the same transition and coupling in the LIGO band. The best reach increases from $9.25\times10^{-5}$ to $1.85\times10^{-2}$ kpc, a factor of 199.77. The old search omitted this combination. Repeating this exact parameter point with the previous scattering rates gives $1.99\times10^{-2}$ kpc, so the rate change alone reduces the reach there by 6.9%.
* The matched comparisons are in [free reduction](free_reduction/by_mass.csv), [interacting reduction](interacting_reduction/by_mass.csv), [scattering](scattering_change/by_mass.csv) and [sampling](extra_sampling/by_mass.csv). The 54,240-point calculation used the new rates. The old-rate comparison uses the original 3,217 cells and dedicated checks at the new winners. There was no independent 54,240-point optimisation with old rates.
* Restoring all 32 levels at the updated winning parameters for each of the 113 masses changed the best distance at those fixed parameters by at most 0.019%, with no change in the winning channel. This checks each winner, without reoptimising all 54,240 cells in the full basis. A particular weak detector line can be lost on removing a level. In the Holometer comparison at $5.62\times10^{-5} M_\odot$, the two burst stops selected different peaks. A common 800-year window recovered agreement in the $866\to544$ duration-weighted strain.

## Domain and stopping checks

The updated rates apply only to four quartic escape channels. The code still uses the original coefficients for the other 2,176 interacting channels. The escaping particle is an axion. A zero from a closed channel and a failed wave boundary condition are handled separately.

* At least one real-frequency estimate was needed along 2,331 trajectories. [Excluding these cases](excluding_stationary/by_mass.csv) leaves all 113 best-over-detectors reaches unchanged. Four individual detector maxima change, with the largest effect on MADMAX. This comparison concerns the upper envelope. The width of a detector band can also change.
* The [screened scan](screened.pdf) retains 13,200 trajectories passing all four local checks over their measured interval. Its maximum is 84.41 kpc from $644\to322$ at $\alpha_0=0.30$. The stricter cut removes the 0.38 optimum. At that optimum direct variations of extraction radius, numerical resolution and the real-frequency prescription give less than 0.001% spread in reach. Of the 113 main interacting winners, 108 are unflagged and five are sensitive. No winner uses the real-frequency fallback or a broad-state coefficient.
* In the free grid, 3,621 histories reach $10^9$ yr and 9,939 stop at repeated bursts. The global winning peak is resolved on both sides before a burst stop. Restricting to completed histories gives a maximum of 9.40 kpc. The interacting grid has 24,616 histories reaching $10^9$ yr, 25,582 stopping at recurrent dynamics and 4,042 stopping at time or solver limits. After retries, the 113 interacting winners comprise 62 completed histories and 51 ending in repeated bursts. Its global maximum is from a completed run.
* No bursts have been averaged and no missing late peaks have been inferred. The completed-history selection changes both the set of available parameters and its maximum. A partial maximum may be exceeded at later times. A mode missing from the underlying 32-state model cannot be tested by a reduction within that model.
