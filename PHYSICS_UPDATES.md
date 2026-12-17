# Changes to the population and strain calculations

Updated 17 December 2026 on `paper-development`. The earlier 127- and 267-line results at `728c952` remain the comparison baseline. The calculations below keep the original 32-level basis, including four closure states, for the $n_{\max}=8$ scans. [Transition integrals and normalization](rates/gw/DERIVATION.md).

## 1. Continuous production into a depleted state

An initial seed sets the starting population. A spontaneous source can also repopulate a state after depletion. Following [Benabou, Appendix A, Eq. (A6) and footnote 31](https://arxiv.org/pdf/2612.23131#page=29), write $\epsilon_i=N_i/(GM_0^2)$, $\epsilon_1=1/(GM_0^2)$ and $\tau=\mu t$, with $\hbar=c=1$. One quantum retains the same weight as the black hole evolves.

For a GW transition from upper level $u$ to lower level $d$, apply the flux $F=T_{ud}\epsilon_u(\epsilon_d+\epsilon_1)$ once as a loss and once as a gain. Its contribution to the logarithmic drift of $d$ is $T_{ud}\epsilon_u(1+\epsilon_1/\epsilon_d)$. The new diagonal Jacobian entry is $-T_{ud}\epsilon_u\epsilon_1/\epsilon_d$. Both strain and emitted flux use the enhanced product. The detector calculation retains its original one-particle cut for each participating state. A spontaneous occupation source alone does not establish a coherent classical wave.

For quartic scattering $i+j\to k+X$ the forward event rate is $C\epsilon_i\epsilon_j(\epsilon_k+\epsilon_1)$. Both losses, the bound-state gain and the horizon exchange use this same event count. A repeated incoming state receives both losses. The correction is used for escape channels and for horizon channels with $m_X=0$. For $m_X\ne0$ the horizon table specifies a signed net response, not the separate quantum coefficients of the two directions. Those terms retain their classical occupation factors. Adding a blanket source with a negative coefficient could remove particles from an empty state.

Annihilation has no final bound daughter. The original one-axion initialization and signed linear superradiant growth are retained. These changes reduce a known dependence on the log-occupation floor without guaranteeing convergence in every mode. Explicit mass-independent experiments without a physical mass have no defined one-quantum scale and retain the stimulated-only convention. Archives carry their physical settings. Use the original code revision for old native restart checkpoints.

## 2. Let damped oscillations settle

The solver measures crest-to-trough excursions in $\ln N$ in accepted states. It continues integrating if the median excursion in the last third of the window is more than 1% smaller than in the first third, or if the last three amplitudes decrease successively by more than 0.5% in total. This also applies to each participating mode in the multilevel guard. The test uses excursions to distinguish a falling amplitude from a drifting mean. It is a numerical heuristic, not a proof of asymptotic stability.

Time steps, the adaptive integrator and all population terms stay active throughout damping. No oscillation is averaged or extrapolated. Repeated undamped bursts, bosenova thresholds and resource limits can still yield a partial run, which carries its own reason and last time. A deliberate first-rebound diagnostic (`stop`) remains available. See [Cannizzaro, Spieksma and Witte, Fig. 11](https://arxiv.org/pdf/2611.15865#page=16) for why sensitivity to additional channels matters.

## 3. Scalar bound energies through fourth order

In the notation of [Baumann et al., Eqs. (2.28)–(2.29)](https://arxiv.org/pdf/1908.10370#page=13), $q=M/M_0$ and $\alpha=\alpha_0q$. The dimensionless real energy of a scalar mode is

$$
E_{n\ell}=\frac{\omega_{n\ell m}}{\mu}
=1-\frac{\alpha^2}{2n^2}+
\frac{\alpha^4}{n^4}\left(\frac{15}{8}-\frac{3n}{\ell+1/2}\right).
$$

The spin-dependent hyperfine term starts at order $\alpha^5$. There are no self-energy shifts. The expansion is a small-$\alpha$ approximation. The high-$\alpha$ tail of the historical grid is useful for comparison but has no guaranteed relativistic accuracy.

* Superradiance uses $m\Omega_H-\omega_{n\ell m}$ with its sign intact. Energy transfer through the horizon uses $\omega$ per particle and angular momentum transfer uses $m$. The native solver tracks the spin residual relative to the nearest individual energy threshold, including its derivative as the mass changes.
* Scattering uses $\omega_i+\omega_j-\omega_k$ for horizon energy and the signed nonzero-$m_X$ margin. The original scattering tables and their interpolation boundaries are retained. This does not recalculate their microscopic overlap integrals or resonance widths.
* Annihilation uses $2\omega_i$. For fixed tabulated annihilation power the loss rate is rescaled by the inverse frequency. Transitions use $|\omega_i-\omega_j|$. A reversal of the signed splitting swaps which state receives the Bose term. The original pairs are retained and no new same-$n$ lines are assumed.
* The quadrupole and octupole phase-space factors scale as the fifth and seventh powers of the splitting in the rate, from [Cannizzaro et al., Eqs. (C14)–(C18)](https://arxiv.org/pdf/2611.15865#page=28). This evaluates the leading multipole formulas at the corrected frequency, without claiming a complete fourth-order correction to the radiative amplitudes. The physical rest mass $\mu$ still sets $\alpha$ and converts the time coordinate.

The native version-4 input stores leading Bohr coefficients plus a per-transition octupole fraction. The instantaneous frequency factors are applied analytically after interpolation, including near a zero of the splitting. Regenerate inputs and rebuild executables together. `--historical` on the input generator is for recovering the previous tables for archive analysis.

## 4. Curvature in the scalar 211 annihilation line

The leading flat-space source for the $211$ pair cancels. For this pair alone we use the **total radiated power** from [Brito, Cardoso & Pani (2015), Eq. (13) and Appendix A](https://arxiv.org/pdf/1411.0686#page=6). At leading order the mass in the level is $\mu N_{211}$, $r_g=GM$ and $\alpha=\mu r_g$. Thus

$$
P_{211}=\frac{K}{G}\left(\frac{\mu N_{211}}{M}\right)^2\alpha^{14},
\qquad K=\frac{484+9\pi^2}{23040}=0.02486226\ldots,
\qquad
\frac{P_{211}}{N_{211}^2}=K\,G\,\frac{\alpha^{16}}{r_g^4}.
$$

One graviton of energy $\Omega_{211}=2\omega_{211}$ removes two axions. Consequently $-\dot N_{211}|_{\rm ann}=2 P_{211}/\Omega_{211}$. In the dimensionless evolution this gives

$$
\left.\frac{d\epsilon_{211}}{d\tau}\right|_{\rm ann}
=-\gamma_{211}\epsilon_{211}^2,\qquad
\gamma_{211}=\frac{K\alpha_0^{14}q^{12}}{1-\alpha^2/8-17\alpha^4/128}.
$$

The denominator uses the same fourth-order energy as the GW frequency. The leading overlap still uses the rest mass. The new coefficient replaces the entire $211$ flat-space loss. Applying the old angular-table conversion to this physical flux would undercount the loss by a factor of four. The other 27 annihilation lines and all transition coefficients retain their original normalisations.

* The [rate implementation](src/pbh_sr/rates/ParamCalculator.py) exposes `power_211_per_n2` for the physical flux per squared occupation. The low-level `calc_total_power_ann` still integrates the original angular tables. The legacy field `P_GW_total` is a number-rate diagnostic. Use $N_{211}^2$ times the new power function for the physical $211$ luminosity.
* Both the loss term and the scan strain $h^2=8(GM_0/d)^2\gamma_{211}\epsilon_{211}^2/(\Omega_{211}/\mu)$ use the same coefficient. All populations must be re-evolved because changing $211$ also changes the stimulated $322\to211$ loss. There is no extra Bose factor for annihilation.
* Native v5 inputs fit the loss with the Bohr divisor, then apply the existing ratio $E_{\rm Bohr}/E_4$ once. Rebuild native binaries and regenerate inputs. Native v4 and archives with no curvature flag retain flat $211$. Use `--flat-211` to compare at fixed spectrum and Bose prescription.

This is a leading small-$\alpha$ Schwarzschild calculation. It can overestimate the Kerr flux at finite coupling, as shown by [Siemonsen, May & East (2023), Fig. 7](https://arxiv.org/pdf/2211.03845#page=10). The formula has no added spin dependence. A useful refinement is a spin- and coupling-dependent Kerr flux with a controlled small-$\alpha$ limit.

## Integration check at the boundary of a scattering table

The newly seeded daughter of a channel that abruptly becomes active can have a very large fractional growth rate while nearly empty. A test at $M_0=10^{-6}M_\odot$, $f_a=10^{16}$ GeV and $\alpha_0=0.71$ stalled near 14,385 years, at $\alpha=0.70799927$, the end of a tabulated grid. Reducing the solver tolerance or the order alone did not resolve the step. When a repeated failed step occurs, the code now limits the first local retry by $10^{-4}/\max_i|d\ln\epsilon_i/d\tau|$. This changes no populations and does not smooth or extrapolate the table. Two tolerance settings subsequently reached $10^9$ years.

## Restart safety

The initial Newton solve of a new integration segment can fail before advancing time. Its output array may then contain trial values, even when local time remains zero. Both native solvers now keep a copy of the input state for that first step and restore it on a rejection at local time zero. The stored population, diagnostics and retry then start from the last accepted values. In a test at $\alpha_0=0.71$, this prevented an unphysical jump in a weakly populated level at the scattering-grid boundary. Failed or interrupted trials are excluded from detector ranking.

## Distance reach before the 211 correction

The [four detector comparisons](figures/reach/energy4/README.md) use these changes together. The scan maxima are 115.93 kpc in the self-interacting networks, 6.97 Mpc in the 127-line free network and 6.76 Mpc in the 267-line free network. The [damping example](figures/reach/energy4/damping_check.pdf) reaches one billion years after the previous stop near year three. The [floor test](figures/reach/energy4/sensitivity.csv) shows that raising the floor can still change when very weakly sourced levels repopulate.

## Detector reach with the 211 correction

[The corrected scans and feedback check](figures/reach/curvature211/README.md) keep the fourth-order spectrum and compare only the change in the 211 loss. At the previous free-field maximum the stronger annihilation depletes the final state of the stimulated 322 to 211 transition. This allows 322 to grow before 422 reaches a large occupation. The peak reach for 211 annihilations alone increases even though the free-field maximum across all channels falls. See [the numerical comparison](figures/reach/curvature211/scan_summary.csv) for the two transition networks and the completed-only results.

## Future work

A useful next test is to derive separate forward and reverse quantum terms for the remaining signed horizon channels and check the convergence of rare repopulation events.[^future]

[^future]: Occupation-dependent energy shifts, cloud self-gravity and a dynamical treatment of near-resonant intermediate modes may change burst timing. Convergence in the number of radial overtones should also be tested independently of convergence in spin.
