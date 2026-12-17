# Quartic axion escape rates in Kerr

[Tables and checks](../../../rates_data/self_interactions/escape_grid/) cover 120 values of $\alpha$ from 0.01 through 1.20 and 100 values of $\tilde a$ from 0 through 0.99. Both steps are 0.01. Each pair has four rows for the processes $322+322\to211+\infty$, $322+544\to211+\infty$, $544+544\to211+\infty$ and $544+544\to311+\infty$. Here $\infty$ denotes an escaping axion. These are quartic contact contributions only. No gravitational self-interaction, interference term or gravitational wave power enters this calculation.

This is a research dataset. The native peak solver uses the original scattering tables by default. The [optional escape grid](../../../configs/reach/REDUCED.md) replaces four rates and adds lower-coupling coverage for evolving black holes. Only the four processes above were recomputed. The extension covers damped levels outside the domain used for the published tables. A converged continued fraction alone does not establish that a rate equation describes a broad resonance.

## Using the results

Read `escape.csv` by `spin,alpha,channel`. `rate` is the dimensionless $\Gamma_{\rm SI}/\mu$ at $f_a=M_{\rm Pl}=1.22\times10^{19}$ GeV, in the normalization of [Axion_SR at d51e07a](https://github.com/SamWitte/Axion_SR/blob/d51e07adbab32eedb1f2d563cb3fe4ded01c46fd/src/solve_sr_rates.jl). Multiply by $(M_{\rm Pl}/f_a)^4$ for the quartic coupling. For the project's populations normalized by the **initial** mass, the native right-hand side uses an additional $q^{-4}$ with $q=M(t)/M_0$ and queries $\alpha(t)=q\alpha_0$. Do not apply these factors twice.

| Status | Rows | Interpretation |
| --- | ---: | --- |
| `stable` | 12,745 | Passed the numerical and profile checks below |
| `sensitive` | 5,795 | A resolution, outer boundary or frequency prescription check changed the rate by more than 10% or was unavailable |
| `broad_or_distorted` | 20,625 | Width relative to binding exceeds the screen or the radial maximum count changed |
| `closed` | 8,470 | The real outgoing energy is at or below the free axion threshold |
| `wkb_unavailable` | 365 | The complex-frequency outgoing WKB boundary has no positive real local momentum squared |

The status applies in order of precedence from closed, unavailable, broad, sensitive to stable. Only `closed` carries a physical zero in the sharp-frequency approximation. `NaN` means unavailable. Retain the masks when interpolating. Do not extrapolate across unavailable or closed samples. Only `stable` is a candidate for routine interpolation and even these flags only test selected sources of error. The 10% thresholds are diagnostic choices. Small imaginary parts below floating-point accuracy in `modes.csv` should never be used as independent superradiance rates.

* `gap` is $GM[\mathrm{Re}(\omega_i+\omega_j-\omega_k)-\mu]$. A positive value permits axion escape.
* `width_binding` is the largest $|\mathrm{Im}\,\omega_b|/(\mu-\mathrm{Re}\,\omega_b)$ over the three participating states. `radial_ok` requires $n-\ell$ interior maxima of $|R|^2$ above $10^{-10}$ of its maximum for each state. Even with a small width, the complex outgoing wave can be sensitive to the extraction radius.
* `stationary_rate` uses only the real part of the outgoing frequency. `outer_rate` increases the extraction radius by 25%. `refined_rate` halves the tortoise-coordinate step and doubles the radial source grid from 1,500 to 3,000 points. Each changes one prescription relative to `rate`. None is used to fill gaps in the main result.

## Method and reproduction

The calculation follows the Kerr Green function approach of [Witte and Mummery](https://arxiv.org/abs/2412.03655) and the later implementation in the pinned upstream solver. The accelerated Julia code tracks each bound radial branch in $\alpha$ from its hydrogenic limit, solving the continued fraction in $\nu=(\alpha^2-2\omega^2)/q_r$, with $q_r=-\sqrt{\alpha^2-\omega^2}$ and $GM=1$. Successive radial series ratios are evaluated backwards. `modes.csv` holds the complex $\nu$, $GM\omega$ and residual for each mode with $m=\ell$. The bound wavefunctions use 2,000 radial samples, 3,000 series terms at most and Klein–Gordon normalization. The angular integrals use 64 Gauss–Legendre nodes and a fixed-parity spheroidal basis. The separation constant uses a sixth-order expansion with the fourth-order term evaluated from the two $\cos^2\theta$ ladder products. This differs slightly from the polynomial printed in the upstream code.

For the outgoing Green function the calculation uses the complex frequency $\omega_i+\omega_j-\omega_k$ as in the upstream solver, the conjugate bound spatial profile for $k$, an ingoing horizon solution and an outgoing WKB boundary. The angular sum includes both allowed partial waves $L=m_i+m_j-m_k$ and $L+2$ for these four triples. A symmetry factor of $1/2$ multiplies the source amplitude for identical incoming modes. The reference code can revert to hydrogenic profiles when a solve fails. The sweep instead follows the same root across the grid and flags distorted profiles.

From the repository root, use Julia 1.10 and Python 3. The grid calculation uses Julia standard libraries. No external checkout is required for this part.

```sh
s=rates/self_interactions/escape_grid
d=rates_data/self_interactions/escape_grid
python3 "$s/verify.py" "$d"
out=$(mktemp -d)
julia -t 5 "$s/mode_grid.jl" "$out/modes.csv"
julia "$s/compare.jl" "$out/modes.csv" "$d/reference.csv" "$out/comparison.csv"
julia -t 5 "$s/sweep.jl" "$out/modes.csv" "$out/escape.csv"
julia "$s/convergence.jl" "$out/modes.csv" "$out/convergence.csv"
python3 "$s/verify.py" "$out"
```

`reference.csv` contains reference values for direct comparison. `comparison.csv` adds the recomputed coefficient and fractional deviations, calculated as computed divided by reference minus one. `compare.jl` solves at the original archive coordinates, using the grid only to initialize the eigenvalue solve.

* The 54 updated values use column two of the three matching `*_LvrHc_SG.dat` files in [the December archive](https://github.com/SamWitte/Axion_SR/tree/d51e07adbab32eedb1f2d563cb3fe4ded01c46fd/src/rate_sve) at spin 0.95, from `scattering_rates_sg_inf_3.tar.xz`. The maximum fractional difference is $7.17\times10^{-7}$ or less. There is no updated reference in that archive for the 311 final state.
* The 60 legacy values use column two of the four `*_LvrHc_.dat` files in `scattering_rates_si.tar.xz`. The median absolute fractional difference is 7.30% and the maximum is 17.0%. These are distinct numerical releases. The legacy comparison is retained as a measure of the difference between releases.
* The 64 direct `gf_radial` evaluations cover all four processes. The maximum fractional difference is $5.05\times10^{-6}$. These checks include $\alpha=0.38$, $\tilde a=0.69$. The physical validity of damped-state kinetics remains a separate question.
* `convergence.csv` repeats 160 channel evaluations with 60,000 continued-fraction steps, 6,000 radial terms and 4,000 bound samples. Of these, 64 were marked stable and their maximum change was 0.0163%. Large changes in some distorted profiles reinforce the need for the mask.

To repeat the direct comparisons, set `AXION_SR` to an upstream checkout at `d51e07adbab32eedb1f2d563cb3fe4ded01c46fd` and instantiate the repository's Figure 5 Julia environment. The wrapper verifies the source digest, works on a temporary copy, imports OrdinaryDiffEq for the Heun solver and initializes the BigFloat residual buffer before automatic differentiation to avoid a fallback with this Julia environment. It writes one comparison per direct reference. Append `1` to run a single check.

```sh
julia --project=julia/figure5/julia_env -e 'using Pkg; Pkg.instantiate()'
julia --project=julia/figure5/julia_env "$s/upstream_check.jl" "$AXION_SR" "$d/reference.csv" "$out/direct.csv"
```

## Sensitivity of the previous transition peak

`peak_check.csv` reports ten directly integrated histories at $M_0=1\,M_\odot$, $\alpha_0=0.38$, $\tilde a_0=0.69$ and $f_a=10^{16}$ GeV. The original run and the four rate prescriptions each reached $10^9$ yr at two solver tolerances. In each trial only these four scattering rates were replaced. The test interpolates log rates in log $\alpha$ and linear spin, explicitly allowing `sensitive` rows in this limited test. All four initial rates have this flag.

For $544\to322$, $h_{\rm peak}(1\,{\rm kpc})\simeq1.04533\times10^{-23}$, $f\simeq67.86$ Hz, $t_{\rm peak}\simeq18.392$ yr and FWHM $\simeq0.00804$ yr. Relative to the baseline at the same tolerances, the peak changed by at most 0.00065% and $h_{\rm peak}\sqrt{\rm FWHM}$ by at most 0.00106%. The sign changes with solver tolerances. This test cannot exclude changes from other missing channels or from a new maximization across masses and couplings.

This optional case study uses the fourth-order, 267-transition solver at [c6275ae](https://github.com/fredrikshaw/MPhys/commit/c6275ae95a89f90826f742b89028e7993d25d440). To reproduce the check, set `MODEL` to its checkout, `INPUT` to its all-leading `input37` rate bundle produced with `--reach-grid --transition-model all-leading`, and `SUNDIALS_PREFIX` to SUNDIALS 5.2.0. The script checks both file hashes and builds in temporary storage.

```sh
python3 "$s/case_study/reproduce.py" "$MODEL/native/interacting/peaks.cpp" "$INPUT" "$d/escape.csv" "$SUNDIALS_PREFIX" "$out/peak_check.csv"
```
