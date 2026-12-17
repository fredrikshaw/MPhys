# Relativistic scalar superradiance in Kerr

The [numerical tables](../../rates_data/superradiance/kerr) cover the 28 positive $m=\ell$ modes through $n=8$ and four closure modes (9,8,8), (11,10,10), (13,12,12), (15,14,14). The [new detector calculation](../../figures/reach/kerr_sr/README.md) is for the free field. Its matched comparison uses 20 of the 32 levels. The [interacting calculation](../../figures/reach/interacting_kerr/README.md) uses the same table with 29 evolved levels. See the [interacting guide](../../configs/reach/INTERACTING_KERR.md) for settings and validation.

## Convention and numerical method

In units $GM=1$, write $w=GM\omega$ and $x=\alpha=GM\mu$. An amplitude proportional to $\exp(-i\omega t)$ has occupation proportional to $\exp(2\omega_I t)$. The signed coefficient in the equation for $\ln \epsilon$ in time $\tau=\mu t$ is therefore $2\,\mathrm{Im}(w)/x$. Growth occurs above the synchronisation spin. A negative value describes absorption. See [Dolan, section III](https://arxiv.org/pdf/0705.2880#page=11), [Witte and Mummery, Eqs. 16–20](https://arxiv.org/pdf/2412.03655#page=5) and the [Axion_SR table reader](https://github.com/SamWitte/Axion_SR/blob/d51e07adbab32eedb1f2d563cb3fe4ded01c46fd/src/solve_sr_rates.jl#L2513).

`kerr.cpp` follows the radial overtone with $\nu=(2w^2-\alpha^2)/\sqrt{\alpha^2-w^2}$ from $\nu\simeq n$. The angular separation constant is obtained in a fixed-$m$ parity block. The inward decaying and outward horizon-ingoing solutions are matched by a Wronskian in $r-r_+$. The horizon boundary uses a Frobenius series and radial propagation uses local Taylor expansions. For $|\mathrm{Im}\,\nu|<2\times10^{-6}$ the horizon current $\mathrm{Im}(\bar R\Delta R')=-(2r_+ w_R-m\tilde a)$ and the real-frequency derivative of the matching condition determine the width. This avoids subtractive noise for widths as small as $10^{-200}$. Strongly damped branches use the complex radial continued fraction once the predicted $|\mathrm{Im}\,\nu|>0.005$.

The 384,000 main grid points were solved directly for $\alpha=0.01,\ldots,1.20$ and $\tilde a=0,\ldots,0.99$ with step 0.01. Another 3,200 direct solutions at 0.007 check the small interval reached when the black hole loses mass in an initial 0.01 run. At 3,171 guard nodes the occupation-normalized analytic formula was used for infill. It had to agree to within 10% at both ends of the interval, retain the sign and avoid a threshold. The other 29 guard values use the direct solve. `eigenvalues.npz` always contains the numerical answers, with axes (alpha, spin, level), and a separate guard mask.

`growth.bin` stores the threshold and a logarithmic prefactor. Write $v=\Omega_H/\mu$ and $\Gamma_N/\mu=\alpha^{4\ell+5}K\,m(v-v_{\rm crit})$. A cubic spline in spin determines the zero using the calculated real energy. If all spins are absorbing the reference is the energy at 0.99 divided by $m$. Cubic Hermite interpolation in coupling gives $v_{\rm crit}$ and its derivative in the native spin coordinate. Cubic interpolation is used for $\ln K$ and the horizon energy, with a linear lower guard interval. This treatment preserves the sign and represents very small corotation margins. The real Kerr energy is used for mass and angular momentum transferred through superradiance. GW emission coefficients and frequencies retain their previous fourth-order prescription.

## Validation and limitations

* The initial benchmark solved 1,679 published points individually on all 28 overlapping levels. 1,512 agreed within 10%, including 227 out of 227 for 211, 322 and 544 combined. The published states were queried at their own coordinates, using the nearest continuation track only as a root seed.
* The subsequent comparison used every non-padding branch entry within the domain. Of 53,711 entries, 48,160 agreed within 10%, including 7,229 of 7,245 for the three levels above. The median absolute fractional difference was $3.6\times10^{-9}$. There were 616 sign disagreements, concentrated in 633, 733, 833 and 844. The positive and negative 844 files have different grids. Each branch was read independently. An archive disagreement alone cannot identify which calculation is correct.
* `verify_cf.jl` repeats the radial continued fraction at high precision. See `checks0.in`, `checkmore.in` and `outliers.in` alongside the CSV results. The first eight checks agreed within 0.07% at depth 48,000. For the 25 selected archive discrepancies, the deeper continuous-branch calculation agreed with our direct rates within $2\times10^{-9}$ in relative terms. This is a numerical consistency check of the same physical equations.
* Every node was repeated with a tighter radial calculation. The worst fractional change was $2.4\times10^{-7}$. A further 6,080 off-grid tests gave the same sign in every case and a maximum rate error of 3.33%. Accuracy arbitrarily close to a zero should be assessed using the absolute rate and critical spin.
* The high-coupling continuation includes broad damped resonances. On 72,885 of the 384,000 main nodes, $|\omega_I|\geq0.1(\mu-\omega_R)$. This diagnostic flags a possible breakdown of the long-lived level approximation. Numerical convergence of the eigenvalue does not establish the accuracy of a population model there.

## Reproduction

Run these commands from the project root. The generator needs a C++17 compiler, NumPy and SciPy. The optional arbitrary-precision check uses Julia. Set `EIGS` to [the pinned Eigs.zip](https://github.com/SamWitte/Axion_SR/blob/d51e07adbab32eedb1f2d563cb3fe4ded01c46fd/src/rate_sve/Eigs.zip).

```sh
s=rates/kerr_sr
out=$(mktemp -d)
c++ -std=c++17 -O3 -pthread "$s/kerr.cpp" -o "$out/kerr"
"$out/kerr" "$out/sample" 5 0 0 4 50 69 95 99
python3 "$s/benchmark.py" "$out/kerr" "$out/sample" "$EIGS" "$out/pilot.csv" --sample
julia "$s/verify_cf.jl" < rates_data/superradiance/kerr/checks0.in
"$out/kerr" "$out/raw" 6 0
"$out/kerr" "$out/refined" 5 1
python3 "$s/pack.py" "$out/raw" "$out/refined" "$out/grid"
python3 "$s/benchmark.py" "$out/kerr" "$out/raw" "$EIGS" "$out/overlap.csv"
c++ -O3 -std=c++17 native/tests/kerr_sr.cpp -o "$out/gridtest"
python3 "$s/validate_lookup.py" "$out/refined" "$out/kerr" "$out/gridtest" "$out/grid/growth.bin" "$out/offgrid.csv"
python3 "$s/compare.py" --output "$out/rate-plots"
```

For the Python free evolution use `run_dimensionless(..., sr_model="kerr")` or `run_simulation(..., sr_model="kerr")` from `pbh_sr.evolution.superradiance_simulation`. Historical Python calls keep their analytic, growth-only option. The matched native reference used signed rates. For the native free trajectory executable set `PBH_KERR_GRID` to the absolute path to `growth.bin`. The sweep command selects the table through `--sr-model kerr`.
