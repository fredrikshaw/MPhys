# Gravitational radiation from bound–bound transitions

## Sources and scope

[Joshua N. Benabou, *A gravitational-wave background from the QCD axion: transition lines from self-gravitating superradiant clouds*](https://arxiv.org/pdf/2612.23131) gives the mass-quadrupole coefficient in Appendix A, Eq. (A8), and the leading $322\to211$ power in Sec. III A, Eq. (13). His Appendix A also includes $433\to322$ and uses a Kerr calculation for $n44\to322$. Here all lines use the leading hydrogenic approximation so the result can be compared with the free-field simulation. The scan omits the paper's gravitational and quartic scattering networks, line shifts and Kerr corrections.

For the general mass and current moments we follow [Enrico Cannizzaro, Thomas F. M. Spieksma and Samuel J. Witte, *Toward the minimal set of states in axion superradiance*](https://arxiv.org/pdf/2611.15865), Appendix C.2, Eqs. (C9)–(C18). Their [Axion_SR Julia implementation](https://github.com/SamWitte/Axion_SR/blob/076959e7df7133f1c256677c681b99d772d0158a/src/Numerics/gw_rates.jl) provides an independent numerical check. The previous same-$\ell$ expressions followed the flat-space stress-tensor calculation in [Arvanitaki, Baryakhtar and Huang](https://arxiv.org/pdf/1411.2263), Appendix A. Their Eq. (A12) relates emitted power to a transition rate.

## Separate treatment of 211 annihilations

The multipole expansion below applies to transitions. For the annihilation of two $211$ axions the leading flat-space contribution cancels. The simulation uses [Brito, Cardoso & Pani, Eq. (13)](https://arxiv.org/pdf/1411.0686#page=6) for the total radiated power $P$, with $M_{211}\simeq\mu N_{211}$. The occupation loss is $2P/(2\omega_{211})$. See the [derivation of the dimensionless loss coefficient](../../PHYSICS_UPDATES.md#4-curvature-in-the-scalar-211-annihilation-line) and the [implementation](../../src/pbh_sr/rates/ParamCalculator.py). Every other same-level annihilation uses the original flat-space table.

## From wavefunctions to line power

The following derivation defines the reference Bohr coefficients. In the updated evolution the emitted frequency and rate use the [fourth-order spectrum](../../PHYSICS_UPDATES.md). With $r=(\omega_a-\omega_b)/(\mu k_{ab}\alpha^2)$, multiply the quadrupole rate by $|r|^5$ and the octupole rate by $|r|^7$ before summing. The direction is set by the sign of $r$.

Take $\hbar=c=1$, $r_g=GM$, $\alpha=\mu r_g$, $x=\mu\alpha r$, and two normalized hydrogenic levels $a,b$. The retained basis is $2\le n\le8$, $1\le\ell=m<n$. Four additional levels used for closure in the solver are outside the GW table. The hydrogenic spectrum gives a downward line only for $n_a>n_b$. At this order transitions within one $n$ are degenerate.

$$
k_{ab}=\tfrac12(n_b^{-2}-n_a^{-2}),\qquad
\omega_{ab}=\mu\alpha^2 k_{ab},\qquad
f_{ab}=\omega_{ab}/(2\pi).
$$

In Bohr units the radial functions satisfy $\int x^2 R^2\,dx=1$, with

$$
R_{n\ell}(x)=\frac{2}{n^2}\sqrt{\frac{(n-\ell-1)!}{(n+\ell)!}}
\left(\frac{2x}{n}\right)^\ell
L_{n-\ell-1}^{2\ell+1}(2x/n)e^{-x/n}.
$$

The oscillating cross term of the mass density is proportional to $\mu\sqrt{N_aN_b}\,\psi_a\psi_b^*$. Its azimuthal number is $m=m_a-m_b$. Write $D_s=\int_0^\infty R_a R_b x^s dx$. The generator expands the Laguerre polynomials over rational numbers and evaluates each monomial using $\int_0^\infty x^j e^{-\beta x}dx=j!/\beta^{j+1}$, with $\beta=1/n_a+1/n_b$. This avoids cancellation in highly excited states.

For $Y_{\ell m}=\Theta_{\ell m}(\theta)e^{im\phi}$ the dimensionless source moments are

$$
I_L=D_{L+2}\int Y_b^*Y_aY_{Lm}^*\,d\Omega,
$$

$$
J_L=\frac{\pi}{L}D_{L+1}\int_0^\pi
\left[m(\Theta_a\Theta_b'-\Theta_b\Theta_a')\Theta_{Lm}
-(m_a+m_b)\Theta_a\Theta_b\Theta_{Lm}'\right]d\theta.
$$

The second expression follows by projecting the interference current onto the magnetic-parity harmonic. A prime denotes a polar derivative. The code uses Gauss–Legendre integration in $\cos\theta$ for $I_L$ and in $\theta$ for $J_L$.

Both moments require $\max(2,|m|,|\ell_a-\ell_b|)\le L\le\ell_a+\ell_b$. The sum $\ell_a+\ell_b+L$ must be even for $I_L$ and odd for $J_L$. Thus $I_2$ admits $\Delta\ell=0,\pm2$ in this basis. The sign of $\Delta\ell$ does not set the energy ordering. For $322\to211$ the mass quadrupole vanishes and the first radiative terms are $I_3$ and $J_2$.

With $F_L=[(2L+1)!!]^2$, the angularly integrated flux constants are

$$
c_L=\frac{4\pi(L+1)(L+2)}{(L-1)LF_L},\qquad
s_L=\frac{16\pi L(L+2)}{(L-1)(L+1)F_L}.
$$

Inserting the two frequency components of the real source gives
$C_{I_L}=2c_L k^{2L+2}|I_L|^2$ and $C_{J_L}=2s_L k^{2L+2}|J_L|^2$. In particular $2c_2=16\pi/75$, recovering Eq. (A8). The leading power per pair is

$$
\frac{P_{ab}}{N_a N_b}
=G\mu^4\left[C_{I_2}\alpha^8+(C_{J_2}+C_{I_3})\alpha^{10}\right].
$$

Angular integration makes the distinct multipoles orthogonal. The two odd-parity contributions add in power and share a single frequency, occupation product and ODE edge. For $322\to211$ the coefficients are $3.59593964\times10^{-7}$ and $4.10964531\times10^{-9}$ respectively. Their sum $3.63703610\times10^{-7}$ reproduces Eq. (13). Treating this as a mass octupole alone would miss about 98.9% of its leading power.

## Coupled evolution

For a highly occupied pair at Bohr order write the power as $G\mu^4 C\alpha^p N_aN_b$ with $p=8$ or $10$. A single transition emits the level energy difference. Dividing the power by $\omega_{ab}$ gives the transition count per unit time. For $q=M/M_0$, $\epsilon_i=N_i/(GM_0^2)$, $\tau=\mu t$ and $\alpha=\alpha_0 q$,

$$
\Gamma_{ab}=\frac{P_{ab}}{\omega_{ab}N_a N_b}
=G\mu^3 \frac{C}{k}\alpha^{p-2},\qquad
T_{ab}=\frac{GM_0^2}{\mu}\Gamma_{ab}
=\frac{C}{k}\alpha_0^p q^{p-2}.
$$

The stored column `T_prefactor` equals $C/k$. The instantaneous mass ratio is evaluated during integration. For each downward pair the solver applies

$$
\epsilon_a'=-T_{ab}\epsilon_a(\epsilon_b+\epsilon_1),\qquad
\epsilon_b'=+T_{ab}\epsilon_a(\epsilon_b+\epsilon_1),
$$

where primes now mean $d/d\tau$. Equivalently the log-occupation drifts are $-T_{ab}(\epsilon_b+\epsilon_1)$ and $+T_{ab}\epsilon_a(1+\epsilon_1/\epsilon_b)$. These terms conserve particle count away from numerical floors. The escaping radiation carries energy $\omega_{ab}$ and signed angular momentum $m_a-m_b$ per event. The transitions affect black-hole mass and spin indirectly through the changed populations and their horizon fluxes. Adding a second direct horizon torque would count the same transfer twice. The [Bose update](../../PHYSICS_UPDATES.md) uses $\epsilon_1=1/(GM_0^2)$ when a physical mass is supplied. Set $\epsilon_1=0$ in the equations above to recover the former stimulated-only convention.

For a like-for-like comparison the historical transition strain convention is retained,

$$
h^2_{\rm tr} = 8 (GM_0/d)^2 T_{ab}\epsilon_a(\epsilon_b+\epsilon_1)/(\omega_{ab}/\mu).
$$

This is the project's amplitude convention, distinct from a sky-averaged RMS convention. The peak scan uses the frequency at the measured peak and the contiguous amplitude FWHM. Detector reach uses the original SNR 8 threshold, one-year cap, and detector ring-up veto. A resolved peak before a burst stop is a measurement over that interval. Later peaks remain unknown.

## Regenerate and select channels

Run `python rates/gw/generate_multipoles.py` from the checkout root. The [table](../../rates_data/gw/transitions_n8.csv) stores dimensionless coefficients for 267 distinct pairs. The generator checks convergence at 64 and 96 angular nodes. After [Julia setup](../../julia/figure5/README.md), `julia rates/julia/check_multipoles.jl` checks all 355 nonzero components against Axion_SR. The current quadrupoles occur together with mass octupoles on some pairs, so the component counts must not be used as the number of lines.

| `--transition-model` | Lines | Interpretation |
| --- | ---: | --- |
| `legacy` | 56 | Previous same-$\ell$ notebook expressions |
| `same-l` | 56 | Recompute those same pairs with Eq. (A8) |
| `quadrupole` | 126 | All mass quadrupoles through $n=8$ |
| `multipole` (default) | 127 | Mass quadrupoles plus $322\to211$ with both leading moments |
| `paper` | 128 | Add the paper's $433\to322$ line, retaining the hydrogenic approximation |
| `all-leading` | 267 | Include every nonzero $I_2$, $J_2$ and $I_3$ in this basis |

The table contains 56 same-$\ell$ and 70 different-$\ell$ mass-quadrupole lines, 91 current-quadrupole terms and 138 nonzero mass-octupole terms. These are calculated coefficients, not fits to a frequency grid. Some radial overlaps vanish. The hydrogenic rates omit binding-energy shifts within the same principal level, higher multipoles, relativistic wavefunctions and gravitational self-interactions. The expansion is least controlled at the high-$\alpha$ end. Results at one truncation should be compared with the broader network before drawing astrophysical conclusions.
