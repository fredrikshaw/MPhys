# Changes to the population and strain calculations

Updated 17 December 2026 on `paper-development`. The earlier 127- and 267-line results at `728c952` remain the comparison baseline. The calculations below keep the original 32-level basis, including four closure states, for the $n_{\max}=8$ scans. [Transition integrals and normalization](rates/gw/DERIVATION.md).

## 1. Continuous production into a depleted state

An initial seed sets the starting population. A spontaneous source can also repopulate a state after depletion. Following [Benabou, Appendix A, Eq. (A6) and footnote 31](https://arxiv.org/pdf/2612.23131#page=29), write $\epsilon_i=N_i/(GM_0^2)$, $\epsilon_1=1/(GM_0^2)$ and $\tau=\mu t$, with $\hbar=c=1$. One quantum retains the same weight as the black hole evolves.

For a GW transition from upper level $u$ to lower level $d$, apply the flux $F=T_{ud}\epsilon_u(\epsilon_d+\epsilon_1)$ once as a loss and once as a gain. Its contribution to the logarithmic drift of $d$ is $T_{ud}\epsilon_u(1+\epsilon_1/\epsilon_d)$. The new diagonal Jacobian entry is $-T_{ud}\epsilon_u\epsilon_1/\epsilon_d$. Both strain and emitted flux use the enhanced product. The detector calculation retains its original one-particle cut for each participating state. A spontaneous occupation source alone does not establish a coherent classical wave.

For quartic scattering $i+j\to k+X$ the forward event rate is $C\epsilon_i\epsilon_j(\epsilon_k+\epsilon_1)$. Both losses, the bound-state gain and the horizon exchange use this same event count. A repeated incoming state receives both losses. The correction is used for escape channels and for horizon channels with $m_X=0$. For $m_X\ne0$ the horizon table specifies a signed net response, not the separate quantum coefficients of the two directions. Those terms retain their classical occupation factors. Adding a blanket source with a negative coefficient could remove particles from an empty state.

Annihilation has no final bound daughter. The original one-axion initialization and signed linear superradiant growth are retained. These changes reduce a known dependence on the log-occupation floor without guaranteeing convergence in every mode. Explicit mass-independent experiments without a physical mass have no defined one-quantum scale and retain the stimulated-only convention. Archives carry their physical settings. Use the original code revision for old native restart checkpoints.

## Future work

A useful next test is to derive separate forward and reverse quantum terms for the remaining signed horizon channels and check the convergence of rare repopulation events.[^future]

[^future]: Occupation-dependent energy shifts, cloud self-gravity and a dynamical treatment of near-resonant intermediate modes may change burst timing. Convergence in the number of radial overtones should also be tested independently of convergence in spin.
