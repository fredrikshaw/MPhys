"""
======================================================================
Self-interacting black-hole superradiance — tabulated Rates.zip channels
======================================================================
Simulates the coupled growth of all superradiant axion cloud levels
with m = l (the dominant SR family) in a base through n = 8, plus optional depletion modes, and the resulting
Kerr BH spin-down with shared backreaction across all levels.

The ODE evolves epsilon=N/(G*M_initial**2), q=M/M_initial and spin in
tau=mu*t. The default seed is one axion per level, converted to epsilon
using the supplied initial BH mass. Explicit fixed-epsilon seeds remain
available for mass-rescalable experiments.

Refactored: simulation run, result storage, plotting, peak analysis,
and data export are separated into dedicated functions.
"""

import os
import argparse, hashlib, io, json, warnings
from scipy import sparse
from scipy.integrate import cumulative_trapezoid
import csv
import time
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from dataclasses import dataclass, field, MISSING
from typing import Dict, List, Tuple, Optional
from pbh_sr.storage.run_storage import DATA_ROOT, artifact, number, run_prefix

from pbh_sr.paths import RATES_DATA
from pbh_sr.rates.multipoles import MODELS
from pbh_sr.rates import spectrum
from pbh_sr.evolution.transition_terms import (
    transition_strain, peak_frequency,
    TransitionNetwork, _check_tr_available, dimensionless_transition_rate, transition_fluxes,
)
from pbh_sr.rates.ParamCalculator import (
    calc_annihilation_rate,
    calc_omega_ann
)

# ══════════════════════════════════════════════════════════════════════
# Physical constants  (unit conversion at plot stage only)
# ══════════════════════════════════════════════════════════════════════

M_SUN_KG       = 1.989e30    # kg
M_PL_KG        = 2.176e-8    # kg
YEAR_S         = 3.156e7     # s per year
M_SUN_PLANCK   = M_SUN_KG / M_PL_KG    # ≈ 9.137e37  M_Pl per M_sun
GM_SUN_OVER_C3 = 4.927e-6    # s  (GM_sun/c^3, natural BH time unit)

# GW strain unit conversions
L_PL_M         = 1.616e-35   # Planck length [m]
T_PL_S         = 5.391e-44   # Planck time   [s]
KPC_M          = 3.086e19    # 1 kpc [m]
KPC_PLANCK     = KPC_M / L_PL_M        # 1 kpc in Planck lengths ≈ 1.910e54
# GW frequency conversion:  f_GW [Hz] = omega [M_Pl] / (2π × T_PL_S)
HBAR_EV_S      = 6.582119569e-16  # hbar [eV s]
OMEGA_PL_TO_HZ = 1.0 / (2.0 * np.pi * T_PL_S)

# Spectroscopic notation for level labels
_L_TO_SPEC = {1: 'p', 2: 'd', 3: 'f', 4: 'g', 5: 'h', 6: 'i', 7: 'k'}

# ══════════════════════════════════════════════════════════════════════
# Horizon / SR condition helpers
# ══════════════════════════════════════════════════════════════════════

def rhat_plus(astar):
    """Dimensionless horizon  r̂₊ = 1 + √(1 − a*²)"""
    return 1.0 + np.sqrt(np.clip(1.0 - astar**2, 0.0, 1.0))

def sr_margin(alpha, astar, m=1, n=2, l=1):
    """
    Signed SR margin  m·Ω_H − α(ω_nlm/μ)  where  Ω_H = a*/(2r̂₊).
    Positive → SR active.  Zero → boundary.  Negative → SR off.
    """
    return m * astar / (2.0 * rhat_plus(astar)) - alpha*spectrum.energy(n, l, alpha)

def irreducible_mass(M, astar):
    """
    Christodoulou-Ruffini irreducible mass of a Kerr BH.
    """
    astar = float(np.clip(astar, 0.0, 0.99999))
    return M * np.sqrt((1.0 + np.sqrt(1.0 - astar**2)) / 2.0)

# ══════════════════════════════════════════════════════════════════════
# Superradiance rate  (hydrogenic / NR approximation)
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# Annihilation & transition availability checks (generic)
# ══════════════════════════════════════════════════════════════════════

def _level_string(n, l):
    """(n, l) → spectroscopic string expected by calc_annihilation_rate."""
    spec = _L_TO_SPEC.get(l)
    return f"{n}{spec}" if spec is not None else None

def _check_ann_available(n, l):
    """
    Test whether calc_annihilation_rate has a formula for (n,l).
    """
    lev_str = _level_string(n, l)
    if lev_str is None:
        return False
    try:
        omega_test = calc_omega_ann(r_g=1.0, alpha=0.1, n=n)
        with np.errstate(over='ignore', invalid='ignore'):
            val = calc_annihilation_rate(lev_str, alpha=0.1,
                                         omega=omega_test, G_N=1.0, r_g=1.0)
        return (val is not None and np.isfinite(float(val)) and float(val) >= 0.0)
    except Exception:
        return False

# Tabulated quartic self-interactions. The files store gamma/mu at f_a=M_pl,
# normalized to the INSTANTANEOUS GM^2. Our epsilon uses the INITIAL GM0^2:
# K(alpha,q,a) = table(alpha) * (M_pl/f_a)^4 / q^4, with the Julia horizon
# rescaling r_plus(a)/r_plus(0.95). For m_H != 0, restore the stripped horizon
# factor GM (omega_i + omega_j - omega_k - m_H Omega_H).
M_PL_GEV = 1.22e19
SI_DATA_DIR = RATES_DATA / 'self_interactions'
EPS_FLOOR = 1e-150


def _state_label(state):
    return ''.join(map(str, state)) if max(state) < 10 else '-'.join(map(str, state))


def _parse_si_state(label):
    return tuple(map(int, label.split('-'))) if '-' in label else tuple(map(int, label))


def _si_level_list(max_n, include_truncation_levels):
    levels = [(n, l, l) for l in range(1, max_n) for n in range(l+1, max_n+1)]
    if include_truncation_levels:
        for l in range(1, max_n):
            state = (2*l+1, 2*l, 2*l)
            if state[0] > max_n and state not in levels:
                levels.append(state)
    return levels


class SelfInteractionRates:
    """Local Rates.zip subset, with explicit bounds and normalization policies.

    bounds='julia': log-log extrapolation BELOW the first positive point, zero
    ABOVE the table's maximum alpha, matching the upstream loader. 'strict'
    rejects either case. Spin dependence of the radial amplitudes is not
    recomputed; tables were generated at a*=0.95. No cloud self-gravity,
    3->1 relativistic emission, or mean-field frequency shift is added here.
    """
    def __init__(self, levels, max_n, fa_GeV, data_dir=None, bounds='julia', *, one_axion_epsilon=0.):
        self.one = float(one_axion_epsilon)
        if not np.isfinite(self.one) or self.one < 0:
            raise ValueError("Invalid one-axion normalization")
        self.levels = levels
        self.fa_GeV = float(fa_GeV)
        if self.fa_GeV <= 0 or np.isnan(self.fa_GeV):
            raise ValueError('fa_GeV must be positive (np.inf disables scattering)')
        if bounds not in ('julia', 'strict'):
            raise ValueError("rate_bounds must be 'julia' or 'strict'")
        self.bounds = bounds
        self._warned = False
        data_dir = Path(data_dir) if data_dir is not None else SI_DATA_DIR
        self.enabled = np.isfinite(self.fa_GeV)
        if not self.enabled:
            self.labels = np.array([], dtype=str)
            self.n_channels = 0
            return
        with (data_dir / f'channels_nmax_{max_n}.json').open() as handle:
            entries = json.load(handle)['channels']
        lookup = {state: i for i, state in enumerate(levels)}
        entries = [e for e in entries if all(_parse_si_state(s) in lookup for s in e['states'])]
        grids, values, labels, indices, horizon = [], [], [], [], []
        for entry in entries:
            path = data_dir / 'rates' / entry['file']
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError(f'Rate file checksum mismatch: {path}')
            array = np.loadtxt(io.BytesIO(raw), ndmin=2)
            if array.shape[1] != 2 or not np.all(np.isfinite(array)):
                raise ValueError(f'Invalid rate table: {path}')
            if np.any(array[:, 0] <= 0) or np.any(array[:, 1] < 0):
                raise ValueError(f'Non-positive alpha or negative table rate: {path}')
            array = array[array[:, 1] > 0]
            if len(array) < 2 or np.any(np.diff(array[:, 0]) <= 0):
                raise ValueError(f'Need at least two ordered positive rate points: {path}')
            grids.append(np.log(array[:, 0]))
            values.append(np.log(array[:, 1]))
            labels.append(' + '.join(entry['states'][:2])+' -> '+entry['states'][2]+' + '+entry['destination'])
            indices.append([lookup[_parse_si_state(s)] for s in entry['states']])
            horizon.append(entry['destination'] == 'BH')
        self.labels = np.asarray(labels, dtype=str)
        self.n_channels = len(labels)
        if not self.n_channels:
            raise ValueError('No self-interaction channels for the requested basis')
        self.indices = np.asarray(indices, dtype=int)
        self.is_horizon = np.asarray(horizon, dtype=bool)
        self.n_arr = np.array([s[0] for s in levels], dtype=float)
        self.l_arr = np.array([s[1] for s in levels], dtype=float)
        self.m_arr = np.array([s[2] for s in levels], dtype=float)
        self.m_out = (self.m_arr[self.indices[:, 0]]+self.m_arr[self.indices[:, 1]]
                      -self.m_arr[self.indices[:, 2]])
        # Only forward channels have an unambiguous Bose final state.
        # Signed rotating-horizon coefficients combine opposite directions.
        self.spontaneous = (~self.is_horizon) | (self.m_out == 0)
        width = max(map(len, grids))
        count = len(levels)
        self.grid = np.full((self.n_channels, width), np.inf)
        self.log_value = np.zeros_like(self.grid)
        self.slope = np.zeros_like(self.grid)
        self.last = np.array([len(x)-1 for x in grids])
        for i, (x, y) in enumerate(zip(grids, values)):
            self.grid[i, :len(x)] = x
            self.log_value[i, :len(x)] = y
            self.slope[i, :len(x)-1] = np.diff(y)/np.diff(x)
        self.row = np.arange(self.n_channels)
        rows, columns, signs = [], [], []
        for c, (i, j, k) in enumerate(self.indices):
            for level, sign in ((i, -1), (j, -1), (k, 1)):
                rows.append(level); columns.append(c); signs.append(sign)
        self.S = sparse.coo_matrix((signs, (rows, columns)), shape=(count, self.n_channels)).tocsr()
        self.S.eliminate_zeros()
        self.entry_rows, self.entry_channels = self.S.nonzero()
        self.entry_signs = self.S[self.entry_rows, self.entry_channels].A1
        self.A = sparse.coo_matrix((np.ones(3*self.n_channels),
                                  (self.indices.ravel(), np.repeat(self.row, 3))),
                                 shape=(count, self.n_channels)).tocsr()

    def check_coverage(self, alpha):
        """Validate physical/accepted states, not a Newton solver's trial guesses."""
        if not self.enabled:
            return
        logs = np.log(np.atleast_1d(alpha))
        low = logs.min() < self.grid[:, 0]
        high = logs.max() > self.grid[self.row, self.last]
        if np.any(low | high):
            if self.bounds == 'strict':
                raise ValueError(f'The accepted alpha range is outside {np.count_nonzero(low | high)} channel grids')
            if not self._warned:
                warnings.warn(f'Rate coverage over alpha={np.min(alpha):g}..{np.max(alpha):g}: {low.sum()} lower-grid extrapolations, '
                              f'{high.sum()} channels above their grid (zeroed), following Axion_SR. '
                              "Use rate_bounds='strict' to reject extrapolation.", RuntimeWarning)
                self._warned = True

    def coefficients(self, alpha, q, spin):
        if not self.enabled:
            return np.zeros(0)
        log_alpha = np.log(alpha)
        high = log_alpha > self.grid[self.row, self.last]
        index = np.minimum(np.maximum((log_alpha >= self.grid).sum(axis=1)-1, 0), self.last-1)
        log_k = (self.log_value[self.row, index]
                 +self.slope[self.row, index]*(log_alpha-self.grid[self.row, index])
                 +4*np.log(M_PL_GEV/self.fa_GeV)-4*np.log(q))
        if np.any(log_k > 650):
            raise FloatingPointError('Self-interaction coefficients exceed the supported floating-point range')
        result = np.exp(np.maximum(log_k, -745))
        result[high] = 0.0
        rp = rhat_plus(spin)
        result[self.is_horizon] *= rp/rhat_plus(0.95)
        spinning = self.is_horizon & (self.m_out != 0)
        if np.any(spinning):
            omega = spectrum.energy(self.n_arr, self.l_arr, alpha)
            i, j, k = self.indices[spinning].T
            result[spinning] *= alpha*(omega[i]+omega[j]-omega[k])-self.m_out[spinning]*spin/(2*rp)
        return result

    def terms(self, logs, q, spin, alpha_0, with_jacobian=False):
        """Return log-population drift, BH q/J flux and escaping q/J flux.

        J is normalized to G*M0^2; an escaping energy flux is divided by M0.
        log-population products cancel the affected occupation analytically,
        so a tiny participant never requires division of underflowed products.
        """
        count = len(self.levels)
        if not self.enabled:
            return np.zeros(count), np.zeros(4), np.zeros((count, count)), np.zeros((2, count))
        coefficients = self.coefficients(alpha_0*q, q, spin)
        # Event = C ε_i ε_j (ε_k + ε₁). In log variables the outgoing
        # factor has derivative ε_k/(ε_k + ε₁), not 1. The same event
        # enters all cloud and horizon fluxes, including i=j multiplicities.
        sums = logs[self.indices].sum(axis=1)
        if self.one:
            daughter = self.indices[:, 2]
            extra = np.where(self.spontaneous, self.one / np.exp(logs[daughter]), 0.)
            sums += np.log1p(extra)
        values = (self.entry_signs*coefficients[self.entry_channels]
                  *np.exp(np.clip(sums[self.entry_channels]-logs[self.entry_rows], -745, 650)))
        B = sparse.coo_matrix((values, (self.entry_rows, self.entry_channels)),
                              shape=(count, self.n_channels)).tocsr()
        drift = np.asarray(B.sum(axis=1)).ravel()
        event = coefficients*np.exp(np.clip(sums, -745, 650))
        omega = spectrum.energy(self.n_arr, self.l_arr, alpha_0*q)
        out_energy = omega[self.indices[:, 0]]+omega[self.indices[:, 1]]-omega[self.indices[:, 2]]
        dq_event = alpha_0*out_energy*event
        dj_event = self.m_out*event
        h = self.is_horizon
        flux = np.array([dq_event[h].sum(), dj_event[h].sum(),
                         dq_event[~h].sum(), dj_event[~h].sum()])
        if with_jacobian:
            derivatives = self.A
            if self.one:
                correction = sparse.coo_matrix((extra / (1 + extra), (daughter, self.row)),
                                                shape=self.A.shape)
                derivatives = self.A - correction
            jac = (B @ derivatives.T).toarray()-np.diag(drift)
            bh_jac = np.vstack([np.asarray(derivatives @ np.where(h, dq_event, 0)).ravel(),
                                np.asarray(derivatives @ np.where(h, dj_event, 0)).ravel()])
        else:
            jac = np.zeros((count, count)); bh_jac = np.zeros((2, count))
        return drift, flux, jac, bh_jac


@lru_cache(maxsize=None)
def _sr_C(n, l):
    from math import factorial
    return (2**(4*l+1)*factorial(n+l)/(n**(2*l+4)*factorial(n-l-1))
            *(factorial(l)/(factorial(2*l)*factorial(2*l+1)))**2)


def _sr_prefactor(alpha, spin, n, l, m):
    rp = rhat_plus(spin)
    k = np.arange(1, l+1)
    factors = k*k*(1-spin*spin)+(spin*m-2*rp*alpha*spectrum.energy(n, l, alpha))**2
    return 2*rp*_sr_C(n, l)*np.prod(factors)*alpha**(4*l+4)


def gamma_tilde_sr(alpha, astar, n=2, l=1, m=1, allow_absorption=True):
    if alpha <= 0:
        return 0.0
    margin = sr_margin(alpha, astar, m, n, l)
    if margin <= 0 and not allow_absorption:
        return 0.0
    return float(_sr_prefactor(alpha, astar, n, l, m)*margin)


# ══════════════════════════════════════════════════════════════════════
# Data class to hold all simulation results
# ══════════════════════════════════════════════════════════════════════

@dataclass
class DimensionlessResults:
    """Dimensionless solution with an explicit initial-seed convention.

    Physical-count seeds and all runs with a Bose source are mass-bound.
    A fixed epsilon without a mass remains rescalable (stimulated limit).

    tau = mu*t, Mtil = M/M_initial, eps = N/(G*M_initial**2).
    ann_coeff_all and tr_coeff_matrix are G*M_initial**2 * Gamma/mu,
    whereas g_sr_all is Gamma_sr/mu. seed_mass_solar records the reference mass for physical-count seeds.
    h_dimless = h*d/(G*M_initial); GW coefficients/strain conventions match the original code.
    si_fluxes are derivatives in tau; q-fluxes are energies divided by M0 and j-fluxes by GM0^2.
    The GW gaps and scattering energies use the fourth-order spectrum.
    Kerr runs use the real Kerr energy for the SR horizon flux.
    """
    a_star_0: float
    alpha_0: float
    max_n: int
    epsilon_seed: float
    LEVELS: List[Tuple[int, int, int]]
    ann_available: Dict[Tuple[int, int], bool]
    tr_pairs_idx: List[Tuple[int, int, int, int, int, int]]
    tau: np.ndarray
    ln_eps_all: np.ndarray
    eps_all: np.ndarray
    Mtil: np.ndarray
    astar: np.ndarray
    g_sr_all: np.ndarray
    ann_coeff_all: np.ndarray
    tr_coeff_matrix: np.ndarray
    h_dimless_all: np.ndarray
    h_dimless_tr: np.ndarray
    omega_ann_over_mu: np.ndarray
    omega_tr_over_mu: np.ndarray
    omega_ann_initial_over_mu: np.ndarray
    omega_tr_initial_over_mu: np.ndarray
    astar_f: float
    active_levels_t0: int
    dominant_level: Tuple[int, int, int]

    fa_GeV: float
    include_absorption: bool
    include_truncation_levels: bool
    rate_bounds: str
    si_channel_labels: np.ndarray
    si_fluxes: np.ndarray        # [BH d(q)/dτ, BH d(j)/dτ, infinity d(q)/dτ, infinity d(j)/dτ]
    termination_reason: str
    output_samples_per_decade: float = 0.0
    output_max_log10_change: float = 0.0
    output_max_spin_change: float = 0.0
    solver_accepted_steps: int = 0
    solver_function_evaluations: int = 0
    output_sampling: str = 'accepted solver endpoints'
    early_step_efolds: float = 0.0
    seed_mode: str = 'fixed_epsilon'          # legacy schema-3 default
    spectrum_order: int = 2  # historical archives use the leading splitting
    curvature_211: bool = False  # absent in archives with the flat-space 2p rate
    one_axion_epsilon: float = 0.0  # zero for historical or scale-free trajectories
    seed_mass_solar: float = 0.0             # mass defining a particle-count seed
    initial_axions_per_level: float = 0.0    # requested count, only in axion_count mode
    reference_mass_solar: float = 0.0        # initial mass supplied, including for fixed epsilon

    transition_model: str = "legacy"  # default for archives predating the multipole tables
    sr_model: str = "analytic"

    def transition_fluxes(self):
        """Radiated energy and signed angular momentum per dimensionless time."""
        return transition_fluxes(self)

    @property
    def alpha(self):
        return self.alpha_0 * self.Mtil

    @property
    def N_LEVELS(self):
        return len(self.LEVELS)


@dataclass
class SimulationResults:
    # Input parameters
    M_BH_solar: float
    a_star_0: float
    alpha_0: float
    max_n: int
    epsilon_seed: float

    # Derived constants
    M0: float
    MU: float
    TAU_TO_YR: float

    # Level list
    LEVELS: List[Tuple[int, int, int]]
    _L_ARR: np.ndarray
    _M_ARR: np.ndarray
    N_LEVELS: int

    # Availability dicts
    ann_available: Dict[Tuple[int, int], bool]
    tr_pairs_idx: List[Tuple[int, int, int, int, int, int]]   # (idx_i, idx_j, n_i, l_i, n_j, l_j)

    # Raw ODE output
    tau: np.ndarray
    lnN_all: np.ndarray         # (N_LEVELS, n_time)
    Mtil: np.ndarray            # (n_time,)
    astar: np.ndarray           # (n_time,)

    # Dimensionless normalisation and occupation
    NORM: float                 # = M0^2  (Planck, G_N=1)
    eps_all: np.ndarray         # (N_LEVELS, n_time)  eps_i = N_i / M0^2

    # Derived quantities (computed after integration)
    t_yr: np.ndarray
    N_all: np.ndarray           # (N_LEVELS, n_time)
    alpha: np.ndarray           # (n_time,)
    M_BH: np.ndarray            # (n_time,)
    J_cloud: np.ndarray         # (n_time,)
    M_cloud: np.ndarray         # (n_time,)
    J_BH: np.ndarray            # (n_time,)
    J_total: np.ndarray         # (n_time,)
    dJ_frac: np.ndarray         # (n_time,)
    M_irr: np.ndarray           # (n_time,)
    E_rot: np.ndarray           # (n_time,)
    dM_irr: np.ndarray          # (n_time,)

    # Rates over time
    g_sr_all: np.ndarray        # (N_LEVELS, n_time)
    g_ann_all: np.ndarray       # (N_LEVELS, n_time)

    # GW strain from annihilation
    h_all: np.ndarray           # (N_LEVELS, n_time)   physical h at r_kpc
    h_dimless_all: np.ndarray   # (N_LEVELS, n_time)   h * r / M0  (mass-independent)
    f_gw_hz: np.ndarray         # (N_LEVELS,)
    P_GW_total: np.ndarray      # inherited annihilation proxy, see dimensionless.transition_fluxes()

    # GW strain from transitions
    g_tr_matrix: np.ndarray     # (n_tr_pairs, n_time)
    h_tr_matrix: np.ndarray     # (n_tr_pairs, n_time)  physical h at r_kpc
    h_dimless_tr: np.ndarray    # (n_tr_pairs, n_time)  h_tr * r / M0
    f_tr_hz: np.ndarray         # (n_tr_pairs,)

    # Summary statistics
    astar_f: float
    t_final_yr: float
    r_kpc: float = 1.0
    dimensionless: Optional[DimensionlessResults] = field(default=None, repr=False)
    active_levels_t0: int = 0
    dominant_level: Tuple[int, int, int] = field(default_factory=lambda: (2,1,1))


    @property
    def mu_eV(self):
        """Axion rest energy corresponding to alpha_0 and the chosen mass."""
        return self.MU * HBAR_EV_S / T_PL_S



def _positive_finite(name, value):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def dimensionless_annihilation_rate(n, l, alpha_0, Mtil, *, curvature_211=True):
    """A = G*M_initial**2*Gamma_a/mu, evaluated without a physical mass.

    Evaluate the homogeneous rate formula at G=1, r_g=q, mu=alpha_0.
    Its numerical value is then A after dividing by alpha_0.
    """
    alpha = alpha_0 * Mtil
    omega = 2*alpha_0*spectrum.energy(n, l, alpha)
    if omega <= 0:
        raise ValueError("Non-positive annihilation frequency in the fourth-order spectrum")
    rate = calc_annihilation_rate(
        _level_string(n, l), alpha=alpha, omega=omega, G_N=1.0, r_g=Mtil,
        curvature_211=curvature_211)
    rate = float(rate) / alpha_0
    if not np.isfinite(rate) or rate < 0:
        raise ValueError(f"Invalid annihilation coefficient for {(n, l)}")
    return rate


def sample_continuous_solution(solution, n_levels, grid_start, *,
                               samples_per_decade=100, max_log10_change=0.1,
                               max_spin_change=1e-3, epsilon_seed=1e-60):
    """Log-time output plus adaptive refinement of the solver's dense solution.

    Retain every accepted solver endpoint. Add uniformly spaced log-time
    samples, then bisect in log time where a population changes by >0.1 dex,
    spin by >1e-3, or the midpoint shows appreciable curvature. Interpolants
    come from the ODE method, not a spline fitted to an old saved trajectory.
    Values below the plotting-relevant seed/1e6 do not drive refinement.
    """
    if samples_per_decade == 0:
        return solution.t.copy(), solution.y.copy()
    if solution.sol is None:
        raise ValueError('Log sampling requires the solver continuous solution')
    left, right = float(solution.t[0]), float(solution.t[-1])
    low = max(float(grid_start), left)
    if low < right:
        number = max(2, int(np.ceil(np.log10(right/low)*samples_per_decade))+1)
        regular = np.geomspace(low, right, number)
    else:
        regular = np.array([], dtype=float)
    times = np.unique(np.r_[solution.t, regular])
    states = solution.sol(times)
    # Dense polynomials can differ by roundoff at a stored endpoint.
    states[:, np.searchsorted(times, solution.t)] = solution.y
    relevance_floor = np.log(epsilon_seed)-6*np.log(10.0)

    def metric(values):
        return np.maximum(values[:n_levels], relevance_floor)/np.log(10.0)

    for _ in range(20):
        lower, upper = times[:-1], times[1:]
        middle = np.empty_like(lower)
        positive = lower > 0
        middle[positive] = np.exp((np.log(lower[positive])+np.log(upper[positive]))/2)
        middle[~positive] = (lower[~positive]+upper[~positive])/2
        representable = (middle > lower) & (middle < upper)
        mid_states = solution.sol(middle)
        ml, mm, mr = metric(states[:, :-1]), metric(mid_states), metric(states[:, 1:])
        changes = np.maximum(np.abs(mm-ml), np.abs(mr-mm)).max(axis=0)
        changes = np.maximum(changes, np.abs(mr-ml).max(axis=0))
        spin_l, spin_m, spin_r = states[n_levels+1, :-1], mid_states[n_levels+1], states[n_levels+1, 1:]
        spin_change = np.maximum.reduce([np.abs(spin_m-spin_l), np.abs(spin_r-spin_m), np.abs(spin_r-spin_l)])
        curvature = np.abs(mm-(ml+mr)/2).max(axis=0)
        spin_curvature = np.abs(spin_m-(spin_l+spin_r)/2)
        split = representable & ((changes > max_log10_change)
                 | (spin_change > max_spin_change)
                 | (curvature > max_log10_change/10)
                 | (spin_curvature > max_spin_change/10))
        if not np.any(split):
            return times, states
        if len(times)+np.count_nonzero(split) > 500_000:
            raise RuntimeError('Output refinement would exceed 500,000 points; relax the sampling thresholds')
        joined = np.r_[times, middle[split]]
        order = np.argsort(joined)
        states = np.column_stack([states, mid_states[:, split]])[:, order]
        times = joined[order]
    raise RuntimeError('Output refinement failed to resolve the requested variation within 20 passes')


def resolve_initial_seed(*, M_BH_solar=None, epsilon_seed=None, initial_axions=None):
    """Return epsilon and provenance for physical-count or explicit-epsilon seeds.

    In Planck units GM0^2 = (M0/M_pl)^2. A fixed axion count therefore needs
    the INITIAL physical mass, even though the equations use dimensionless
    variables. A physical-count trajectory cannot be rescaled to another mass
    while preserving that initial count without integrating again.
    """
    if epsilon_seed is not None and initial_axions is not None:
        raise ValueError('Choose initial_axions OR epsilon_seed, not both')
    if M_BH_solar is not None:
        _positive_finite('M_BH_solar', M_BH_solar)
    if epsilon_seed is not None:
        epsilon=float(epsilon_seed)
        mode, mass, count = 'fixed_epsilon', 0.0, 0.0
    else:
        if M_BH_solar is None:
            raise ValueError('A one-axion seed requires M_BH_solar; supply the initial mass or explicitly set epsilon_seed for a mass-rescalable experiment')
        count=1.0 if initial_axions is None else float(initial_axions)
        _positive_finite('initial_axions', count)
        mass=float(M_BH_solar)
        epsilon=float(np.exp(np.log(count)-2*np.log(mass*M_SUN_PLANCK)))
        mode='axion_count'
    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError('The resolved epsilon seed must lie strictly between 0 and 1')
    if epsilon < EPS_FLOOR:
        raise ValueError('The requested seed is below the supported numerical occupation floor')
    return epsilon, mode, mass, count


def run_dimensionless(a_star_0=0.69, alpha_0=0.1, max_n=8,
                      epsilon_seed=None, tau_end_factor=None, tau_end=None,
                      decay_decades=3.0, fa_GeV=1e16,
                      include_absorption=True, include_truncation_levels=True,
                      data_dir=None, rate_bounds="julia", solver_method="Radau",
                      samples_per_decade=100, max_log10_change=0.1,
                      max_spin_change=1e-3, early_step_efolds=0.25,
                      M_BH_solar=None, initial_axions=None, transition_model="multipole", curvature_211=True,
                      sr_model="analytic"):
    """Integrate the normalized equations with an explicit seed convention.

    sr_model chooses the historical signed rates, their occupation-normalized
    analytic variant, or the signed Kerr table. The separate native reach
    driver also supports the four spin-dependent escape coefficients.
    Finite fa_GeV requires explicit tau_end. The automatic annihilation-tail
    description below applies only to the free limit fa_GeV=np.inf.

    By default every level starts with one axion: pass M_BH_solar to set
    epsilon_seed=1/(M_BH_solar*M_SUN_PLANCK)^2. initial_axions changes that
    count. A fixed epsilon_seed with an explicit mass still uses the one-particle
    source at that mass. Omit the mass for the stimulated-only, rescalable limit. Growth delays and competition depend on it. tau_end optionally supplies an
    explicit end time in tau=mu*t, which disables automatic continuation.
    Otherwise a growth window is followed by annihilation-tail integration
    until significant levels with annihilation channels (peak >= 1e-6 of
    the largest peak and >= 100 times the seed) fall decay_decades below
    their observed peaks. This does not bound growth of still-negligible
    modes at arbitrarily late times. Up to four tail
    extensions are used, with a warning if the target is not reached.
    Set decay_decades=0 to use only the growth window. tau_end_factor
    multiplies the initial window; explicit tau_end is also multiplied.
    The stiff system uses Radau (default) or BDF with a supplied population Jacobian.
    Physical masses, years and strains are added later by to_physical().
    """
    if solver_method not in ("Radau", "BDF"):
        raise ValueError("solver_method must be Radau or BDF")
    if not np.isfinite(samples_per_decade) or samples_per_decade < 0:
        raise ValueError('samples_per_decade must be nonnegative; zero keeps accepted endpoints only')
    _positive_finite('max_log10_change', max_log10_change)
    _positive_finite('max_spin_change', max_spin_change)
    if early_step_efolds is not None:
        _positive_finite('early_step_efolds', early_step_efolds)
    epsilon_seed, seed_mode, seed_mass_solar, initial_axions_per_level = resolve_initial_seed(
        M_BH_solar=M_BH_solar, epsilon_seed=epsilon_seed, initial_axions=initial_axions)
    # A fixed initial epsilon need not represent one particle. At a
    # specified M0 the Bose source always uses the actual one-particle unit.
    one = 0. if M_BH_solar is None else (float(M_BH_solar)*M_SUN_PLANCK)**-2
    automatic_end = tau_end is None
    if np.isfinite(fa_GeV) and tau_end is None:
        raise ValueError('Self-interacting runs require explicit tau_end: an annihilation-only tail estimate is not valid.')
    if not np.isfinite(decay_decades) or decay_decades < 0:
        raise ValueError('decay_decades must be finite and nonnegative')
    _positive_finite('alpha_0', alpha_0)
    if not np.isfinite(a_star_0) or not 0 < a_star_0 < 1:
        raise ValueError("a_star_0 must lie strictly between 0 and 1")
    if not isinstance(max_n, (int, np.integer)) or not 2 <= max_n <= 8:
        raise ValueError("max_n must be an integer between 2 and 8")
    if not np.isfinite(epsilon_seed) or not 0 < epsilon_seed < 1:
        raise ValueError("epsilon_seed must lie strictly between 0 and 1")
    if tau_end_factor is not None:
        _positive_finite('tau_end_factor', tau_end_factor)
    if tau_end is not None:
        _positive_finite('tau_end', tau_end)

    levels = _si_level_list(max_n, include_truncation_levels)
    if sr_model not in ("analytic", "analytic-number", "kerr"):
        raise ValueError("Choose analytic, analytic-number or kerr superradiance")
    kerr = None
    if sr_model == "kerr":
        from pbh_sr.rates.kerr_sr import KerrScalarRates
        if not (.01 <= alpha_0 <= 1.20 and a_star_0 <= .99):
            raise ValueError("Kerr superradiance requires alpha_0 in [0.01,1.20] and spin <= 0.99")
        kerr = KerrScalarRates(levels)
    rate_scale = 2. if sr_model == "analytic-number" else 1.
    count = len(levels)
    si = SelfInteractionRates(levels, max_n, fa_GeV, data_dir=data_dir, bounds=rate_bounds, one_axion_epsilon=one)
    si.check_coverage(alpha_0)
    log_floor = np.log(EPS_FLOOR)
    print(f'Self-interaction channels: {si.n_channels}; fa={fa_GeV:g} GeV; '
          f'absorption={include_absorption}; truncation levels={include_truncation_levels}')
    n_arr = np.array([n for n, l, m in levels])
    l_arr = np.array([l for n, l, m in levels])
    if np.any(spectrum.energy(n_arr, l_arr, alpha_0) <= 0):
        raise ValueError("Non-positive bound-state energy in the fourth-order spectrum")
    m_arr = np.array([m for n, l, m in levels])

    ann_available = {(n, l): _check_ann_available(n, l) for n, l, m in levels}
    transitions = TransitionNetwork(levels, transition_model, one)
    pairs = transitions.pairs

    @lru_cache(maxsize=128)
    def ann_rates(q):
        return np.array([
            dimensionless_annihilation_rate(n, l, alpha_0, q, curvature_211=curvature_211)
            if ann_available[(n, l)] else 0.0 for n, l, m in levels])

    @lru_cache(maxsize=128)
    def tr_rates(q):
        return transitions.rates(alpha_0, q)

    @lru_cache(maxsize=32)
    def kerr_values(q, spin):
        # Extend the RHS to trial states only. Accepted samples are checked below.
        rate, energy = kerr.evaluate(min(1.2, max(.007,alpha_0*q)), min(.99, max(0.,spin)))
        return (rate if include_absorption else np.maximum(0., rate)), energy

    def sr_rates(q, spin):
        if kerr is not None:
            return kerr_values(q, spin)[0]
        return rate_scale*np.array([gamma_tilde_sr(alpha_0*q, spin, n, l, m, allow_absorption=include_absorption)
                         for n, l, m in levels])

    # Retain the original numerical ceiling for temporary solver guesses.
    # With signed GW angular-momentum flux this is a numerical safeguard,
    # not an exact bound derived from the angular momentum of the hole.
    ln_eps_cap = np.log((a_star_0 + epsilon_seed*np.sum(m_arr))/m_arr)

    def odes(tau, y):
        safe_logs = np.clip(y[:count], log_floor, ln_eps_cap)
        eps = np.exp(safe_logs)
        # Horizon returns can increase q locally; total BH mass remains bounded by its initial mass (negligible seed).
        q = float(np.clip(y[count], 1e-9, 1.0))
        spin = float(np.clip(y[count+1], 0.0, 0.99999))
        sr = sr_rates(q, spin)
        dlogeps = sr - ann_rates(q)*eps
        transitions.add_log_drift(dlogeps, eps, tr_rates(q))
        E = (kerr_values(q, spin)[1] if kerr is not None
             else spectrum.energy(n_arr, l_arr, alpha_0*q))
        dq = -alpha_0*np.dot(sr*E, eps)
        dspin = np.dot(sr*eps, 2.0*alpha_0*q*E*spin-m_arr)/q**2
        si_drift, si_flux, _, _ = si.terms(safe_logs, q, spin, alpha_0)
        dlogeps += si_drift
        dq += si_flux[0]
        dspin += si_flux[1]/q**2-2*spin*si_flux[0]/q
        at_floor = (y[:count] <= log_floor) & (dlogeps < 0)
        dlogeps[at_floor] = 0.0
        derivative = np.r_[dlogeps, dq, dspin]
        if not np.all(np.isfinite(derivative)):
            raise FloatingPointError("Non-finite dimensionless ODE derivative")
        return derivative

    def jacobian(tau, y):
        # Use analytic occupation and SR derivatives. Numerical derivatives
        # across a quenched SR boundary create artificial feedback, while
        # perturbing empty levels can overflow SciPy's numerical Jacobian.
        safe_logs = np.clip(y[:count], log_floor, ln_eps_cap)
        eps = np.exp(safe_logs)
        deps = np.where(y[:count] < ln_eps_cap, eps, 0.0)
        q = float(np.clip(y[count], 1e-9, 1.0))
        spin = float(np.clip(y[count+1], 0.0, 0.99999))
        alpha = alpha_0*q
        sr = sr_rates(q, spin)
        E_spin = np.zeros(count)
        if kerr is not None:
            # Both rate and real energy vary with spin in the tabulated model.
            E = kerr_values(q, spin)[1]
            def difference(ql, sl, qr, sr_right, width):
                left_rate, left_E = kerr_values(ql, sl)
                right_rate, right_E = kerr_values(qr, sr_right)
                return (right_rate-left_rate)/width, (right_E-left_E)/width
            ql, qr = max(1e-9, q-1.e-7), min(1., q+1.e-7)
            sl, ss = max(0., spin-1.e-7), min(.99999, spin+1.e-7)
            sr_q,E_q = difference(ql,spin,qr,spin,qr-ql)
            sr_spin,E_spin = difference(q,sl,q,ss,ss-sl)
            D = E + q*E_q
        else:
            E = spectrum.energy(n_arr, l_arr, alpha)
            E_q = alpha_0*spectrum.denergy(n_arr, l_arr, alpha)
            # D_i = d(α E_i)/dα, also used in the spin and Detweiler derivatives.
            D = E + q*E_q
            sr_q = np.zeros(count)
            sr_spin = np.zeros(count)
            root = np.sqrt(1.0-spin**2)
            rp = 1.0+root
            rp_prime = -spin/root
            omega_h = spin/(2.0*rp)
            omega_prime = 1.0/(2.0*rp)-spin*rp_prime/(2.0*rp**2)
            for i, (n, l, m) in enumerate(levels):
                margin = m*omega_h-alpha*E[i]
                if not include_absorption and margin <= 0:
                    continue
                k = np.arange(1, l+1)
                z = spin*m-2.0*rp*alpha*E[i]
                factors = k**2*(1.0-spin**2)+z**2
                log_g_alpha = np.sum(-4.0*rp*z*D[i]/factors)
                log_g_spin = np.sum((-2.0*k**2*spin
                                     +2.0*z*(m-2.0*rp_prime*alpha*E[i]))/factors)
                pref = rate_scale*_sr_prefactor(alpha, spin, n, l, m)
                sr_q[i] = alpha_0*pref*(margin*((4*l+4)/alpha+log_g_alpha)-D[i])
                sr_spin[i] = pref*(margin*(rp_prime/rp+log_g_spin)+m*omega_prime)

        jac = np.zeros((count+2, count+2))
        jac[np.arange(count), np.arange(count)] = -ann_rates(q)*deps
        transitions.add_log_jacobian(jac, eps, tr_rates(q))
        spin_factor = 2.0*alpha*E*spin-m_arr
        jac[count, :count] = -alpha_0*sr*E*deps
        jac[count+1, :count] = sr*deps*spin_factor/q**2

        # The remaining depletion-rate derivatives are smooth functions of q.
        step = min(1e-6, q/4.0)
        left, right = max(1e-9, q-step), min(1.0, q+step)
        ann_q = (ann_rates(right)-ann_rates(left))/(right-left)
        tr_q = (tr_rates(right)-tr_rates(left))/(right-left)
        jac[:count, count] = sr_q-ann_q*eps
        transitions.add_log_drift(jac[:count, count], eps, tr_q, direction=tr_rates(q))
        jac[:count, count+1] = sr_spin
        jac[count, count] = -alpha_0*np.dot(sr_q*E+sr*E_q, eps)
        jac[count, count+1] = -alpha_0*np.dot(sr_spin*E + sr*E_spin, eps)
        spin_rhs = np.dot(sr*eps, spin_factor)/q**2
        jac[count+1, count] = (np.dot(sr_q*eps, spin_factor)/q**2
                              +2.0*alpha_0*spin*np.dot(sr*D, eps)/q**2
                              -2.0*spin_rhs/q)
        jac[count+1, count+1] = (np.dot(sr_spin*eps, spin_factor)/q**2
                                +2.0*alpha*np.dot(sr*(E+spin*E_spin), eps)/q**2)
        si_drift, si_flux, si_jac, bh_jac = si.terms(safe_logs, q, spin, alpha_0, with_jacobian=True)
        jac[:count, :count] += si_jac
        jac[count, :count] += bh_jac[0]
        jac[count+1, :count] += bh_jac[1]/q**2-2*spin*bh_jac[0]/q
        for column, value, lo, hi in ((count, q, 1e-9, 1.0), (count+1, spin, 0.0, 0.99999)):
            h = min(1e-6, max(value, 1e-6)/4)
            left, right = max(lo, value-h), min(hi, value+h)
            ql, al = (left, spin) if column == count else (q, left)
            qr, ar = (right, spin) if column == count else (q, right)
            dl, fl, _, _ = si.terms(safe_logs, ql, al, alpha_0)
            dr, fr, _, _ = si.terms(safe_logs, qr, ar, alpha_0)
            jac[:count, column] += (dr-dl)/(right-left)
            jac[count, column] += (fr[0]-fl[0])/(right-left)
            sl = fl[1]/ql**2-2*al*fl[0]/ql
            sr_si = fr[1]/qr**2-2*ar*fr[0]/qr
            jac[count+1, column] += (sr_si-sl)/(right-left)
        # Clip derivatives only where the RHS's trial-state extension clips.
        jac[:, :count] *= ((y[:count] > log_floor) & (y[:count] < ln_eps_cap))[None, :]
        floor_drift = odes(tau, y)[:count]
        jac[np.flatnonzero((y[:count] <= log_floor) & (floor_drift == 0)), :] = 0.0
        if not 1e-9 <= y[count] <= 1.0:
            jac[:, count] = 0.0
        if not 0.0 <= y[count+1] <= 0.99999:
            jac[:, count+1] = 0.0
        return jac

    initial_rates = sr_rates(1.0, a_star_0)
    active = np.flatnonzero(initial_rates > 0)
    if not len(active):
        print(f"No initially superradiant levels at alpha={alpha_0:g}.")
        return None
    dom_idx = int(np.argmax(initial_rates))
    dominant_level = levels[dom_idx]
    g_dom = initial_rates[dom_idx]
    dom_m = dominant_level[2]
    omega_dom = spectrum.energy(*dominant_level[:2], alpha_0)
    threshold = (alpha_0*kerr.threshold(alpha_0)[dom_idx] if kerr is not None
                 else alpha_0*omega_dom/dom_m)
    astar_f = min(4*threshold/(1+4*threshold**2), a_star_0)

    if tau_end is None:
        # Estimate growth from the dimensionless seed rather than N=1.
        efolds = max(1.0, np.log(max(a_star_0, epsilon_seed)/epsilon_seed))
        efolds += 10*np.log(10.0)
        phase1 = efolds/g_dom
        phase2 = [efolds/g for (_, _, m), g in zip(levels, sr_rates(1., astar_f)) if m > dom_m
                  if g > 0 and g >= g_dom/1e40]
        # Leave margin for rates to slow as earlier levels spin down the BH.
        tau_end = 10.0*(phase1 + max(phase2, default=0.0))
    if tau_end_factor is not None:
        tau_end *= tau_end_factor
    _positive_finite('integration end time', tau_end)

    print(f"Dimensionless BHSR: alpha_0={alpha_0:g}, a_star_0={a_star_0:g}, "
          f"n<={max_n}, epsilon_seed={epsilon_seed:g}")
    if seed_mode == 'axion_count':
        print(f'Initial seed: {initial_axions_per_level:g} axion(s) per level at M0={seed_mass_solar:g} solar masses; epsilon={epsilon_seed:.12g}')
    else:
        print(f'Initial seed: fixed epsilon={epsilon_seed:.12g}; one-axion source={one:.12g}')
    print(f"Tracking {count} levels, {len(pairs)} {transition_model} transitions; tau_end={tau_end:.4e}")
    y0 = [np.log(epsilon_seed)]*count + [1.0, a_star_0]
    # Growth, transitions and late annihilation span many orders of magnitude.
    # An implicit solver can reject large trial steps without overflowing the
    # rate formulae, and handles depleted modes without explicit-step stiffness.
    started = last_report = time.monotonic()

    def integration_progress(tau, y):
        # This constant, nonterminal event reports accepted steps only.
        # The timer affects logging, never the equations or stopping time.
        nonlocal last_report
        now = time.monotonic()
        if now-last_report >= 5.0:
            print(f"Integrating ({now-started:.0f}s elapsed): tau={tau:.4e}, "
                  f"M/M_initial={y[count]:.6f}, spin={y[count+1]:.6f}",
                  flush=True)
            last_report = now
        return 1.0

    bn = 1024*np.pi*(fa_GeV/M_PL_GEV)**2/(9*alpha_0**3)*np.array([(n/2)**4 for n,l,m in levels])
    def bosenova_threshold(tau, y):
        return float(np.min(np.log(bn)-y[:count]))
    bosenova_threshold.terminal = True
    bosenova_threshold.direction = -1
    integration_events = (integration_progress, bosenova_threshold) if si.enabled else integration_progress
    print(f"Integrating with {solver_method}; progress is reported about every 5 seconds. "
          "Large multilevel runs can take a few minutes.", flush=True)
    def integrate_interval(start, end, initial, *, max_step=np.inf):
        solution = solve_ivp(
            odes, (start, end), initial, method=solver_method, jac=jacobian,
            rtol=1e-9, atol=1e-12, dense_output=samples_per_decade > 0, max_step=max_step,
            events=integration_events)
        if not solution.success:
            raise RuntimeError(f"Dimensionless integration failed: {solution.message}")
        if not np.all(np.isfinite(solution.y)):
            raise RuntimeError("Integration returned non-finite accepted states")
        q_values, spin_values = solution.y[count:]
        tolerance = 1e-8
        if (np.any(q_values <= 0) or np.any(q_values > 1.0+tolerance)
                or np.any(spin_values < -tolerance)
                or np.any(spin_values > a_star_0+tolerance)
                or np.any(solution.y[:count] > ln_eps_cap[:, None]+tolerance)):
            raise RuntimeError("Integration returned an accepted state outside the physical bounds")
        return solution

    # Resolve the initial growth with genuine integration steps as well as
    # dense output. Once that window ends, remove the extra step ceiling so
    # the late stiff tail remains efficient. The ODE/time variable is unchanged.
    grid_start = min(tau_end/100, 1e-3/g_dom)
    first_end = tau_end
    first_max_step = np.inf
    if early_step_efolds is not None:
        first_end = min(tau_end, max(1.0, np.log(1e-2/epsilon_seed)+10)/g_dom)
        first_max_step = early_step_efolds/g_dom
    sol = integrate_interval(0.0, first_end, y0, max_step=first_max_step)
    solutions = [sol]
    time_segments = [sol.t]
    state_segments = [sol.y]
    if sol.status == 0 and first_end < tau_end:
        sol = integrate_interval(first_end, tau_end, sol.y[:, -1])
        solutions.append(sol)
        time_segments.append(sol.t[1:]); state_segments.append(sol.y[:, 1:])
    peak_logs = np.concatenate(state_segments,axis=1)[:count].max(axis=1)

    if automatic_end and decay_decades > 0:
        # After the growth stage, estimate annihilation tails from the actual
        # populations and mass. For d eps/d tau=-A eps**2, the time to fall
        # from eps_now to eps_target is (1/eps_target-1/eps_now)/A.
        # Ignore seed-level/negligible populations so they cannot set an
        # arbitrarily long horizon. All levels remain in the coupled ODE.
        for extension in range(5):
            final = sol.y[:, -1]
            target_logs = peak_logs-decay_decades*np.log(10.0)
            significant = peak_logs >= max(
                np.log(epsilon_seed)+np.log(100.0),
                peak_logs.max()+np.log(1e-6))
            coefficients = ann_rates(float(final[count]))
            pending = significant & (coefficients > 0) & (final[:count] > target_logs)
            if not np.any(pending):
                break
            if extension == 4:
                import warnings
                warnings.warn(
                    "The automatic window ended before all significant levels "
                    "reached the requested decay. Set tau_end explicitly to "
                    "inspect a longer interval.", RuntimeWarning, stacklevel=2)
                break
            remaining = ((np.exp(-target_logs[pending])
                          - np.exp(-final[:count][pending]))/coefficients[pending])
            next_end = max(2.0*sol.t[-1], sol.t[-1]+1.25*float(remaining.max()))
            _positive_finite('automatic decay end time', next_end)
            print(f"Extending through annihilation decay: tau={sol.t[-1]:.4e} "
                  f"to {next_end:.4e} "
                  f"(target: {decay_decades:g} decades below peak).", flush=True)
            sol = integrate_interval(sol.t[-1], next_end, final)
            solutions.append(sol)
            time_segments.append(sol.t[1:])
            state_segments.append(sol.y[:, 1:])
            peak_logs = np.maximum(peak_logs, sol.y[:count].max(axis=1))

    solver_steps = sum(len(part.t)-1 for part in solutions)
    solver_evaluations = sum(part.nfev for part in solutions)
    sampled_times, sampled_states = [], []
    for j, part in enumerate(solutions):
        t_saved, y_saved = sample_continuous_solution(
            part, count, grid_start, samples_per_decade=samples_per_decade,
            max_log10_change=max_log10_change, max_spin_change=max_spin_change,
            epsilon_seed=epsilon_seed)
        sampled_times.append(t_saved if j == 0 else t_saved[1:])
        sampled_states.append(y_saved if j == 0 else y_saved[:, 1:])
    tau = np.concatenate(sampled_times)
    state = np.concatenate(sampled_states, axis=1)
    # Dense-output samples are checked as well as the accepted step endpoints.
    if not np.all(np.isfinite(state)):
        raise RuntimeError('Non-finite dense-output state')
    if (np.any(state[:count] > ln_eps_cap[:,None]+1e-8)
        or np.any(state[count] <= 0) or np.any(state[count] > 1+1e-8)
        or np.any(state[count+1] < -1e-8) or np.any(state[count+1] > a_star_0+1e-8)):
        raise RuntimeError('Dense output left the physical state bounds; use smaller integration steps')
    print(f'Accepted solver steps: {solver_steps}; RHS evaluations: {solver_evaluations}; saved samples: {len(tau)}')
    q, spin = state[count:]
    if kerr is not None and np.min(q*alpha_0)<.007:
        raise ValueError("Accepted state outside the Kerr grid")
    state[:count] = np.maximum(state[:count], log_floor)
    eps = np.exp(state[:count])
    si.check_coverage(alpha_0*q)
    print(f"ODE solver reached tau={tau[-1]:.4e}; computing strain outputs ...",
          flush=True)
    alpha = alpha_0*q
    sr = np.empty((count, len(tau)))
    ann = np.empty_like(sr)
    tr = np.empty((len(pairs), len(tau)))
    last_report = time.monotonic()
    for column, (qi, ai) in enumerate(zip(q, spin)):
        sr[:, column] = sr_rates(qi, ai)
        ann[:, column] = ann_rates(qi)
        tr[:, column] = tr_rates(qi)
        now = time.monotonic()
        if now-last_report >= 5.0:
            print(f"Preparing strains: {column+1}/{len(tau)} time samples "
                  f"({now-started:.0f}s elapsed)", flush=True)
            last_report = now
    w_ann = 2*spectrum.energy(n_arr[:, None], l_arr[:, None], alpha)
    w_ann_initial = 2*spectrum.energy(n_arr, l_arr, alpha_0)
    if np.any(w_ann <= 0):
        raise ValueError("Non-positive annihilation frequency in hydrogenic model")
    h_ann = eps*np.sqrt(8.0*ann/w_ann)
    w_tr = np.empty((len(pairs), len(tau)))
    h_tr = np.empty_like(w_tr)
    w_tr_initial = np.empty(len(pairs))
    for p, (i, j, ni, li, nj, lj) in enumerate(pairs):
        w_tr[p] = np.abs(spectrum.gap(ni, li, nj, lj, alpha))
        w_tr_initial[p] = abs(spectrum.gap(ni, li, nj, lj, alpha_0))
        h_tr[p] = transition_strain(eps[i], eps[j], tr[p], w_tr[p], one)

    print(f"Integration complete: {len(tau)} samples; "
          f"M/M_initial={q[-1]:.6f}, a_star={spin[-1]:.6f}")
    si_fluxes = np.column_stack([si.terms(state[:count, k], qi, ai, alpha_0)[1]
                                 for k, (qi, ai) in enumerate(zip(q, spin))])
    termination_reason = 'bosenova threshold (perturbative model stopped)' if sol.status == 1 else 'completed'
    if sol.status == 1:
        warnings.warn(termination_reason, RuntimeWarning)
    return DimensionlessResults(
        seed_mode=seed_mode, seed_mass_solar=seed_mass_solar, spectrum_order=4, curvature_211=curvature_211, one_axion_epsilon=one,
        initial_axions_per_level=initial_axions_per_level,
        reference_mass_solar=float(M_BH_solar or 0.0),
        output_samples_per_decade=float(samples_per_decade),
        output_max_log10_change=float(max_log10_change), output_max_spin_change=float(max_spin_change),
        solver_accepted_steps=solver_steps, solver_function_evaluations=solver_evaluations,
        output_sampling='log-time + adaptive dense output + accepted endpoints' if samples_per_decade else 'accepted solver endpoints',
        early_step_efolds=float(early_step_efolds) if early_step_efolds is not None else 0.0,
        fa_GeV=float(fa_GeV), include_absorption=include_absorption,
        include_truncation_levels=include_truncation_levels, rate_bounds=rate_bounds,
        si_channel_labels=si.labels, si_fluxes=si_fluxes, termination_reason=termination_reason,
        a_star_0=a_star_0, alpha_0=alpha_0, max_n=max_n,
        epsilon_seed=epsilon_seed, LEVELS=levels, ann_available=ann_available,
        sr_model=sr_model, transition_model=transition_model, tr_pairs_idx=pairs, tau=tau, ln_eps_all=state[:count], eps_all=eps,
        Mtil=q, astar=spin, g_sr_all=sr, ann_coeff_all=ann,
        tr_coeff_matrix=tr, h_dimless_all=h_ann, h_dimless_tr=h_tr,
        omega_ann_over_mu=w_ann, omega_tr_over_mu=w_tr,
        omega_ann_initial_over_mu=w_ann_initial,
        omega_tr_initial_over_mu=w_tr_initial, astar_f=astar_f,
        active_levels_t0=len(active), dominant_level=dominant_level)


def to_physical(results: DimensionlessResults, M_BH_solar: float,
                r_kpc: float = 1.0):
    """Convert a saved/in-memory solution without integrating again.

    Trajectories with a Bose source require the recorded initial mass.
    For mass-free fixed-epsilon trajectories, alpha_0 stays fixed, N scales
    as mass**2, time as mass, strain as mass/distance and frequency as 1/mass. Peak tables use instantaneous frequencies for the updated spectrum.
    """
    if not isinstance(results, DimensionlessResults):
        raise TypeError("to_physical expects a DimensionlessResults object")
    _positive_finite('M_BH_solar', M_BH_solar)
    _positive_finite('r_kpc', r_kpc)
    if results.one_axion_epsilon and not np.isclose(
            results.one_axion_epsilon, (float(M_BH_solar)*M_SUN_PLANCK)**-2, rtol=1e-12, atol=0):
        raise ValueError("Bose-enhanced trajectories depend on initial mass. Rerun at the requested mass.")
    if results.seed_mode == 'axion_count' and not np.isclose(M_BH_solar,results.seed_mass_solar,rtol=1e-12,atol=0):
        raise ValueError(f'This trajectory starts with {results.initial_axions_per_level:g} axion(s) per level at {results.seed_mass_solar:g} solar masses. Rerun at the requested mass to preserve that seed; mass rescaling is only available for explicit fixed-epsilon experiments.')
    M0 = M_BH_solar*M_SUN_PLANCK
    norm = M0**2
    mu = results.alpha_0/M0
    time_unit = M0*T_PL_S/results.alpha_0
    N = norm*results.eps_all
    M_BH = M0*results.Mtil
    m_arr = np.array([m for n, l, m in results.LEVELS])
    J_cloud = m_arr @ N
    J_BH = results.astar*M_BH**2
    J_total = J_BH+J_cloud
    M_irr = np.array([irreducible_mass(m, a)
                      for m, a in zip(M_BH, results.astar)])
    g_ann = results.ann_coeff_all/norm
    return SimulationResults(
        M_BH_solar=M_BH_solar, a_star_0=results.a_star_0,
        alpha_0=results.alpha_0, max_n=results.max_n, M0=M0, MU=mu,
        TAU_TO_YR=time_unit/YEAR_S, LEVELS=results.LEVELS,
        _L_ARR=np.array([l for n, l, m in results.LEVELS]), _M_ARR=m_arr,
        N_LEVELS=results.N_LEVELS, ann_available=results.ann_available,
        tr_pairs_idx=results.tr_pairs_idx, tau=results.tau,
        lnN_all=results.ln_eps_all+np.log(norm), NORM=norm,
        eps_all=results.eps_all, Mtil=results.Mtil, astar=results.astar,
        t_yr=results.tau*time_unit/YEAR_S, N_all=N, alpha=results.alpha,
        M_BH=M_BH, J_cloud=J_cloud, M_cloud=(mu*(results.omega_ann_over_mu*N).sum(axis=0)/2
                                                if results.spectrum_order == 4 else mu*N.sum(axis=0)),
        J_BH=J_BH, J_total=J_total,
        dJ_frac=np.abs((J_total-J_total[0])/J_total[0]), M_irr=M_irr,
        E_rot=M_BH-M_irr, dM_irr=M_irr-M_irr[0],
        g_sr_all=results.g_sr_all, g_ann_all=g_ann,
        h_all=results.h_dimless_all*M0/(r_kpc*KPC_PLANCK),
        h_dimless_all=results.h_dimless_all,
        f_gw_hz=results.omega_ann_initial_over_mu*mu*OMEGA_PL_TO_HZ,
        P_GW_total=(2.0*g_ann*N**2).sum(axis=0),
        g_tr_matrix=results.tr_coeff_matrix/norm,
        h_tr_matrix=results.h_dimless_tr*M0/(r_kpc*KPC_PLANCK),
        h_dimless_tr=results.h_dimless_tr,
        f_tr_hz=results.omega_tr_initial_over_mu*mu*OMEGA_PL_TO_HZ,
        astar_f=results.astar_f, t_final_yr=results.tau[-1]*time_unit/YEAR_S,
        active_levels_t0=results.active_levels_t0,
        dominant_level=results.dominant_level, epsilon_seed=results.epsilon_seed,
        r_kpc=r_kpc, dimensionless=results)


def run_simulation(M_BH_solar=None, a_star_0=0.65, alpha_0=0.6,
                   max_n=6, tau_end_factor=None, epsilon_seed=None,
                   tau_end=None, decay_decades=3.0, fa_GeV=1e16,
                   include_absorption=True, include_truncation_levels=True,
                   data_dir=None, rate_bounds="julia", solver_method="Radau",
                      samples_per_decade=100, max_log10_change=0.1,
                      max_spin_change=1e-3, early_step_efolds=0.25,
                      initial_axions=None, transition_model="multipole", curvature_211=True,
                      sr_model="analytic"):
    """Run with one initial axion per level at the supplied physical mass.

    To run without a physical mass, explicitly choose epsilon_seed; that mode
    returns a mass-rescalable DimensionlessResults object.
    """
    if M_BH_solar is not None:
        _positive_finite('M_BH_solar', M_BH_solar)
    results = run_dimensionless(a_star_0=a_star_0, alpha_0=alpha_0,
                                max_n=max_n, epsilon_seed=epsilon_seed,
                                tau_end_factor=tau_end_factor, tau_end=tau_end,
                                decay_decades=decay_decades, fa_GeV=fa_GeV,
                                include_absorption=include_absorption,
                                include_truncation_levels=include_truncation_levels,
                                data_dir=data_dir, rate_bounds=rate_bounds, solver_method=solver_method,
                                samples_per_decade=samples_per_decade, max_log10_change=max_log10_change,
                                max_spin_change=max_spin_change, early_step_efolds=early_step_efolds,
                                M_BH_solar=M_BH_solar, initial_axions=initial_axions,
                                transition_model=transition_model, curvature_211=curvature_211, sr_model=sr_model)
    if results is None or M_BH_solar is None:
        return results
    return to_physical(results, M_BH_solar)


def _solution_prefix(results, root=DATA_ROOT, *, mass_solar=None):
    if isinstance(results, SimulationResults):
        mass_solar = results.M_BH_solar
        results = results.dimensionless
    if not isinstance(results, DimensionlessResults):
        raise TypeError("Expected a dimensionless solution or a physical conversion of one")
    if mass_solar is None:
        mass_solar = results.reference_mass_solar or results.seed_mass_solar or None
    if results.seed_mode == 'axion_count':
        seed = 'Nseed' + number(results.initial_axions_per_level)
    else:
        seed = 'eps' + number(results.epsilon_seed)
    tag = f'{seed}_abs{int(results.include_absorption)}_closure{int(results.include_truncation_levels)}'
    if results.transition_model != "legacy":
        tag += "_tr_" + results.transition_model
    if results.one_axion_epsilon:
        tag += "_bose"
    if results.spectrum_order != 2:
        tag += f"_E{results.spectrum_order}"
    if results.curvature_211:
        tag += "_curv211"
    if results.sr_model != "analytic":
        tag += "_sr_" + results.sr_model
    return run_prefix(root, alpha=results.alpha_0, mass_solar=mass_solar, fa_gev=results.fa_GeV,
                      max_n=results.max_n, spin=results.a_star_0, tag=tag)


def save_dimensionless(results, filepath=None, *, output_dir=DATA_ROOT):
    """Save a dimensionless self-interacting NPZ (schema 4), including the seed convention and reference mass.

    Accepts either DimensionlessResults or a converted SimulationResults.
    Only zero-source, mass-free fixed-epsilon trajectories remain rescalable.
    """
    if filepath is None:
        filepath = artifact(_solution_prefix(results, output_dir), 'evolution.npz')
    if isinstance(results, SimulationResults):
        results = results.dimensionless
    if not isinstance(results, DimensionlessResults):
        raise TypeError("save_dimensionless expects a dimensionless solution")
    filepath = Path(filepath)
    if filepath.suffix != '.npz':
        filepath = Path(str(filepath)+'.npz')
    filepath.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(vars(results))
    arrays['bose_enhancement'] = bool(results.one_axion_epsilon)
    arrays['schema_version'] = 4
    arrays['alpha'] = results.alpha
    arrays['LEVELS'] = np.asarray(results.LEVELS, dtype=int)
    arrays['ann_available'] = np.array([
        results.ann_available[(n, l)] for n, l, m in results.LEVELS], dtype=bool)
    arrays['tr_pairs_idx'] = np.asarray(results.tr_pairs_idx, dtype=int).reshape(-1, 6)
    arrays['level_labels'] = np.array([f'{n}{l}{m}' for n, l, m in results.LEVELS])
    arrays['tr_labels'] = np.array([
        f'{ni}{li}{li}->{nj}{lj}{lj}' for i, j, ni, li, nj, lj in results.tr_pairs_idx],
        dtype=str)
    np.savez_compressed(filepath, **arrays)
    guide = filepath.with_name(filepath.stem+'_rescaling.txt')
    guide.write_text(
        ('Dimensionless self-interacting BHSR solution (schema 4)\n'
        f'alpha_0={results.alpha_0!r}, a_star_0={results.a_star_0!r}, '
        f'max_n={results.max_n}, epsilon_seed={results.epsilon_seed!r}\n'
        f'transition_model={results.transition_model}\n'
        f'sr_model={results.sr_model}\n'
        f'curvature_211={results.curvature_211}\n'
        f'spectrum_order={results.spectrum_order}; signed coefficients specify the physical transition direction.\n'
        f'one_axion_epsilon={results.one_axion_epsilon!r} (zero disables spontaneous terms)\n') +
        (f'Initial seed: {results.initial_axions_per_level:g} axion(s) per level at {results.seed_mass_solar:g} solar masses; rerun for a different mass.\n'
         if results.seed_mode == 'axion_count' else
         ('Fixed initial epsilon with a physical Bose source. Rerun at each mass.\n'
          if results.one_axion_epsilon else 'Scale-free initial epsilon. Physical initial count changes under mass rescaling.\n')) +
        f'fa_GeV={results.fa_GeV!r}; hold fa/M_pl fixed under mass rescaling.\n'
        'tau=mu*t; q=M/M_initial; epsilon=N/(G*M_initial**2).\n'
        'Load with load_dimensionless(path), then to_physical(solution, M_solar).\n'
        'Or use rescale_to_mass(path, M_solar, r_kpc=1.0) for a dictionary.\n'
        'Only with scale-free fixed epsilon and zero one_axion_epsilon, at fixed alpha_0 and spin, N scales as M**2, t as M, '
        'h as M/d, frequency and axion mass as 1/M.\n', encoding='utf-8')
    print(f'Dimensionless results saved to {filepath}')
    return str(filepath)


def load_dimensionless(filepath):
    """Load schema 3 (legacy fixed-epsilon) or schema 4 (seed convention recorded)."""
    with np.load(filepath, allow_pickle=False) as data:
        if 'schema_version' not in data or int(data['schema_version']) not in (3,4):
            raise ValueError('This module requires a schema-3/4 self-interacting archive; use the original module for its older archives.')
        fields = {}
        for name, definition in DimensionlessResults.__dataclass_fields__.items():
            if name in data:
                fields[name] = data[name].copy()
            elif definition.default is not MISSING:
                fields[name] = definition.default
            else:
                raise ValueError(f'Missing required archive field: {name}')
    for name in ('a_star_0', 'alpha_0', 'epsilon_seed', 'astar_f', 'fa_GeV', 'output_samples_per_decade', 'output_max_log10_change', 'output_max_spin_change', 'early_step_efolds', 'seed_mass_solar', 'initial_axions_per_level', 'reference_mass_solar', 'one_axion_epsilon'):
        fields[name] = float(fields[name])
    for name in ('spectrum_order', 'max_n', 'active_levels_t0', 'solver_accepted_steps', 'solver_function_evaluations'):
        fields[name] = int(fields[name])
    for name in ('include_absorption', 'include_truncation_levels', 'curvature_211'):
        fields[name] = bool(fields[name])
    for name in ('rate_bounds', 'termination_reason', 'output_sampling', 'seed_mode', 'transition_model', 'sr_model'):
        fields[name] = str(fields[name])
    fields['LEVELS'] = [tuple(map(int, row)) for row in fields['LEVELS']]
    fields['ann_available'] = {
        (n, l): bool(available) for (n, l, m), available
        in zip(fields['LEVELS'], fields['ann_available'])}
    fields['tr_pairs_idx'] = [tuple(map(int, row)) for row in fields['tr_pairs_idx']]
    fields['dominant_level'] = tuple(map(int, fields['dominant_level']))
    if fields['seed_mode'] not in ('fixed_epsilon','axion_count'):
        raise ValueError('Unknown archive seed convention')
    if fields['seed_mode'] == 'axion_count':
        expected, _, _, _ = resolve_initial_seed(M_BH_solar=fields['seed_mass_solar'],
                                                 initial_axions=fields['initial_axions_per_level'])
        if not np.isclose(fields['epsilon_seed'],expected,rtol=1e-12,atol=0):
            raise ValueError('Archive seed count, mass and epsilon are inconsistent')
    return DimensionlessResults(**fields)


def rescale_to_mass(filepath, M_new_solar, r_kpc=1.0):
    """Return physical arrays at any mass/distance, with no ODE integration.

    Legacy fixed-epsilon archives remain rescalable at fixed dimensionless
    inputs. Physical-count archives reject a different mass: they need a rerun.
    Use to_physical(load_dimensionless(path), mass) for plotting/peak tables.
    """
    _positive_finite('M_new_solar', M_new_solar)
    _positive_finite('r_kpc', r_kpc)
    with np.load(filepath, allow_pickle=False) as data:
        is_new = 'schema_version' in data
        if not is_new:
            import warnings
            warnings.warn('Legacy archive: rescaling preserves its reference '
                          'dimensionless seed, not N_initial=1 at the new mass.',
                          UserWarning, stacklevel=2)
            alpha_0 = float(data['alpha_0'])
            M0 = M_new_solar*M_SUN_PLANCK
            mu = alpha_0/M0
            return {
                **{key: data[key].copy() for key in
                   ('tau', 'eps_all', 'Mtil', 'astar', 'alpha', 'level_labels', 'tr_labels')},
                't_yr': data['tau']*M_new_solar*GM_SUN_OVER_C3/(alpha_0*YEAR_S),
                'N_all': M0**2*data['eps_all'],
                'h_ann': data['h_dimless_all']*M0/(r_kpc*KPC_PLANCK),
                'h_tr': data['h_dimless_tr']*M0/(r_kpc*KPC_PLANCK),
                'f_gw_hz': data['f_gw_hz']*float(data['M0_solar'])/M_new_solar,
                'f_tr_hz': data['f_tr_hz']*float(data['M0_solar'])/M_new_solar,
                'M_planck': M0, 'alpha_0': alpha_0,
                'a_star_0': float(data['a_star_0']), 'r_kpc': r_kpc,
                'mu_eV': mu*HBAR_EV_S/T_PL_S,
            }
    dim = load_dimensionless(filepath)
    physical = to_physical(dim, M_new_solar, r_kpc)
    return {
        'tau': dim.tau, 'eps_all': dim.eps_all, 'Mtil': dim.Mtil,
        'astar': dim.astar, 'alpha': dim.alpha, 't_yr': physical.t_yr,
        'N_all': physical.N_all, 'h_ann': physical.h_all,
        'h_tr': physical.h_tr_matrix, 'f_gw_hz': physical.f_gw_hz,
        'f_tr_hz': physical.f_tr_hz, 'M_planck': physical.M0,
        'M_BH_solar': M_new_solar, 'alpha_0': dim.alpha_0,
        'a_star_0': dim.a_star_0, 'epsilon_seed': dim.epsilon_seed,
        'r_kpc': r_kpc, 'mu_eV': physical.MU*HBAR_EV_S/T_PL_S,
        'level_labels': np.array([f'{n}{l}{m}' for n, l, m in dim.LEVELS]),
        'tr_labels': np.array([f'{ni}{li}{li}->{nj}{lj}{lj}'
                               for i, j, ni, li, nj, lj in dim.tr_pairs_idx]),
    }


def compute_peak_characteristics(results: SimulationResults):
    """
    Compute for each annihilation level and transition pair:
    - peak strain h_max (at results.r_kpc)
    - FWHM (full width at half maximum) in years
    - time of peak t_peak [yr]
    - frequency of emission [Hz]

    Returns two lists of dicts, sorted by decreasing peak strain.
    """
    if results is None:
        return [], []

    t_yr = results.t_yr
    LEVELS = results.LEVELS
    h_all = results.h_all
    f_gw_hz = results.f_gw_hz

    # ── Annihilation peaks ────────────────────────────────────────────
    ann_char = []
    for k, (n, l, m) in enumerate(LEVELS):
        h = h_all[k]
        h_max = np.max(h)
        if h_max <= 0:
            continue

        idx_peak = int(np.argmax(h))
        t_peak = t_yr[idx_peak]
        half_max = h_max / 2.0

        # Find indices where strain >= half max
        above = np.where(h >= half_max)[0]
        fwhm = 0.0
        if len(above) > 0:
            # Split into contiguous blocks
            blocks = np.split(above, np.where(np.diff(above) != 1)[0] + 1)
            # Find block containing the peak index
            for blk in blocks:
                if idx_peak in blk:
                    if len(blk) > 1:
                        fwhm = t_yr[blk[-1]] - t_yr[blk[0]]
                    break

        ann_char.append({
            'label': f"|{n}{l}{m}⟩",
            'peak_strain': h_max,
            'fwhm_yr': fwhm,
            't_peak_yr': t_peak,
            'frequency_hz': peak_frequency(results, k, idx_peak, OMEGA_PL_TO_HZ)
        })

    # ── Transition peaks ──────────────────────────────────────────────
    tr_char = []
    TR_PAIRS_IDX = results.tr_pairs_idx
    h_tr_matrix = results.h_tr_matrix
    f_tr_hz = results.f_tr_hz

    for p, (idx_i, idx_j, n_i, l_i, n_j, l_j) in enumerate(TR_PAIRS_IDX):
        h = h_tr_matrix[p]
        h_max = np.max(h)
        if h_max <= 0:
            continue

        idx_peak = int(np.argmax(h))
        t_peak = t_yr[idx_peak]
        half_max = h_max / 2.0

        above = np.where(h >= half_max)[0]
        fwhm = 0.0
        if len(above) > 0:
            blocks = np.split(above, np.where(np.diff(above) != 1)[0] + 1)
            for blk in blocks:
                if idx_peak in blk:
                    if len(blk) > 1:
                        fwhm = t_yr[blk[-1]] - t_yr[blk[0]]
                    break

        if results.g_tr_matrix[p, idx_peak] < 0:
            n_i, l_i, n_j, l_j = n_j, l_j, n_i, l_i
        tr_char.append({
            'label': f"|{n_i}{l_i}{l_i}⟩→|{n_j}{l_j}{l_j}⟩",
            'peak_strain': h_max,
            'fwhm_yr': fwhm,
            't_peak_yr': t_peak,
            'frequency_hz': peak_frequency(results, p, idx_peak, OMEGA_PL_TO_HZ, transition=True)
        })

    # Sort by decreasing peak strain
    ann_char.sort(key=lambda x: x['peak_strain'], reverse=True)
    tr_char.sort(key=lambda x: x['peak_strain'], reverse=True)

    return ann_char, tr_char


def print_peak_tables(ann_char, tr_char):
    """Print formatted tables of peak characteristics to console."""
    # ── Annihilation table ────────────────────────────────────────────
    if ann_char:
        print("\n" + "=" * 110)
        print("  Annihilation Peak Characteristics (sorted by decreasing peak strain)")
        print("=" * 110)
        header = (f"{'Level':<16} {'Peak Strain':>15} {'FWHM [yr]':>15} "
                  f"{'t_peak [yr]':>18} {'Frequency [Hz]':>18}")
        print(header)
        print("-" * 110)
        for entry in ann_char:
            print(f"{entry['label']:<16} {entry['peak_strain']:>15.3e} "
                  f"{entry['fwhm_yr']:>15.3e} {entry['t_peak_yr']:>18.3e} "
                  f"{entry['frequency_hz']:>18.3e}")
    else:
        print("\nNo annihilation peaks to display.")

    # ── Transition table ──────────────────────────────────────────────
    if tr_char:
        print("\n" + "=" * 110)
        print("  Transition Peak Characteristics (sorted by decreasing peak strain)")
        print("=" * 110)
        header = (f"{'Transition':<28} {'Peak Strain':>15} {'FWHM [yr]':>15} "
                  f"{'t_peak [yr]':>18} {'Frequency [Hz]':>18}")
        print(header)
        print("-" * 110)
        for entry in tr_char:
            print(f"{entry['label']:<28} {entry['peak_strain']:>15.3e} "
                  f"{entry['fwhm_yr']:>15.3e} {entry['t_peak_yr']:>18.3e} "
                  f"{entry['frequency_hz']:>18.3e}")
    else:
        print("\nNo transition peaks to display.")

    print("=" * 110)


def save_peak_tables(ann_char, tr_char, results: SimulationResults, output_dir=None, *, prefix=None):
    """Write the peak tables alongside the run, or into an explicit directory."""
    if results is None:
        return
    if results.r_kpc != 1.0:
        raise ValueError("Detector peak tables require strains at 1 kpc; "
                         "convert with to_physical(dim, mass, r_kpc=1.0).")

    if prefix is None:
        prefix = _solution_prefix(results)
    if output_dir is not None:
        prefix = Path(output_dir)/prefix.name
    prefix.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ['label', 'peak_strain', 'fwhm_yr', 't_peak_yr', 'frequency_hz']

    # Annihilation table
    if ann_char:
        ann_path = artifact(prefix, 'peaks_annihilation.dat')
        with open(ann_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
            writer.writeheader()
            for entry in ann_char:
                writer.writerow({k: entry[k] for k in fieldnames})
        print(f"Saved annihilation peak table to {ann_path}")

    # Transition table
    if tr_char:
        tr_path = artifact(prefix, 'peaks_transitions.dat')
        with open(tr_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
            writer.writeheader()
            for entry in tr_char:
                writer.writerow({k: entry[k] for k in fieldnames})
        print(f"Saved transition peak table to {tr_path}")

# ══════════════════════════════════════════════════════════════════════
# Plotting functions
# ══════════════════════════════════════════════════════════════════════

# Colour scheme: one colour per l value
_L_COLORS = {
    1: "#1f77b4",   # blue
    2: "#d62728",   # red
    3: "#2ca02c",   # green
    4: "#9467bd",   # purple
    5: "#8c564b",   # brown
    6: "#e377c2",   # pink
    7: "#7f7f7f",   # grey
}
_LSTYLES = ["-", "--", "-.", ":", (0,(3,1,1,1)), (0,(5,2)), (0,(1,1))]

def level_style(n, l):
    """Return (color, linestyle, linewidth) for level (n,l)."""
    base_col = _L_COLORS.get(l, 'k')
    n_idx = n - (l + 1)          # 0 for lowest n in this l-group
    ls = _LSTYLES[n_idx % len(_LSTYLES)]
    lw = max(2.0 - 0.2 * n_idx, 0.8)
    return base_col, ls, lw


def occupation_level_styles(levels):
    """Shared state colours/linestyles for occupation and strain figures."""
    # ── Colour palettes ───────────────────────────────────────────────
    _N2_BLUES = ["#1565C0", "#42A5F5", "#0288D1", "#29B6F6"]   # darkest first
    _N3_REDS  = ["#8B0000", "#C62828", "#D32F2F", "#E57373"]   # darkest first
    _LS_CYCLE = ["-", "--", "-.", ":"]

    # Pre-compute (colour, linestyle, linewidth) for every level in order
    _n2_idx, _n3_idx = 0, 0
    level_style_map = {}
    for (n, l, m) in levels:
        if n == 2:
            col = _N2_BLUES[_n2_idx % len(_N2_BLUES)]
            _n2_idx += 1
        elif n == 3:
            col = _N3_REDS[_n3_idx % len(_N3_REDS)]
            _n3_idx += 1
        else:
            col, _, _ = level_style(n, l)        # fallback for n > 3
        ls = _LS_CYCLE[(l - 1) % len(_LS_CYCLE)]
        level_style_map[(n, l, m)] = (col, ls, 1.8)

    return level_style_map


def plot_occupations_and_spin(results, save_path=None, units="dimensionless"):
    """Plot spin and log10 occupation, dimensionless by default.

    units="dimensionless" accepts DimensionlessResults or SimulationResults
    and displays tau=mu*t and epsilon=N/(G*M_initial**2).
    units="physical" requires a result converted with to_physical(), and
    displays years and N. No mass conversion is performed by this function.
    """
    if results is None:
        print("No simulation results to plot.")
        return

    if units not in ("dimensionless", "physical"):
        raise ValueError('units must be "dimensionless" or "physical"')
    if isinstance(results, DimensionlessResults):
        log_eps = results.ln_eps_all/np.log(10)
    elif isinstance(results, SimulationResults):
        log_eps = (results.lnN_all-np.log(results.NORM))/np.log(10)
    else:
        raise TypeError("Expected DimensionlessResults or SimulationResults")
    if units == "dimensionless":
        plot_time = results.tau
        log_population = log_eps
        xlabel = r"$\tau = \mu_a t$"
        ylabel = r"$\log_{10}\,\epsilon_i$"
        floor = np.log10(results.epsilon_seed)
    else:
        if not isinstance(results, SimulationResults):
            raise ValueError("Physical axes require to_physical(solution, M_BH_solar)")
        plot_time = results.t_yr
        log_population = results.lnN_all/np.log(10)
        xlabel = r"$t$ [yr]"
        ylabel = r"$\log_{10}\,N_i$"
        floor = float(log_population[:, 0].min())
    astar = results.astar
    LEVELS = results.LEVELS

    level_style_map = occupation_level_styles(LEVELS)

    color_spin = "k"

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })

    fig_main = plt.figure(figsize=(5, 4))
    gs_main  = GridSpec(2, 1, figure=fig_main,
                        height_ratios=[0.5, 3.5], hspace=0.1)
    ax_spin  = fig_main.add_subplot(gs_main[0])
    ax_main  = fig_main.add_subplot(gs_main[1], sharex=ax_spin)

    # ── Spin panel ────────────────────────────────────────────────────
    ax_spin.plot(plot_time, astar, color='k', lw=1.2)
    ax_spin.set_ylabel(r"$\tilde{a}$", fontsize=11)
    ax_spin.tick_params(axis="y", labelsize=9)
    ax_spin.tick_params(axis="x", labelbottom=False)
    ax_spin.set_ylim(-0.05, 1.10)
    ax_spin.set_yticks([0.0, 0.5, 1.0])
    ax_spin.grid(True, alpha=0.25, linestyle="--")
    ax_spin.axhline(astar[-1], ls=":", color=color_spin, lw=0.8, alpha=0.55)

    # ã_f label pinned to the RIGHT edge of the axes at the final spin value
    ax_spin.annotate(
        fr"$\tilde{{a}}_f = {astar[-1]:.3f}$",
        xy=(1.0, astar[-1]),
        xycoords=("axes fraction", "data"),
        xytext=(-6, 5), textcoords="offset points",
        fontsize=8, color=color_spin,
        ha="right", va="bottom",
    )
    # ã_0 label at the left / top of the spin curve
    ax_spin.annotate(
        fr"$\tilde{{a}}_0 = {results.a_star_0}$",
        xy=(0.0, results.a_star_0),
        xycoords=("axes fraction", "data"),
        xytext=(6, -10), textcoords="offset points",
        fontsize=8, color=color_spin,
    )
    ax_spin.set_xscale("log")

    # ── Occupation panel ──────────────────────────────────────────────
    active_labels = []   # (latex_str, colour, peak_log_population) for inline labels

    for k, (n, l, m) in enumerate(LEVELS):
        col, ls, lw = level_style_map[(n, l, m)]
        is_active = log_eps[k].max() > np.log10(results.epsilon_seed)+0.5
        ax_main.plot(
            plot_time, log_population[k],
            color=col, ls=ls, lw=lw,
            alpha=1.0 if is_active else 0.25,
        )
        if is_active:
            active_labels.append(
                (rf"$|{n}{l}{m}\rangle$", col, float(log_population[k].max()))
            )

    ax_main.set_xlabel(xlabel, fontsize=12)
    ax_main.set_ylabel(ylabel, fontsize=12)
    ax_main.grid(True, alpha=0.25, linestyle="--")
    top = float(log_population.max())
    padding = max(1.0, 0.04*(top-floor))
    ax_main.set_ylim(floor-padding, top+padding)
    t_min_pos = plot_time[plot_time > 0][0] if np.any(plot_time > 0) else plot_time[1]
    ax_main.set_xlim(t_min_pos, plot_time[-1])
    ax_main.set_xscale("log")

    # ── Inline coloured text labels ───────────────────────────────────
    # Sort by descending peak so the tallest curve appears at the top
    active_labels.sort(key=lambda x: x[2], reverse=True)
    n_active = len(active_labels)

    if n_active > 0:
        x_axes  = 0.05          # left side in axes-fraction coords
        y_gap   = 0.08          # vertical spacing between labels (axes fraction)
        total_h = y_gap * (n_active - 1)
        y_top   = 0.50 + total_h / 2.0   # centre the block around y=0.5

        for i, (lbl, col, _) in enumerate(active_labels):
            ax_main.text(
                x_axes,
                y_top - i * y_gap,
                lbl,
                transform=ax_main.transAxes,
                fontsize=11, color=col,
                ha="left", va="center",
            )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig_main.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Main figure saved to {save_path}")
    return fig_main


def plot_gw_transitions(results: SimulationResults, save_path=None):
    """GW strain from transitions: spin + h_tr(t) per pair."""
    if results is None:
        return
    t_yr = results.t_yr
    astar = results.astar
    h_tr_matrix = results.h_tr_matrix
    f_tr_hz = results.f_tr_hz
    TR_PAIRS_IDX = results.tr_pairs_idx
    if len(TR_PAIRS_IDX) == 0 or not np.any(h_tr_matrix > 0):
        print("No transition GW strain to plot.")
        return

    color_spin = "firebrick"
    fig_tr = plt.figure(figsize=(8, 6))
    gs_tr = GridSpec(2, 1, figure=fig_tr, height_ratios=[0.5, 3.5], hspace=0.1)
    ax_tr_spin = fig_tr.add_subplot(gs_tr[0])
    ax_tr_h = fig_tr.add_subplot(gs_tr[1], sharex=ax_tr_spin)

    ax_tr_spin.plot(t_yr, astar, color='k', lw=1.2)
    ax_tr_spin.set_ylabel(r"$\tilde{a}$", fontsize=11)
    ax_tr_spin.tick_params(axis="y", labelsize=9)
    ax_tr_spin.tick_params(axis="x", labelbottom=False)
    ax_tr_spin.set_ylim(-0.05, 1.10)
    ax_tr_spin.set_yticks([0.0, 0.5, 1.0])
    ax_tr_spin.grid(True, alpha=0.25, linestyle="--")
    ax_tr_spin.axhline(astar[-1], ls=":", color=color_spin, lw=0.8, alpha=0.55)
    ax_tr_spin.set_xscale('log')

    for p, (idx_i, idx_j, n_i, l_i, n_j, l_j) in enumerate(TR_PAIRS_IDX):
        if h_tr_matrix[p].max() <= 0:
            continue
        col, ls, lw = level_style(n_i, l_i)
        peak = int(np.argmax(h_tr_matrix[p]))
        if results.g_tr_matrix[p, peak] < 0:
            n_i, l_i, n_j, l_j = n_j, l_j, n_i, l_i
        f_hz = peak_frequency(results, p, peak, OMEGA_PL_TO_HZ, transition=True)
        if f_hz >= 1e9: f_str = fr"$f={f_hz/1e9:.2g}$ GHz"
        elif f_hz >= 1e6: f_str = fr"$f={f_hz/1e6:.2g}$ MHz"
        elif f_hz >= 1e3: f_str = fr"$f={f_hz/1e3:.2g}$ kHz"
        else: f_str = fr"$f={f_hz:.2g}$ Hz"
        label = rf"$|{n_i}{l_i}{l_i}\rangle \to |{n_j}{l_j}{l_j}\rangle$ ({f_str})"
        ax_tr_h.semilogy(t_yr, np.maximum(h_tr_matrix[p], 1e-100),
                         color=col, ls=ls, lw=lw, label=label)
    ax_tr_h.set_xlabel(r"$t$  [yr]", fontsize=12)
    ax_tr_h.set_ylabel(fr"$h_{{\rm tr}}$ (at {results.r_kpc:g} kpc)", fontsize=12)
    ax_tr_h.grid(True, alpha=0.25, which="both", linestyle="--")
    ax_tr_h.legend(fontsize=8, loc="upper left", ncol=1)
    ax_tr_h.set_xscale('log')
    t_min_pos = t_yr[t_yr > 0][0] if np.any(t_yr > 0) else t_yr[1]
    ax_tr_h.set_xlim(t_min_pos, t_yr[-1])

    fig_tr.suptitle(
        fr"GW strain from axion transitions — $m=l$ levels (base $n\leq{results.max_n}$), "
        fr"$M_{{\rm BH}} = {results.M_BH_solar}\,M_\odot$, "
        fr"$\alpha_0 = {results.alpha_0}$, distance $= {results.r_kpc:g}\,\rm kpc$",
        fontsize=9, y=1.01)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig_tr.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Transition GW strain figure saved to {save_path}")
    return fig_tr


def plot_annihilation_rates(results: SimulationResults, save_path=None):
    """Diagnostic plot: annihilation rates over time."""
    if results is None:
        return
    g_ann_all = results.g_ann_all
    if not np.any(g_ann_all > 0):
        print("No positive annihilation rates to plot.")
        return
    t_yr = results.t_yr
    LEVELS = results.LEVELS

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    for k, (n, l, m) in enumerate(LEVELS):
        if g_ann_all[k].max() > 0:
            col, ls, lw = level_style(n, l)
            ax3.semilogy(t_yr, g_ann_all[k], color=col, ls=ls, lw=lw,
                         label=rf"$|{n}{l}{m}\rangle$")
    ax3.set_xlabel(r"$t$  [yr]", fontsize=12)
    ax3.set_ylabel(r"$\tilde{\Gamma}_a$", fontsize=12)
    ax3.set_title("Annihilation rates over time")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.25, which="both", linestyle="--")
    ax3.set_xscale('log')
    t_min_pos = t_yr[t_yr > 0][0] if np.any(t_yr > 0) else t_yr[1]
    ax3.set_xlim(t_min_pos, t_yr[-1])
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig3.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Annihilation rates plot saved to {save_path}")
    return fig3


def plot_diagnostics(results: SimulationResults, save_path=None):
    """2x2 diagnostic plot: SR rates, energy decomposition, angular momentum, phase-space."""
    if results is None:
        return
    t_yr = results.t_yr
    LEVELS = results.LEVELS
    g_sr_all = results.g_sr_all
    M_irr = results.M_irr
    E_rot = results.E_rot
    M_cloud = results.M_cloud
    J_BH = results.J_BH
    J_cloud = results.J_cloud
    J_total = results.J_total
    alpha = results.alpha
    astar = results.astar
    _M_ARR = results._M_ARR
    M_SUN_PLANCK = 9.137e37  # reuse local constant

    t_min_pos = t_yr[t_yr > 0][0] if np.any(t_yr > 0) else t_yr[1]
    t_max = t_yr[-1]

    fig2 = plt.figure(figsize=(13, 9))
    gs2 = GridSpec(2, 2, figure=fig2, hspace=0.42, wspace=0.34)
    s1 = fig2.add_subplot(gs2[0, 0])
    s2 = fig2.add_subplot(gs2[0, 1])
    s3 = fig2.add_subplot(gs2[1, 0])
    s4 = fig2.add_subplot(gs2[1, 1])
    tl = r"$t$  [yr]"

    # S1: SR rates
    for k, (n, l, m) in enumerate(LEVELS):
        col, ls, lw = level_style(n, l)
        label = rf"$|{n}{l}{m}\rangle$"
        show_label = g_sr_all[k].max() > g_sr_all[0].max() * 1e-6
        s1.semilogy(t_yr, np.maximum(g_sr_all[k], 1e-100),
                    color=col, ls=ls, lw=lw,
                    label=label if show_label else "_nolegend_")
    s1.set_xlabel(tl)
    s1.set_ylabel(r"$\tilde{\Gamma}_{\rm SR}$")
    s1.set_title("Superradiance rates")
    s1.legend(fontsize=7, ncol=2)
    s1.set_xscale('log')
    s1.set_xlim(t_min_pos, t_max)
    s1.grid(True, alpha=0.25, which="both", linestyle="--")

    # S2: Christodoulou-Ruffini decomposition
    s2.plot(t_yr, M_irr / M_SUN_PLANCK, color="firebrick", lw=1.8,
            label=r"$M_{\rm irr}$")
    s2.plot(t_yr, E_rot / M_SUN_PLANCK, color="darkorange", lw=1.8,
            label=r"$E_{\rm rot}$")
    s2.plot(t_yr, M_cloud / M_SUN_PLANCK, color="royalblue", lw=1.8, ls="--",
            label=r"$M_{\rm cloud}$")
    s2.axhline(E_rot[0] / M_SUN_PLANCK, ls=":", color="darkorange", lw=0.9, alpha=0.5)
    s2.set_xlabel(tl); s2.set_ylabel(r"Mass-energy  $[M_\odot]$")
    s2.set_title("Christodoulou--Ruffini decomposition")
    s2.legend(fontsize=9)
    s2.set_xscale('log')
    s2.set_xlim(t_min_pos, t_max)
    s2.grid(True, alpha=0.25, linestyle="--")

    # S3: Angular momentum budget
    J0 = J_total[0]
    s3.plot(t_yr, J_BH / J0, color="firebrick", lw=1.8,
            label=r"$J_{\rm BH}/J_0$")
    s3.plot(t_yr, J_cloud / J0, color="royalblue", lw=1.8,
            label=r"$J_{\rm cloud}/J_0$")
    s3.plot(t_yr, J_total / J0, "k--", lw=1.2, alpha=0.55,
            label=r"$J_{\rm total}$ (conserved)")
    s3.set_xlabel(tl); s3.set_ylabel(r"$J / J_0$")
    s3.set_title("Angular momentum budget")
    s3.legend(fontsize=9)
    s3.set_xscale('log')
    s3.set_xlim(t_min_pos, t_max)
    s3.grid(True, alpha=0.25, linestyle="--")

    # S4: Phase-space trajectory (α, ã)
    a_line = np.linspace(0.01, 0.9999, 500)
    for m_val in sorted(set(_M_ARR)):
        alpha_bnd = m_val * a_line / (2.0 * (1.0 + np.sqrt(1.0 - a_line**2)))
        col = _L_COLORS.get(m_val, 'k')
        s4.plot(alpha_bnd, a_line, ls="--", lw=1.0, color=col, alpha=0.7,
                label=rf"$m={m_val}$ boundary")
    s4.plot(alpha, astar, color="k", lw=2.0, label="BH trajectory")
    s4.scatter([alpha[0]], [astar[0]], color="green", s=80, zorder=5, label="Start")
    s4.scatter([alpha[-1]], [astar[-1]], color="red", s=80, zorder=5, label="End")
    s4.set_xlabel(r"$\alpha = GM\mu/\hbar c$")
    s4.set_ylabel(r"$\tilde{a}$")
    s4.set_title(r"Phase-space trajectory $(\alpha,\,\tilde{a})$")
    s4.legend(fontsize=7, ncol=2); s4.grid(True, alpha=0.25, linestyle="--")
    s4.set_xlim(0, results.alpha_0 * 1.15); s4.set_ylim(0, 1.0)

    fig2.suptitle(
        fr"Diagnostic plots — $m=l$ levels ($n \leq {results.max_n}$), "
        fr"$M_{{\rm BH}} = {results.M_BH_solar}\,M_\odot$, "
        fr"$\alpha_0 = {results.alpha_0}$, $\tilde{{a}}_0 = {results.a_star_0}$",
        fontsize=10, y=1.01)
    fig2.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig2.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Diagnostic figure saved to {save_path}")
    return fig2


# ══════════════════════════════════════════════════════════════════════
# Alpha sweep
# ══════════════════════════════════════════════════════════════════════

def run_alpha_sweep(*, alpha_values, fa_GeV=1e16, output_dir=None, **kwargs):
    """Explicit endpoints are required; save one archive per alpha and f_a."""
    results=[]
    for alpha in alpha_values:
        result=run_dimensionless(alpha_0=float(alpha), fa_GeV=fa_GeV, **kwargs)
        if result is not None:
            save_dimensionless(result, output_dir=output_dir or DATA_ROOT)
        results.append(result)
    return results


def automatic_plot_start_years(results, preferred_start=1e-3):
    """Show at least a decade before the first resolved growth/spin change.

    Keep the preferred 1e-3-year view when it already contains the early
    evolution. Ignore tiny fluctuations in unpopulated levels: activity means
    tenfold growth above that level's seed or a 1e-3 change in BH spin.
    This changes only the display; integration always starts at tau=0.
    """
    times = np.asarray(results.t_yr)
    dimensionless = results.dimensionless
    if dimensionless is None:
        log_eps = results.lnN_all-np.log(results.NORM)
    else:
        log_eps = dimensionless.ln_eps_all
    grew = np.any(log_eps-log_eps[:, :1] >= np.log(10.0), axis=0)
    spin_changed = np.abs(results.astar-results.a_star_0) >= 1e-3
    active = np.flatnonzero((times > 0) & (grew | spin_changed))
    first = times[active[0]] if len(active) else times[-1]
    early = 10.0**max(-300.0, np.floor(np.log10(first))-1.0)
    return float(min(preferred_start, early, times[-1]/10.0))


def export_run_results(dim, args, out=None, *, save_evolution=True, settings_file=None):
    """Write a run under args.outdir. An explicit out overrides its containing directory."""
    result = to_physical(dim, args.mass_solar, r_kpc=args.distance_kpc)
    prefix = _solution_prefix(result, args.outdir)
    if settings_file is not None and settings_file.name.endswith('_run_settings.json'):
        prefix = settings_file.with_name(settings_file.name[:-len('_run_settings.json')])
    if out is not None:
        prefix = Path(out)/prefix.name
    prefix.parent.mkdir(parents=True, exist_ok=True)
    archive_name = artifact(prefix, 'evolution.npz').name
    if save_evolution:
        save_dimensionless(dim, prefix.parent/archive_name)
    else:
        archive_name = getattr(args, 'archive_filename', archive_name)
    requested_start = args.start_years
    start_years = (automatic_plot_start_years(result) if requested_start is None else requested_start)
    _positive_finite('start_years', start_years)
    if start_years >= args.end_years:
        raise ValueError('start-years must be less than end-years')
    if requested_start is None:
        print(f'Automatic plot window: {start_years:g} to {args.end_years:g} yr; integration starts at t=0')
    else:
        automatic_start = automatic_plot_start_years(result)
        if requested_start > automatic_start:
            print(f'Explicit plot start {requested_start:g} yr hides some early evolution; '
                  f'use the default automatic start ({automatic_start:g} yr) to show it.')
    figures = [('occupations_spin', plot_occupations_and_spin(result, units='physical')),
               ('gw_transitions', plot_gw_transitions(result)),
               ('annihilation_rates', plot_annihilation_rates(result))]
    # Show every population-active level for which an annihilation formula
    # exists. Never select levels by their strain relative to the strongest one.
    # Below N=1 the classical cloud strain is not plotted; NaNs avoid connecting
    # disjoint populated episodes or showing the numerical occupation floor.
    fig, ax = plt.subplots(figsize=(8,5))
    ann_plotted_levels = []
    ann_styles = occupation_level_styles(result.LEVELS)
    population_activity = dim.ln_eps_all.max(axis=1) > np.log(dim.epsilon_seed)+0.5*np.log(10.0)
    for k, (n,l,m) in enumerate(result.LEVELS):
        if not population_activity[k]:
            continue
        if not result.ann_available[(n,l)]:
            print(f'Active level {(n,l,m)} has no available annihilation formula; no strain curve inferred.')
            continue
        mask = (result.t_yr > 0) & (result.N_all[k] >= 1-1e-12) & np.isfinite(result.h_all[k]) & (result.h_all[k] > 0)
        if not np.any(mask):
            continue
        positive_time = result.t_yr > 0
        curve = np.where(mask, result.h_all[k], np.nan)
        color, linestyle, width = ann_styles[(n,l,m)]
        ax.loglog(result.t_yr[positive_time], curve[positive_time], color=color,
                  ls=linestyle, lw=width, label=rf'$|{n}\,{l}\,{m}\rangle$')
        ann_plotted_levels.append((n,l,m))
    fa_text = r'\infty' if not np.isfinite(args.fa) else rf'10^{{{np.log10(args.fa):g}}}'
    ax.set(xlabel='Time [yr]', ylabel=f'GW strain at {args.distance_kpc:g} kpc',
           title=rf'Annihilation GW strain; $f_a={fa_text}\,\mathrm{{GeV}}$')
    ax.grid(alpha=0.2)
    if ann_plotted_levels:
        ax.legend(fontsize=8, title=rf'Population-active levels ($N_i\geq 1$)', title_fontsize=8)
    figures.append(('gw_annihilations',fig))
    for name, fig in figures:
        if fig is None:
            continue
        for ax in fig.axes:
            ax.set_xlim(start_years, args.end_years)
        for ext in ('png','pdf'):
            fig.savefig(artifact(prefix, f'{name}.{ext}'),dpi=160,bbox_inches='tight')
    # An additional detail view makes the first growth episode legible even
    # when the complete trajectory spans many decades in time.
    if start_years < min(1e-3, args.end_years):
        early_figure = figures[0][1]
        for ax in early_figure.axes:
            ax.set_xlim(start_years, min(1e-3, args.end_years))
        for ext in ('png','pdf'):
            early_figure.savefig(artifact(prefix, f'occupations_spin_early.{ext}'), dpi=160, bbox_inches='tight')
        for ax in early_figure.axes:
            ax.set_xlim(start_years, args.end_years)
    ann_char, tr_char = compute_peak_characteristics(result)
    save_peak_tables(ann_char, tr_char, result, prefix=prefix)
    settings_file = settings_file or artifact(prefix, 'run_settings.json')
    settings_file.write_text(json.dumps({**vars(args), 'outdir':str(args.outdir), 'replot':None,
        'archive_filename':archive_name,
          'start_years':start_years, 'requested_start_years':requested_start, 'plot_start_auto':requested_start is None,
        'seed':dim.epsilon_seed, 'seed_mode':dim.seed_mode,
        'curvature_211':dim.curvature_211,
        'spectrum_order':dim.spectrum_order, 'one_axion_epsilon':dim.one_axion_epsilon, 'bose_enhancement':bool(dim.one_axion_epsilon),
        'seed_mass_solar':dim.seed_mass_solar,
        'requested_initial_axions_per_level':dim.initial_axions_per_level,
        'actual_initial_axions_per_level':float(result.N_all[0,0]),
        'output_sampling':dim.output_sampling, 'samples_per_decade':dim.output_samples_per_decade,
        'max_log10_change':dim.output_max_log10_change, 'max_spin_change':dim.output_max_spin_change,
        'solver_accepted_steps':dim.solver_accepted_steps,
        'solver_function_evaluations':dim.solver_function_evaluations,
        'early_step_efolds':dim.early_step_efolds,
        'termination_reason':dim.termination_reason, 'channels':len(dim.si_channel_labels),
        'levels':dim.LEVELS, 'table_reference_spin':0.95,
        'GW_annihilation_levels':[state for state in dim.LEVELS if dim.ann_available[state[:2]]],
        'GW_annihilation_plotted_levels':ann_plotted_levels,
        'GW_annihilation_plot_policy':'population activity matches occupation plot; N>=1; no relative-strain cutoff',
        'GW_transition_pairs':dim.tr_pairs_idx,
        'transition_model':dim.transition_model,
        'sr_model':dim.sr_model,
        'model':f'tabulated quartic SI with {dim.sr_model} SR',
        'omitted':'SI 3->1, self-energy shifts, self-gravity, same-n transitions, nonlinear bosenova dynamics'},indent=2))
    print(f'Results: {prefix.parent/archive_name}')
    if args.show:
        plt.show()
    plt.close('all')

    return prefix.parent


def replot_saved_run(run_directory, *, start_years=None, end_years=None, show=False):
    """Replot an evolution archive, settings file, or directory with a single run."""
    path = Path(run_directory)
    if path.is_dir():
        candidates = sorted(path.glob('*run_settings.json'))
        if len(candidates) != 1:
            raise ValueError(f'Found {len(candidates)} settings files in {path}. Provide the specific evolution archive or settings file.')
        settings_path = candidates[0]
    elif path.name.endswith('run_settings.json'):
        settings_path = path
    elif path.name.endswith('evolution.npz'):
        settings_path = path.with_name(path.name[:-len('evolution.npz')] + 'run_settings.json')
    else:
        raise ValueError('Provide an evolution.npz file, a run_settings.json file, or a directory with a single run')
    settings = json.loads(settings_path.read_text())
    base = settings_path.name[:-len('run_settings.json')]
    archive_name = settings.get('archive_filename', base + 'evolution.npz')
    archive = settings_path.with_name(archive_name)
    if not path.is_dir() and path.name.endswith('evolution.npz') and path != archive:
        raise ValueError(f'The run settings refer to a different archive: {archive}')
    settings['archive_filename'] = archive_name
    settings.update(start_years=start_years, show=show, replot=None)
    if end_years is not None:
        _positive_finite('end_years', end_years)
        settings['end_years'] = end_years
    args = argparse.Namespace(**settings)
    args.outdir = Path(args.outdir)
    dim = load_dimensionless(archive)
    return export_run_results(dim, args, settings_path.parent, save_evolution=False, settings_file=settings_path)


def main():
    parser = argparse.ArgumentParser(description='Self-interacting counterpart of superradiance_simulation.py')
    parser.add_argument('--alpha', type=float, default=0.10)
    parser.add_argument('--spin', type=float, default=0.69)
    parser.add_argument('--max-n', type=int, default=3)
    parser.add_argument('--fa', type=float, default=1e16, help='Axion decay constant in GeV; inf disables SI')
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument('--seed', type=float, default=None, help='Explicit dimensionless epsilon seed; overrides the default one-axion initialization')
    seed_options.add_argument('--initial-axions', type=float, default=None, help='Initial axions per level (default: 1); converted to epsilon using --mass-solar')
    parser.add_argument('--mass-solar', type=float, default=22.2, help='Initial BH mass for the physical-count seed and physical time/strain units')
    parser.add_argument('--distance-kpc', type=float, default=1.0)
    parser.add_argument('--start-years', type=float, default=None,
                        help='Plot left edge in years; default automatically expands earlier than 1e-3 when growth/spin-down requires it')
    parser.add_argument('--end-years', type=float, default=None, help='Default 1e7 years; saved endpoint when replotting')
    parser.add_argument('--tau-end', type=float, default=None, help='Override the physical endpoint')
    parser.add_argument('--transition-model', choices=MODELS, default='multipole',
                        help='GW rate model (default multipole). Use legacy for original rates.')
    parser.add_argument('--flat-211', action='store_true',
                        help='Use the previous flat-space 211 annihilation rate for a new run')
    parser.add_argument('--sr-model', choices=('analytic','analytic-number','kerr'), default='analytic',
                        help='Horizon growth and absorption model')
    parser.add_argument('--no-absorption', action='store_true')
    parser.add_argument('--no-truncation-levels', action='store_true')
    parser.add_argument('--rate-bounds', choices=['julia', 'strict'], default='julia')
    parser.add_argument('--solver', choices=['Radau','BDF'], default='Radau', help='Implicit integration method; BDF can be useful for very long tails')
    parser.add_argument('--samples-per-decade', type=float, default=100, help='Regular log-time output density; zero keeps accepted endpoints only')
    parser.add_argument('--max-log10-change', type=float, default=0.1, help='Refine output for population changes larger than this many dex')
    parser.add_argument('--max-spin-change', type=float, default=1e-3, help='Refine output for absolute spin changes larger than this')
    parser.add_argument('--early-step-efolds', type=float, default=0.25, help='Initial integration step ceiling in fastest initial e-folding times')
    parser.add_argument('--outdir', type=Path, default=DATA_ROOT, help='Root for run data, grouped by coupling and PBH mass')
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--replot', type=Path, help='Replot a saved evolution NPZ or settings JSON, or a folder containing one run')
    args = parser.parse_args()
    if args.replot is not None:
        replot_saved_run(args.replot, start_years=args.start_years, end_years=args.end_years, show=args.show)
        return
    if args.end_years is None:
        args.end_years = 1e7
    if args.start_years is not None:
        _positive_finite('start_years', args.start_years)
    for name in ('mass_solar','distance_kpc','end_years'):
        _positive_finite(name, getattr(args, name))
    if args.start_years is not None and args.start_years >= args.end_years:
        parser.error('start-years must be less than end-years')
    time_unit_years = args.mass_solar*M_SUN_PLANCK*T_PL_S/(args.alpha*YEAR_S)
    endpoint = args.tau_end if args.tau_end is not None else args.end_years/time_unit_years
    dim = run_dimensionless(a_star_0=args.spin, alpha_0=args.alpha, max_n=args.max_n,
                            epsilon_seed=args.seed, tau_end=endpoint, fa_GeV=args.fa,
                            include_absorption=not args.no_absorption,
                            include_truncation_levels=not args.no_truncation_levels,
                            rate_bounds=args.rate_bounds, solver_method=args.solver,
                            samples_per_decade=args.samples_per_decade,
                            max_log10_change=args.max_log10_change,
                            max_spin_change=args.max_spin_change,
                            early_step_efolds=args.early_step_efolds,
                            M_BH_solar=args.mass_solar, initial_axions=args.initial_axions,
                            transition_model=args.transition_model, curvature_211=not args.flat_211, sr_model=args.sr_model)
    if dim is None:
        return
    export_run_results(dim, args)


if __name__ == '__main__':
    main()
