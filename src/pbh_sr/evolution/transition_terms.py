"""Bose-enhanced GW transitions in the fixed-initial-mass occupation convention."""
import numpy as np

from pbh_sr.rates import multipoles


def _check_tr_available(n_i, l_i, n_j, l_j, model="multipole"):
    """Check an ordered upper/lower pair in the selected m = l basis."""
    return multipoles.available(n_i, l_i, n_j, l_j, model=model)


def dimensionless_transition_rate(n_i, l_i, n_j, l_j, alpha_0, Mtil, model="multipole"):
    """T = G M_initial² Γ/μ. The occupation product is applied by the ODE."""
    return multipoles.dimensionless_rate(n_i, l_i, n_j, l_j, alpha_0, Mtil, model=model)


class TransitionNetwork:
    """Index each line by descending n. The sign of T sets the physical direction.

    Each allowed pair has one total coefficient, even if two multipoles
    contribute to the line. These are transitions between two cloud states.
    They carry angular momentum to infinity, with no direct horizon term.
    """

    def __init__(self, levels, model, one_axion_epsilon=0.):
        if model not in multipoles.MODELS:
            raise ValueError(f"Unknown transition model {model!r}")
        if any(m != l for n, l, m in levels):
            raise ValueError("These GW transition tables require m = l")
        self.model = model
        self.one = float(one_axion_epsilon)
        if not np.isfinite(self.one) or self.one < 0:
            raise ValueError("Invalid one-axion normalization")
        self.pairs = [
            (i, j, ni, li, nj, lj)
            for i, (ni, li, _) in enumerate(levels)
            for j, (nj, lj, _) in enumerate(levels)
            if ni > nj and _check_tr_available(ni, li, nj, lj, model)
        ]

    def rates(self, alpha_0, q):
        return np.array([
            dimensionless_transition_rate(ni, li, nj, lj, alpha_0, q, self.model)
            for i, j, ni, li, nj, lj in self.pairs
        ])

    def add_log_drift(self, drift, eps, rates, *, direction=None):
        """Accumulate ±|T| ε_upper (ε_lower + ε₁) in the log equations.

        In the mass column of the Jacobian, the derivative can have the
        opposite sign to T. Use the original rates to identify the daughter.
        """
        source = rates if direction is None else direction
        for coefficient, sign, (i, j, *_) in zip(rates, source, self.pairs, strict=True):
            if sign < 0:
                i, j, coefficient = j, i, -coefficient
            elif sign == 0:
                continue
            drift[i] -= coefficient * (eps[j] + self.one)
            gain = coefficient * eps[i]
            if self.one:
                gain *= 1. + self.one / eps[j]
            drift[j] += gain

    def add_log_jacobian(self, jac, eps, rates):
        """Log-state derivatives. The ODE masks columns clipped by trial bounds."""
        for coefficient, (i, j, *_) in zip(rates, self.pairs, strict=True):
            if coefficient < 0:
                i, j, coefficient = j, i, -coefficient
            jac[i, j] -= coefficient * eps[j]
            stimulated = coefficient * eps[i]
            spontaneous = stimulated * (self.one / eps[j]) if self.one else 0.
            jac[j, i] += stimulated + spontaneous
            jac[j, j] -= spontaneous


def transition_source(eps_i, eps_j, rate, one):
    """Occupation product for a signed edge, always enhancing the daughter."""
    return np.where(rate < 0, eps_j*(eps_i + one), eps_i*(eps_j + one))


def transition_strain(eps_i, eps_j, rate, frequency, one):
    """Return h d/(G M0), including the zero-frequency limit at crossings."""
    source = transition_source(eps_i, eps_j, rate, one)
    power_ratio = np.divide(np.abs(rate), np.abs(frequency),
                            out=np.zeros_like(rate, dtype=float), where=frequency != 0)
    return np.sqrt(source) * np.sqrt(8 * power_ratio)


def peak_frequency(result, i, idx_peak, omega_to_hz, *, transition=False):
    """Use instantaneous peak frequency for new data. Preserve old peak tables."""
    dim = result.dimensionless
    if dim is None or dim.spectrum_order < 4:
        return result.f_tr_hz[i] if transition else result.f_gw_hz[i]
    values = dim.omega_tr_over_mu if transition else dim.omega_ann_over_mu
    return values[i, idx_peak] * result.MU * omega_to_hz


def transition_fluxes(solution):
    """Return radiated d(E/M0)/dτ and d(J/(G M0²))/dτ, summed over GW lines.

    Use the archived instantaneous frequencies and rate coefficients. A
    transition with m_i < m_j has negative radiated angular momentum.
    """
    energy = np.zeros_like(solution.tau)
    angular = np.zeros_like(solution.tau)
    for k, (i, j, *_) in enumerate(solution.tr_pairs_idx):
        rate = solution.tr_coeff_matrix[k]
        events = rate * transition_source(solution.eps_all[i], solution.eps_all[j],
                                           rate, solution.one_axion_epsilon)
        energy += solution.alpha_0 * solution.omega_tr_over_mu[k] * np.abs(events)
        angular += (solution.LEVELS[i][2] - solution.LEVELS[j][2]) * events
    return energy, angular
