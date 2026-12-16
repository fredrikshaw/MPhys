"""Stimulated GW transitions in the fixed-initial-mass occupation convention."""
import numpy as np

from pbh_sr.rates import multipoles


def _check_tr_available(n_i, l_i, n_j, l_j, model="multipole"):
    """Check an ordered upper/lower pair in the selected m = l basis."""
    return multipoles.available(n_i, l_i, n_j, l_j, model=model)


def dimensionless_transition_rate(n_i, l_i, n_j, l_j, alpha_0, Mtil, model="multipole"):
    """T = G M_initial² Γ/μ. The occupation product is applied by the ODE."""
    return multipoles.dimensionless_rate(n_i, l_i, n_j, l_j, alpha_0, Mtil, model=model)


class TransitionNetwork:
    """Order each line by energy (n), independent of the order of l and m.

    Each allowed pair has one total coefficient, even if two multipoles
    contribute to the line. These are transitions between two cloud states.
    They carry angular momentum to infinity, with no direct horizon term.
    """

    def __init__(self, levels, model):
        if model not in multipoles.MODELS:
            raise ValueError(f"Unknown transition model {model!r}")
        if any(m != l for n, l, m in levels):
            raise ValueError("These GW transition tables require m = l")
        self.model = model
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

    def add_log_drift(self, drift, eps, rates):
        """Accumulate equal and opposite dε/dτ = ±T ε_i ε_j in log variables.

        Also used for the mass column of the Jacobian with rates = dT/dq.
        """
        for coefficient, (i, j, *_) in zip(rates, self.pairs, strict=True):
            drift[i] -= coefficient * eps[j]
            drift[j] += coefficient * eps[i]

    def add_log_jacobian(self, jac, deps, rates):
        """Differentiate the log drift w.r.t. each log occupation."""
        for coefficient, (i, j, *_) in zip(rates, self.pairs, strict=True):
            jac[i, j] -= coefficient * deps[j]
            jac[j, i] += coefficient * deps[i]


def transition_fluxes(solution):
    """Return radiated d(E/M0)/dτ and d(J/(G M0²))/dτ, summed over GW lines.

    Use the archived instantaneous frequencies and rate coefficients. A
    transition with m_i < m_j has negative radiated angular momentum.
    """
    energy = np.zeros_like(solution.tau)
    angular = np.zeros_like(solution.tau)
    for k, (i, j, *_) in enumerate(solution.tr_pairs_idx):
        events = solution.tr_coeff_matrix[k] * solution.eps_all[i] * solution.eps_all[j]
        energy += solution.alpha_0 * solution.omega_tr_over_mu[k] * events
        angular += (solution.LEVELS[i][2] - solution.LEVELS[j][2]) * events
    return energy, angular
