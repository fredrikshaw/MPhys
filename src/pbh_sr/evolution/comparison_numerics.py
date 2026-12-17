"""Numerical coordinate scaling for the very stiff late comparison tails.

Uses the original RHS/Jacobian and a linear change of state coordinates.
The initial evolution retains the simulation's usual integration controls.
Late intervals use a local clock and a balanced Jacobian, with separately
recorded tolerances. No rates, processes, or physical states are projected.
"""
from contextlib import contextmanager
import numpy as np
import mpmath as mp
from scipy.linalg import matrix_balance


class PhysicalDenseOutput:
    def __init__(self, pieces):
        self.pieces = pieces

    def __call__(self, times):
        values = np.atleast_1d(times)
        out = np.empty((len(self.pieces[0][2]), len(values)))
        starts = [p[0] + p[1].t[0] for p in self.pieces]
        which = np.clip(np.searchsorted(starts, values, side="right") - 1, 0, len(starts)-1)
        for k, (origin, part, reference, scales) in enumerate(self.pieces):
            selected = which == k
            if np.any(selected):
                out[:, selected] = reference[:, None] + scales[:, None] * part.sol(values[selected]-origin)
        return out[:, 0] if np.ndim(times) == 0 else out


@contextmanager
def comparison_integrator(sim, *, late_tau=1e25, late_rtol=1e-7, late_atol=1e-10,
                          alpha_0=0.1, initial_spin=0.69,
                          levels=((2,1,1),(3,1,1),(3,2,2),(5,4,4))):
    original = sim.solve_ivp
    records = []

    def integrate(fun, interval, initial, **options):
        start, end = map(float, interval)
        if end <= late_tau:
            return original(fun, interval, initial, **options)
        pieces = []
        state = np.array(initial, dtype=float)
        cursor = start
        jacobian = options["jac"]
        events = options.get("events", [])
        if callable(events):
            events = [events]
        if start < late_tau:
            first = original(fun, (start, late_tau), state, **options)
            pieces.append((0.0, first, np.zeros_like(state), np.ones_like(state)))
            cursor, state = float(first.t[-1]), first.y[:, -1]
            if first.status == 1:
                return first
            if not first.success:
                raise RuntimeError(f"Initial comparison interval failed: {first.message}")
        while cursor < end and len(pieces) < 32:
            origin, reference = cursor, state.copy()
            floor = np.log(sim.EPS_FLOOR)
            floor_drift = fun(origin, reference)[:-2]
            parked = np.flatnonzero((reference[:-2] <= floor) & (floor_drift <= 0))
            # Internal values below the floor all evaluate to exactly the
            # same clipped populations in the original RHS. Park them beyond
            # the solver error band so Newton trials do not cross that kink.
            reference[parked] = floor - 0.01
            _, transform = matrix_balance(jacobian(origin, reference), permute=False, scale=True)
            scales = np.diag(transform).copy()
            scales = np.clip(scales, 1e-100, 1e100)
            # Keep an absolute error scale in physical coordinates at the
            # current reference point, alongside the scaled relative term.
            absolute = (late_atol + late_rtol*np.abs(reference))/scales
            finish = min(end, max(origin*100.0, late_tau))
            def physical(z):
                return reference + scales*z
            def rhs(t, z):
                y = physical(z)
                derivative = fun(origin+t, y)
                floor_clamped = (y[:-2] <= floor) & (derivative[:-2] == 0)
                q = float(np.clip(y[-2], 1e-9, 1))
                spin = float(np.clip(y[-1], 0, 0.99999))
                alpha = alpha_0*q
                close = [abs(sim.sr_margin(alpha, spin, m, n, l)) < 1e-8 for n, l, m in levels]
                if any(close):
                    # Evaluate the same horizon margin before rounding the
                    # affine q/spin coordinates to float64. Near saturation
                    # that rounding otherwise dominates the residual rate.
                    correction = np.zeros(len(levels))
                    with mp.workdps(40):
                        q_mp = mp.mpf(float(reference[-2])) + mp.mpf(float(scales[-2]))*mp.mpf(float(z[-2]))
                        a_mp = mp.mpf(float(reference[-1])) + mp.mpf(float(scales[-1]))*mp.mpf(float(z[-1]))
                        q_mp = min(mp.mpf(1), max(mp.mpf(float(1e-9)), q_mp))
                        a_mp = min(mp.mpf(float(0.99999)), max(mp.mpf(0), a_mp))
                        alpha_mp = mp.mpf(float(alpha_0))*q_mp
                        rp = 1+mp.sqrt(1-a_mp*a_mp)
                        for k, (n, l, m) in enumerate(levels):
                            if not close[k]:
                                continue
                            energy = sim.spectrum.energy(n, l, alpha_mp)
                            frequency = alpha_mp*energy
                            product = mp.mpf(1)
                            for j in range(1, l+1):
                                product *= j*j*(1-a_mp*a_mp)+(a_mp*m-2*rp*frequency)**2
                            exact = 2*rp*mp.mpf(sim._sr_C(n,l))*product*alpha_mp**(4*l+4)*(m*a_mp/(2*rp)-frequency)
                            correction[k] = float(exact)-sim.gamma_tilde_sr(alpha,spin,n,l,m,allow_absorption=True)
                    m_values = np.array([m for _, _, m in levels])
                    eps = np.exp(np.clip(y[:-2], floor, np.log(initial_spin/m_values)))
                    derivative[:-2] += correction
                    energies = np.array([sim.spectrum.energy(n, l, alpha) for n, l, m in levels])
                    derivative[-2] -= alpha_0*np.dot(correction*energies,eps)
                    derivative[-1] += np.dot(correction*eps,2*alpha*energies*spin-m_values)/q**2
                    # Preserve the original negative-drift floor branch.
                    derivative[:-2][(y[:-2] <= floor) & (derivative[:-2] < 0)] = 0
                    derivative[:-2][floor_clamped] = 0
                return derivative/scales
            def jac(t, z):
                return jacobian(origin+t, physical(z))*scales[None, :]/scales[:, None]
            shifted_events = []
            for event in events:
                def shifted(t, z, event=event):
                    return event(origin+t, physical(z))
                shifted.terminal = getattr(event, "terminal", False)
                shifted.direction = getattr(event, "direction", 0)
                shifted_events.append(shifted)
            local_options = {**options, "jac": jac, "events": shifted_events,
                             "rtol": late_rtol, "atol": absolute}
            part = original(rhs, (0.0, finish-origin), np.zeros_like(state), **local_options)
            pieces.append((origin, part, reference, scales))
            records.append({"start_tau": origin, "end_tau": float(origin+part.t[-1]),
                            "floor_parked_levels": parked.tolist(),
                            "critical_SR_margin_digits": 40,
                            "scales": scales.tolist(), "rtol": late_rtol,
                            "physical_reference_atol": (absolute*scales).tolist(),
                            "success": bool(part.success)})
            cursor = float(origin+part.t[-1])
            state = physical(part.y[:, -1])
            print(f"Balanced late interval reached tau={cursor:.9e}; success={part.success}", flush=True)
            if part.status == 1:
                break
            if not part.success:
                print(f"Rebalancing failed interval: state={state!r}", flush=True)
                if cursor <= origin:
                    break
        result = type(part)(part)
        times = np.concatenate([origin+p.t for origin, p, _, _ in pieces])
        states = np.concatenate([ref[:, None]+s[:, None]*p.y for _, p, ref, s in pieces], axis=1)
        keep = np.r_[np.diff(times) > 0, True]
        result.t, result.y = times[keep], states[:, keep]
        for key in ("nfev", "njev", "nlu"):
            result[key] = sum(p[key] for _, p, _, _ in pieces)
        result.t_events = [np.concatenate([origin+p.t_events[i] for origin, p, _, _ in pieces]) for i in range(len(events))]
        result.y_events = []
        for i in range(len(events)):
            occurred = [ref[None, :]+s[None, :]*p.y_events[i] for _, p, ref, s in pieces if len(p.y_events[i])]
            result.y_events.append(np.concatenate(occurred, axis=0) if occurred else np.empty((0, len(state))))
        if options.get("dense_output"):
            result.sol = PhysicalDenseOutput(pieces)
        return result

    sim.solve_ivp = integrate
    try:
        yield records
    finally:
        sim.solve_ivp = original
