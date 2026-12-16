"""
DetectorReach.py
================

Computes and plots the maximum detectable distance d_max(M_BH) for
superradiance gravitational-wave sources — both annihilation and transition
processes — across all detectors defined in GWDetectors.py.

Detectors included
------------------
- ADMX-EFR         (Magnetic Weber Bar, broadband)
- DMRadio-GUT      (Magnetic Weber Bar, broadband)
- LIGO HF          (Schnabel & Korobko 2024 power-law extrapolation)

Imports
-------
All detector classes, instances, and noise PSD functions come from
GWDetectors.py.  Physics (ParamCalculator, SuperradianceRateCF) is resolved
via the same directory-walking approach used in the original scripts.

Usage
-----
Edit the "USER PARAMETERS" block at the bottom and run:

    python DetectorReach.py
"""

import numpy as np
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from GalacticMergerRate import rate_density_to_distance_kpc as _rate_density_to_distance_kpc

# ─────────────────────────────────────────────────────────────────────────────
# Import all detector machinery from GWDetectors.py
# ─────────────────────────────────────────────────────────────────────────────

from GWDetectors import (
    # Constants
    G_N_NAT, EV_TO_SI, INV_EV_TO_M, KPC_TO_M,
    # MWB
    MagneticWeberBar, ADMX_EFR, DMRADIO_GUT, MWB_DETECTORS,
    mwb_noise_psd,
    # IFO
    IFOConfig, IFO_DETECTORS,
    ifo_noise_psd,
    TabulatedDetector, ALL_DETECTORS, SHARK_FIN_DETECTORS,
    detector_noise_psd, detector_response,
)

# ─────────────────────────────────────────────────────────────────────────────
# Resolve physics module paths (ParamCalculator, SuperradianceRateCF)
# ─────────────────────────────────────────────────────────────────────────────

current_dir = Path(__file__).resolve().parent
sem2_dir    = None
for p in current_dir.parents:
    if p.name == "Sem 2":
        sem2_dir = p
        break
if sem2_dir is None:
    sem2_dir = current_dir.parent

script_dir = sem2_dir / "0. Scripts from Sem 1"
if not script_dir.exists():
    for p in current_dir.parents:
        candidate = p / "0. Scripts from Sem 1"
        if candidate.exists():
            script_dir = candidate
            break
sys.path.append(str(script_dir.resolve()))

from ParamCalculator import (
    G_N,
    calc_rg_from_bh_mass,
    calc_omega_transition,
    calc_omega_ann,
    calc_transition_rate,
    calc_annihilation_rate,
    calc_n_max,
    calc_delta_astar,
    calc_char_t_ann,
)

relativistic_dir = sem2_dir / "2. Relativistic Superradiance Rate"
if not relativistic_dir.exists():
    for p in current_dir.parents:
        candidate = p / "2. Relativistic Superradiance Rate"
        if candidate.exists():
            relativistic_dir = candidate
            break
sys.path.append(str(relativistic_dir.resolve()))

merger_dir = sem2_dir / "6. PBH spin and mass distribution"
if not merger_dir.exists():
    for p in current_dir.parents:
        candidate = p / "6. PBH spin and mass distribution"
        if candidate.exists():
            merger_dir = candidate
            break
sys.path.append(str(merger_dir.resolve()))

from SuperradianceRateCF import sr_rate_dimensioned
from MergerRate import (
    convert_rate_volume_unit,
    integrate_rate_over_square_grid,
    total_rate_above_spin_threshold,
)


# ═════════════════════════════════════════════════════════════════════════════
# Source factories
# Both return (freq_func, h_func, tau_func) with the uniform interface:
#   freq_func(M_solar)     -> f [Hz]
#   h_func(f, M_solar)     -> h_unit [dimensionless strain at r = 1 m]
#   tau_func(f, M_solar)   -> tau [s]
#
# d_max = h_unit * sqrt(tau_obs / S_h_noise)   (for both source types)
# where tau_obs = min(tau, 1 year). This is a steady-state narrowband estimate;
# component response times are checked, not imposed as detection cutoffs.
# ═════════════════════════════════════════════════════════════════════════════

def make_transition_source(alpha, transition, n_e, n_g, filepath, debug=False):
    """
    Return (freq_func, h_func, tau_func) for a superradiance transition.

    Parameters
    ----------
    alpha      : float — gravitational fine-structure constant
    transition : str   — level string, e.g. '3p 2p'
    n_e        : int   — excited-state principal quantum number
    n_g        : int   — ground-state principal quantum number
    filepath   : str   — path to superradiance rate .dat file
    debug      : bool  — print intermediate values for the first mass point

    Physics
    -------
    h_peak(r) = sqrt(4 G_N Gamma_sr^2 / (omega_t Gamma_t)) / r
    tau        = 1 / Gamma_sr
    """
    _debug_done = [False]

    def freq_func(M_solar):
        r_g = calc_rg_from_bh_mass(M_solar)
        omega_t = calc_omega_transition(r_g, alpha, n_e, n_g)   # [eV]
        return float(omega_t) * EV_TO_SI / (2 * np.pi)          # [Hz]

    def h_func(f_t, M_solar):
        r_g         = calc_rg_from_bh_mass(M_solar)             # [eV^-1]
        omega_t_eV  = 2 * np.pi * f_t / EV_TO_SI               # Hz -> eV

        # Rates in natural units [eV]
        Gamma_t_eV  = calc_transition_rate(
                          transition, alpha, omega_t_eV, G_N, r_g
                      )
        sr_out      = sr_rate_dimensioned(
                          alpha, M_solar, filepath=filepath, method='cf'
                      )
        Gamma_sr_eV = sr_out['gamma_natural_eV']                # [eV]

        # h(r) = sqrt(4 G_N Gamma_sr^2 / (omega_t Gamma_t)) / r
        # Evaluate at r = 1 eV^-1 (all natural units), then convert to r = 1 m
        h_nat  = np.sqrt(
            4 * G_N * float(Gamma_sr_eV)**2
            / (float(omega_t_eV) * float(Gamma_t_eV))
        )                                                        # strain at r=1 eV^-1
        h_unit = h_nat * INV_EV_TO_M                            # strain at r=1 m

        if debug and not _debug_done[0]:
            Gamma_sr_SI = sr_out['gamma_SI']
            print(f"\n{'─'*60}")
            print(f"[TRANS DEBUG] M_solar      = {M_solar:.4e} Msun")
            print(f"[TRANS DEBUG] r_g          = {r_g:.4e} eV^-1")
            print(f"[TRANS DEBUG] f_t          = {f_t:.4e} Hz")
            print(f"[TRANS DEBUG] omega_t      = {float(omega_t_eV):.4e} eV")
            print(f"[TRANS DEBUG] Gamma_t      = {float(Gamma_t_eV):.4e} eV")
            print(f"[TRANS DEBUG] Gamma_sr     = {float(Gamma_sr_eV):.4e} eV")
            print(f"[TRANS DEBUG] Gamma_sr(SI) = {Gamma_sr_SI:.4e} s^-1")
            print(f"[TRANS DEBUG] h_nat(r=1eV^-1) = {h_nat:.4e}")
            print(f"[TRANS DEBUG] h_unit(r=1m)    = {h_unit:.4e}")
            print(f"[TRANS DEBUG] h at 1 kpc      = {h_unit/KPC_TO_M:.4e}")
            print(f"{'─'*60}\n")
            _debug_done[0] = True

        return h_unit

    def tau_func(f_t, M_solar):
        sr_out = sr_rate_dimensioned(
                     alpha, M_solar, filepath=filepath, method='cf'
                 )
        return 1.0 / sr_out['gamma_SI']                         # [s]

    return freq_func, h_func, tau_func


def make_annihilation_source(alpha, level, n, l, m, astar_init, debug=False):
    """
    Return (freq_func, h_func, tau_func) for an axion cloud annihilation.

    Parameters
    ----------
    alpha      : float — gravitational fine-structure constant
    level      : str   — level string, e.g. '2p'
    n          : int   — principal quantum number
    l          : int   — orbital quantum number
    m          : int   — azimuthal quantum number
    astar_init : float — initial BH spin parameter
    debug      : bool  — print intermediate values for the first mass point

    Physics
    -------
    h_peak(r) = sqrt(8 G_N Gamma_ann / omega_ann) * N_max / r
    tau        = 1 / (N_max * Gamma_ann)   [as defined in ParamCalculator]
    """
    _debug_done = [False]

    def freq_func(M_solar):
        r_g     = calc_rg_from_bh_mass(M_solar)
        omega_a = calc_omega_ann(r_g, alpha, n)                  # [eV]
        return float(omega_a) * EV_TO_SI / (2 * np.pi)          # [Hz]

    def h_func(f_t, M_solar):
        r_g          = calc_rg_from_bh_mass(M_solar)            # [eV^-1]
        omega_ann    = calc_omega_ann(r_g, alpha, n)             # [eV]
        ann_rate     = calc_annihilation_rate(
                           level, alpha, omega_ann, G_N, r_g
                       )                                         # [eV]
        bh_mass_eV   = r_g / G_N_NAT
        delta_astar  = calc_delta_astar(astar_init, r_g, alpha, n, m)
        n_max        = calc_n_max(bh_mass_eV, delta_astar, m)

        # h(r) = sqrt(8 G_N Gamma_ann / omega_ann) * N_max / r
        h_nat  = float(n_max) * np.sqrt(
                     8 * G_N * float(ann_rate) / float(omega_ann)
                 )                                               # strain at r=1 eV^-1
        h_unit = h_nat * INV_EV_TO_M                            # strain at r=1 m

        if debug and not _debug_done[0]:
            print(f"\n{'─'*60}")
            print(f"[ANN DEBUG] M_solar        = {M_solar:.4e} Msun")
            print(f"[ANN DEBUG] r_g            = {r_g:.4e} eV^-1")
            print(f"[ANN DEBUG] omega_ann      = {float(omega_ann):.4e} eV")
            print(f"[ANN DEBUG] f_ann          = {f_t:.4e} Hz")
            print(f"[ANN DEBUG] ann_rate       = {float(ann_rate):.4e} eV")
            print(f"[ANN DEBUG] delta_astar    = {delta_astar:.4f}")
            print(f"[ANN DEBUG] n_max          = {float(n_max):.4e}")
            print(f"[ANN DEBUG] h_nat(r=1eV^-1)= {h_nat:.4e}")
            print(f"[ANN DEBUG] h_unit(r=1m)   = {h_unit:.4e}")
            print(f"[ANN DEBUG] h at 1 kpc     = {h_unit/KPC_TO_M:.4e}")
            print(f"{'─'*60}\n")
            _debug_done[0] = True

        return h_unit

    def tau_func(f_t, M_solar):
        r_g         = calc_rg_from_bh_mass(M_solar)
        omega_ann   = calc_omega_ann(r_g, alpha, n)
        ann_rate    = calc_annihilation_rate(level, alpha, omega_ann, G_N, r_g)
        bh_mass_eV  = r_g / G_N_NAT
        delta_astar = calc_delta_astar(astar_init, r_g, alpha, n, m)
        n_max       = calc_n_max(bh_mass_eV, delta_astar, m)
        tau_eV      = calc_char_t_ann(ann_rate, n_max)          # [eV^-1]
        return float(tau_eV) / EV_TO_SI                         # [s]

    return freq_func, h_func, tau_func


# ═════════════════════════════════════════════════════════════════════════════
# Core single-point computation (detector-agnostic)
# ═════════════════════════════════════════════════════════════════════════════

def _get_noise(det, f_t):
    """Return input-referred S_h [Hz^-1] for a catalogue key or configuration."""
    return float(detector_noise_psd(det, np.array([f_t]))[0])


def _get_det_config(det):
    """
    Return a registered configuration or an explicitly supplied detector object.

    When det is already a dataclass instance this is a no-op; when it is a
    string key it is looked up in the unified detector catalogue.
    """
    if isinstance(det, (MagneticWeberBar, IFOConfig, TabulatedDetector)):
        return det
    elif isinstance(det, str):
        return ALL_DETECTORS[det]
    else:
        raise TypeError(f"det must be a detector configuration or catalogue key, "
                        f"got {type(det)}")


def compute_point(M_solar, freq_func, h_func, tau_func,
                  det, f_band, rho_star=1.0, strict_response=False):
    """
    Compute (f, d_max_kpc) for a single BH mass and detector.

    Observation time logic
    ----------------------
    tau_val   : characteristic signal duration returned by tau_func [s]
    ONE_YEAR  : 365.25 days in seconds

    tau_obs = min(tau_val, ONE_YEAR). Component response times are checked using
    source-backed or explicitly hypothetical receiver profiles. A short signal
    is not declared undetectable simply because it is shorter than a pole time.

    d_max = h_unit * sqrt(tau_obs / S_h_noise) / rho_star

    This remains a monochromatic steady-state approximation, not a calibrated
    transient calculation. Finite-duration signals spanning a detector feature
    require integrating their Fourier spectrum against S_h(f). A universal
    exp(-T/t_ring) penalty would double-count or misapply the response already
    folded into input-referred noise. strict_response=True raises when the
    response check identifies short-time or hypothetical-model limitations;
    otherwise those limitations generate explicit warnings.

    Returns (f, d_max_kpc, h_unit, tau_val, S_h_noise).
    Source/noise failures return NaN; strict response errors deliberately raise.
    """
    try:
        f_t = freq_func(M_solar)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    if not (f_band[0] <= f_t <= f_band[1]):
        return f_t, np.nan, np.nan, np.nan, np.nan

    try:
        h_unit = h_func(f_t, M_solar)
    except Exception:
        return f_t, np.nan, np.nan, np.nan, np.nan

    try:
        tau_val = tau_func(f_t, M_solar)
    except Exception:
        return f_t, np.nan, np.nan, np.nan, np.nan

    if np.isnan(tau_val) or tau_val <= 0:
        return f_t, np.nan, h_unit, tau_val, np.nan

    S_h_noise = _get_noise(det, f_t)
    if not np.isfinite(S_h_noise) or S_h_noise <= 0:
        return f_t, np.nan, h_unit, tau_val, np.nan

    # ── Observation time cap ──────────────────────────────────────────────────
    # Integrate for at most one year; warn if the signal outlasts this.
    ONE_YEAR_S = 365.25 * 24.0 * 3600.0          # [s]
    tau_obs = min(tau_val, ONE_YEAR_S)
    detector_response(det).check_steady_state(f_t, tau_obs, strict=strict_response)

    d_max_m   = h_unit * np.sqrt(tau_obs / S_h_noise) / rho_star
    d_max_kpc = d_max_m / KPC_TO_M

    if not np.isfinite(d_max_kpc) or d_max_kpc <= 0:
        return f_t, np.nan, h_unit, tau_val, S_h_noise

    return f_t, d_max_kpc, h_unit, tau_val, S_h_noise


# ═════════════════════════════════════════════════════════════════════════════
# Mass sweep — runs coarse pass then dense pass near resonance for each detector
# ═════════════════════════════════════════════════════════════════════════════

def _single_det_sweep(freq_func, h_func, tau_func,
                      det, f_band, M_range,
                      n_coarse, n_dense, rho_star, strict_response=False):
    """
    Two-stage mass sweep for one detector.

    Returns dict with keys: f, d, M (coarse, valid only),
    d_combined, M_combined (coarse + dense), f_res, d_res, M_res.
    """
    def _sweep(M_array):
        fs, ds, Ms, taus = [], [], [], []
        for M in M_array:
            f, d, _, tau, _ = compute_point(
                M, freq_func, h_func, tau_func, det, f_band, rho_star,
                strict_response=strict_response,
            )
            fs.append(f); ds.append(d); Ms.append(M); taus.append(tau)
        return np.array(fs), np.array(ds), np.array(Ms), np.array(taus)

    M_coarse                  = np.logspace(np.log10(M_range[0]),
                                            np.log10(M_range[1]), n_coarse)
    f_c, d_c, M_c, tau_c     = _sweep(M_coarse)
    valid_c                   = np.isfinite(d_c)

    # ── Diagnose silently when the whole coarse sweep yields nothing ──────────
    if not valid_c.any():
        det_name = _get_det_config(det).name
        _diagnose_sweep_failure(det_name, M_coarse, f_c, d_c, tau_c, f_band, det)

    M_res, f_res, d_res = np.nan, np.nan, np.nan
    M_fine, d_fine      = None, None

    if valid_c.any():
        # For MWB detectors find the point closest to f_mech; for IFOs find the peak.
        if isinstance(det, MagneticWeberBar):
            idx = np.argmin(np.abs(f_c[valid_c] - det.f_mech))
        else:
            idx = np.argmax(d_c[valid_c])

        M_guess = M_c[valid_c][idx]
        M_dense = np.logspace(np.log10(M_guess / 10),
                              np.log10(M_guess * 10), n_dense)
        f_d, d_d, _, _tau_d = _sweep(M_dense)
        valid_d = np.isfinite(d_d)
        if valid_d.any():
            M_fine = M_dense[valid_d]
            d_fine = d_d[valid_d]
            idx_res = np.argmax(d_fine)
            M_res   = M_fine[idx_res]
            f_res   = f_d[valid_d][idx_res]
            d_res   = d_fine[idx_res]

    # Combine coarse + dense
    if M_fine is not None:
        M_comb = np.concatenate([M_c[valid_c], M_fine])
        d_comb = np.concatenate([d_c[valid_c], d_fine])
        order  = np.argsort(M_comb)
        M_comb, d_comb = M_comb[order], d_comb[order]
        _, uniq = np.unique(M_comb, return_index=True)
        M_comb, d_comb = M_comb[uniq], d_comb[uniq]
    else:
        M_comb = M_c[valid_c]
        d_comb = d_c[valid_c]

    return {
        'f': f_c[valid_c],
        'd': d_c[valid_c],
        'M': M_c[valid_c],
        'M_combined': M_comb,
        'd_combined': d_comb,
        'f_res': f_res,
        'd_res': d_res,
        'M_res': M_res,
    }


def _diagnose_sweep_failure(det_name, M_array, freq_vals, d_vals,
                            tau_vals, f_band, det):
    """
    Called when a coarse sweep produces zero finite d_max values.
    Prints a single, human-readable summary of *why* no signal was detected,
    without spamming one line per mass point.

    Parameters
    ----------
    det_name  : str            — detector label for the printout
    M_array   : array          — mass grid used in the coarse sweep
    freq_vals : array          — f_t computed at each mass (NaN if freq_func failed)
    d_vals    : array          — d_max at each mass (NaN = no detection)
    tau_vals  : array          — tau_val at each mass (NaN if not reached)
    f_band    : (float, float) — the f_band passed to run_sweep
    det       : MagneticWeberBar | str — detector object / key
    """
    prefix = f"  [WARN] {det_name}:"

    # ── Frequency computation failures ────────────────────────────────────────
    n_freq_nan = int(np.sum(~np.isfinite(freq_vals)))
    n_total    = len(freq_vals)

    if n_freq_nan == n_total:
        print(f"{prefix} freq_func raised exceptions for ALL {n_total} mass "
              f"points — check the source factory inputs (alpha, filepath, etc.).")
        return

    finite_freqs = freq_vals[np.isfinite(freq_vals)]
    f_lo, f_hi   = float(np.nanmin(finite_freqs)), float(np.nanmax(finite_freqs))
    band_lo, band_hi = f_band

    # ── All frequencies below band ─────────────────────────────────────────────
    if f_hi < band_lo:
        print(f"{prefix} ALL computed frequencies lie BELOW the band "
              f"[{band_lo:.2e}, {band_hi:.2e}] Hz. "
              f"Freq range in sweep: [{f_lo:.2e}, {f_hi:.2e}] Hz. "
              f"Try a larger alpha or a higher-mass BH range.")
        return

    # ── All frequencies above band ─────────────────────────────────────────────
    if f_lo > band_hi:
        print(f"{prefix} ALL computed frequencies lie ABOVE the band "
              f"[{band_lo:.2e}, {band_hi:.2e}] Hz. "
              f"Freq range in sweep: [{f_lo:.2e}, {f_hi:.2e}] Hz. "
              f"Try a smaller alpha or a lower-mass BH range.")
        return

    # ── Some frequencies are in-band — investigate why d_max is still NaN ─────
    in_band_mask = (freq_vals >= band_lo) & (freq_vals <= band_hi)
    n_in_band    = int(np.sum(in_band_mask))

    # Check: did the noise PSD return NaN for all in-band points?
    noise_nan_count = 0
    for f in finite_freqs[(finite_freqs >= band_lo) & (finite_freqs <= band_hi)]:
        try:
            sn = _get_noise(det, float(f))
            if not np.isfinite(sn) or sn <= 0:
                noise_nan_count += 1
        except Exception:
            noise_nan_count += 1

    if noise_nan_count == n_in_band and n_in_band > 0:
        print(f"{prefix} {n_in_band} mass points have in-band frequencies "
              f"[{max(band_lo,f_lo):.2e}–{min(band_hi,f_hi):.2e}] Hz "
              f"but the detector noise PSD returned NaN/zero for ALL of them "
              f"(frequencies may lie outside the detector's hardware bandwidth).")
        return

    # Generic catch-all for mixed / unknown reasons
    frac_in = n_in_band / n_total
    print(f"{prefix} {n_in_band}/{n_total} mass points ({100*frac_in:.0f}%) "
          f"have in-band frequencies but d_max was NaN for all. "
          f"Freq range in sweep: [{f_lo:.2e}, {f_hi:.2e}] Hz. "
          f"Possible causes: h_func/tau_func exceptions, zero strain, "
          f"or non-finite noise PSD. Run with debug=True for details.")


def _check_filepath(filepath, alpha, M_range):
    """
    Validate that the superradiance .dat file is accessible and that
    sr_rate_dimensioned can be called without error for a test mass.
    Prints a clear warning (once) if anything is wrong.

    Returns True if OK, False if something failed.
    """
    import os
    if not os.path.isfile(filepath):
        print(f"\n[ERROR] Superradiance file NOT FOUND:\n"
              f"        {filepath}\n"
              f"        Check that the path is correct relative to your "
              f"working directory.")
        return False

    # Try a call at the geometric-mean mass of the sweep range
    M_test = np.sqrt(M_range[0] * M_range[1])
    try:
        sr_rate_dimensioned(alpha, M_test, filepath=filepath, method='cf')
    except Exception as exc:
        print(f"\n[ERROR] sr_rate_dimensioned failed on a test call "
              f"(M={M_test:.2e} Msun, alpha={alpha}):\n"
              f"        {type(exc).__name__}: {exc}\n"
              f"        The file exists but could not be read or parsed.")
        return False

    return True


def run_sweep(freq_func, h_func, tau_func,
              M_range  = (1e-12, 1e4),
              n_coarse = 300,
              n_dense  = 800,
              f_band   = (1e2, 1e8),
              rho_star = 1.0,
              include_ligo: bool = True,
              strict_response: bool = False):
    """
    Run the two-stage mass sweep for every detector.

    strict_response propagates the response checks in compute_point; with True,
    short-time or hypothetical-model limitations raise rather than only warn.

    Returns
    -------
    results : dict
        Keys are detector labels.
        Each value is the dict returned by _single_det_sweep, plus 'name'.

        MWB detectors : 'ADMX-EFR', 'DMRadio-GUT'
        IFO detectors : 'LIGO HF' and tabulated LIGO O4a (if include_ligo=True)
        Broadband catalogue detectors use their native sensitivity bands.
    """
    results = {}

    # MWB detectors
    mwb_f_band = f_band
    for det in MWB_DETECTORS:
        print(f"  Sweeping {det.name}...")
        data = _single_det_sweep(
            freq_func, h_func, tau_func,
            det, mwb_f_band, M_range, n_coarse, n_dense, rho_star,
            strict_response=strict_response,
        )
        data['name'] = det.name
        results[det.name] = data

    # IFO detectors
    if include_ligo:
        for key, ifo in IFO_DETECTORS.items():
            print(f"  Sweeping {ifo.name}...")
            if key == 'ligo_data':
                ifo_f_band = (10, 1000)  # adjust to your file range
            else:
                ifo_f_band = (ifo.f_FSR, 1e11)
            data = _single_det_sweep(
                freq_func, h_func, tau_func,
                key, ifo_f_band, M_range, n_coarse, n_dense, rho_star,
                strict_response=strict_response,
            )
            data['name'] = ifo.name
            results[ifo.name] = data

    for key, det in SHARK_FIN_DETECTORS.items():
        if key == 'ligo_o4a' and not include_ligo:
            continue
        print(f"  Sweeping {det.name}...")
        data = _single_det_sweep(
            freq_func, h_func, tau_func, det, det.frequency_band,
            M_range, n_coarse, n_dense, rho_star,
            strict_response=strict_response,
        )
        data['name'] = det.name
        results[det.name] = data

    return results


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

# Colour and style assigned per detector name
_DET_STYLE = {
    'MWB-EFR'    : {'color': 'steelblue', 'ls': '-'},
    'MWB-DMR'    : {'color': 'teal',      'ls': '-'},
    'LIGO HF'    : {'color': 'black',     'ls': '--'},
    'LIGO'       : {'color': 'black',      'ls': '-'},
    **{det.name: {'color': det.color, 'ls': '-'}
       for det in SHARK_FIN_DETECTORS.values()},
}

def plot_reach(results, alpha, process_label,
               savepath=None,
               show_noise_curves=True,
               xlim=None, ylim=None,
               show_merger_reach=False,
               merger_spin_threshold=0.6,
               merger_spin_model='matched',
               merger_mass_sigma=0.5,
               merger_fpbh=1.0,
               merger_t_over_t0=1.0,
               merger_num_points=60,
               merger_rate_grid_points=90):
    """
    Plot d_max vs M_BH for all detectors in results.

    Parameters
    ----------
    results : dict
        Output of run_sweep().
    alpha : float
        Gravitational coupling (for title).
    process_label : str
        LaTeX string describing the process (for title/legend).
    savepath : str, optional
        Save path for the PDF.
    show_noise_curves : bool
        If True, add a right-hand axis with sqrt(S_h^noise) vs M_BH.
    xlim, ylim : tuple, optional
        Axis limits.  Defaults chosen automatically.
    show_merger_reach : bool
        If True, overlay the one-event-per-year PBH merger reach curve.
    merger_spin_threshold : float
        Final-spin threshold used for the shaded merger-reach region.
    """
    plt.rcParams.update({
        "text.usetex"        : True,
        "font.family"        : "serif",
        "font.serif"         : ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}",
    })

    fig, ax1 = plt.subplots(figsize=(6.5, 5.4))
    fig.subplots_adjust(top=0.82)

    # ── Distance reach curves ─────────────────────────────────────────────────
    for name, data in results.items():
        M_plot = data['M_combined']
        d_plot = data['d_combined']
        if len(M_plot) == 0:
            continue

        style = _DET_STYLE.get(name, {'color': 'gray', 'ls': '-'})
        ax1.loglog(M_plot, d_plot,
                   color=style['color'], linewidth=2.0,
                   linestyle=style['ls'], label=name)


    # ── Optional PBH merger reach overlay ────────────────────────────────────
    merger_fill = None
    merger_label = None
    if show_merger_reach:
        fpbh_specs = [
            (1.0, 'red', '-', 2.2, r'$f_{\mathrm{PBH}} = 1$'),
            (0.1, 'orange', '-', 2.0, r'$f_{\mathrm{PBH}} = 0.1$'),
            (0.001, 'yellow', '-', 2.0, r'$f_{\mathrm{PBH}} = 0.001$'),
        ]

        curve_data = []
        for fpbh_value, color, linestyle, linewidth, label in fpbh_specs:
            merger_masses, merger_reach_spin, _ = compute_merger_reach_curve(
                post_merger_mass_range=xlim if xlim is not None else (1e-12, 1e4),
                num_points=merger_num_points,
                a_star_threshold=merger_spin_threshold,
                spin_model=merger_spin_model,
                mass_sigma=merger_mass_sigma,
                fpbh=fpbh_value,
                t_over_t0=merger_t_over_t0,
                rate_grid_points=merger_rate_grid_points,
            )
            curve_data.append((fpbh_value, color, linestyle, linewidth, label, merger_masses, merger_reach_spin))

        for fpbh_value, color, linestyle, linewidth, label, merger_masses, merger_reach_spin in curve_data:
            ax1.loglog(
                merger_masses,
                merger_reach_spin,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                label=label,
            )

        finite_spin_vals = []
        for _, _, _, _, _, _, merger_reach_spin in curve_data:
            finite_spin = np.isfinite(merger_reach_spin) & (merger_reach_spin > 0)
            if finite_spin.any():
                finite_spin_vals.append(np.nanmax(merger_reach_spin[finite_spin]))

        if len(finite_spin_vals) > 0:
            y_top = max(finite_spin_vals) * 3.0
            base_masses = curve_data[0][5]
            base_reach_spin = curve_data[0][6]
            finite_spin = np.isfinite(base_reach_spin) & (base_reach_spin > 0)

            ax1.fill_between(
                base_masses,
                base_reach_spin,
                y_top,
                where=finite_spin,
                color='firebrick',
                alpha=0.12,
                interpolate=True,
                zorder=0,
            )
            merger_fill = y_top
            merger_label = (
                rf'Shaded region: $\geq 1$ event yr$^{{-1}}$'
                rf' for $a_* \geq {merger_spin_threshold:.2f}$'
            )

    # ── Noise curves on twin axis ─────────────────────────────────────────────
    if show_noise_curves:
        # Build a frequency-to-mass map from ADMX-EFR coarse data
        admx_data = results.get('ADMX-EFR', {})
        f_c = admx_data.get('f', np.array([]))
        M_c = admx_data.get('M', np.array([]))
        valid = np.isfinite(f_c) & np.isfinite(M_c)

        if valid.sum() >= 2:
            from scipy.interpolate import interp1d

            order = np.argsort(f_c[valid])
            f_s   = f_c[valid][order]
            M_s   = M_c[valid][order]
            _, ui = np.unique(f_s, return_index=True)
            f_u, M_u = f_s[ui], M_s[ui]

            if len(f_u) >= 2:
                f2M = interp1d(np.log10(f_u), np.log10(M_u),
                               bounds_error=False, fill_value=np.nan)

                ax_noise = ax1.twinx()
                freqs_n  = np.logspace(2, 10, 5000)
                log_M_n  = f2M(np.log10(freqs_n))
                ok       = np.isfinite(log_M_n)

                if ok.any():
                    M_n = 10.0**log_M_n[ok]
                    f_n = freqs_n[ok]
                    order2 = np.argsort(M_n)
                    M_n, f_n = M_n[order2], f_n[order2]

                    noise_specs = [
                        ('ADMX-EFR',
                         lambda f: mwb_noise_psd(ADMX_EFR,    np.asarray(f)),
                         'gray', '--'),
                        ('DMRadio-GUT',
                         lambda f: mwb_noise_psd(DMRADIO_GUT, np.asarray(f)),
                         'darkgray', ':'),
                        ('LIGO HF',
                         lambda f: ifo_noise_psd(np.asarray(f), 'adv_ligo'),
                         'plum', '-.'),
                    ]
                    for det_label, noise_fn, col, ls in noise_specs:
                        Sn = np.sqrt(noise_fn(f_n))
                        fin = np.isfinite(Sn)
                        if fin.any():
                            ax_noise.loglog(
                                M_n[fin], Sn[fin],
                                color=col, linewidth=1.0, linestyle=ls,
                                alpha=0.6,
                                label=fr'{det_label} $\sqrt{{S_h^\mathrm{{noise}}}}$',
                            )

                ax_noise.set_ylabel(
                    r'$\left(S_h^\mathrm{noise}\right)^{1/2}\ [\mathrm{Hz}^{-1/2}]$',
                    fontsize=10, color='gray',
                )
                ax_noise.tick_params(axis='y', labelcolor='gray')

                # Merge legends
                lines1, labs1 = ax1.get_legend_handles_labels()
                lines2, labs2 = ax_noise.get_legend_handles_labels()
                seen = {}
                for ln, lb in zip(lines1 + lines2, labs1 + labs2):
                    if lb not in seen:
                        seen[lb] = ln
                ax1.legend(seen.values(), seen.keys(),
                           fontsize=7, loc='upper left', frameon=False)
        else:
            ax1.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16),
                   ncol=3, frameon=False)
    else:
        ax1.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16),
                   ncol=3, frameon=False)

    # ── Axis labels, limits, title ────────────────────────────────────────────
    ax1.set_xlabel(r'$M_\mathrm{BH}\ [M_\odot]$', fontsize=13)
    ax1.set_ylabel(r'$d_\mathrm{max}\ [\mathrm{kpc}]$', fontsize=13)

    if xlim is not None:
        ax1.set_xlim(*xlim)
    if ylim is not None:
        ax1.set_ylim(*ylim)

    """title = (
        process_label + '\n'
        + fr'$\alpha = {alpha}$'
    )
    ax1.set_title(title, fontsize=10, pad=6)"""
    ax1.grid(True, which='both', alpha=0.25)

    plt.tight_layout()

    if merger_fill is not None:
        x_min, x_max = sorted(ax1.get_xlim())
        visible = finite_spin & (base_masses >= x_min) & (base_masses <= x_max)
        masses = base_masses[visible]
        boundary = base_reach_spin[visible]
        if masses.size >= 2:
            center = (masses.size - 1) // 2
            segment = slice(center, center + 2)
            points = ax1.transData.transform(
                np.column_stack((masses[segment], boundary[segment]))
            )
            dx, dy = points[1] - points[0]
            angle = np.degrees(np.arctan2(dy, dx))
            log_mass = np.mean(np.log10(masses[segment]))
            log_boundary = np.mean(np.log10(boundary[segment]))
            upper = min(merger_fill, max(ax1.get_ylim()))
            lower = max(10**log_boundary, min(ax1.get_ylim()))
            if lower < upper:
                log_label_height = (0.65 * np.log10(lower) +
                                    0.35 * np.log10(upper))
                ax1.text(
                    10**log_mass, 10**log_label_height, merger_label,
                    fontsize=8, color='firebrick', ha='center', va='center',
                    rotation=angle, rotation_mode='anchor',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                              edgecolor='none', alpha=0.7),
                )


    if savepath is not None:
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f'[saved] {savepath}')

    plt.show()
    return fig, ax1


def compute_merger_reach_curve(
    post_merger_mass_range=(1e-12, 1e4),
    num_points=60,
    a_star_threshold=0.6,
    spin_model='matched',
    mass_sigma=0.5,
    fpbh=1.0,
    t_over_t0=1.0,
    rate_grid_points=90,
):
    """Compute the distance enclosing 1 merger event/year for spin-cut and no-cut cases.

    The plotted x-axis is the post-merger mass M_post, so the merger-rate
    calculation is performed using component masses centered at M_post / 2.
    Distances invert the Galactic density-weighted volume in GalacticMergerRate.
    """
    post_merger_masses = np.logspace(
        np.log10(post_merger_mass_range[0]),
        np.log10(post_merger_mass_range[1]),
        num_points,
    )

    reach_spin = np.full_like(post_merger_masses, np.nan, dtype=float)
    reach_all = np.full_like(post_merger_masses, np.nan, dtype=float)

    for idx, mass_post in enumerate(post_merger_masses):
        component_mass = 0.5 * mass_post
        m_min = component_mass * np.exp(-5.0 * mass_sigma)
        m_max = component_mass * np.exp(5.0 * mass_sigma)

        try:
            rate_spin_kpc = total_rate_above_spin_threshold(
                m_min=m_min,
                m_max=m_max,
                n_points=rate_grid_points,
                m_c=component_mass,
                sigma=mass_sigma,
                a_star_threshold=a_star_threshold,
                spin_model=spin_model,
                fpbh=fpbh,
                t_over_t0=t_over_t0,
                volume_unit='kpc',
            )
            reach_spin[idx] = _rate_density_to_distance_kpc(rate_spin_kpc)
        except Exception:
            reach_spin[idx] = np.nan

        try:
            rate_all_gpc = integrate_rate_over_square_grid(
                m_min=m_min,
                m_max=m_max,
                n_points=rate_grid_points,
                m_c=component_mass,
                sigma=mass_sigma,
                fpbh=fpbh,
                t_over_t0=t_over_t0,
                nu_threshold=None,
            )
            rate_all_kpc = convert_rate_volume_unit(
                rate_all_gpc,
                from_unit='gpc',
                to_unit='kpc',
            )
            reach_all[idx] = _rate_density_to_distance_kpc(rate_all_kpc)
        except Exception:
            reach_all[idx] = np.nan

    return post_merger_masses, reach_spin, reach_all


# ═════════════════════════════════════════════════════════════════════════════
# Main — edit ONLY this block
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # ── Common parameters ─────────────────────────────────────────────────────
    alpha      = 0.4
    astar_init = 0.69
    M_range    = (1e-12, 1e4)
    rho_star   = 1.0               # SNR threshold
    savedir    = 'Sem 2/4. Detector Distance Reach/Plots'
    SHOW_MERGER_REACH = True
    MERGER_SPIN_THRESHOLD = 0.6
    MERGER_MASS_SIGMA = 0.5
    MERGER_FPBH = 0.1
    MERGER_T_OVER_T0 = 1.0
    MERGER_NUM_POINTS = 60
    MERGER_RATE_GRID_POINTS = 90

    # ── Choose process: 'transition' or 'annihilation' ────────────────────────
    PROCESS = 'transition'         # <─── change this

    # ─────────────────────────────────────────────────────────────────────────
    if PROCESS == 'transition':
        # Transition: |n_e l_e m_e> -> |n_g l_g m_g>
        transition    = '3p 2p'
        n_e, n_g      = 3, 2       # principal quantum numbers
        process_label = r'$|322\rangle \to |211\rangle$ (transition)'
        filepath      = str(
            sem2_dir / "2. Relativistic Superradiance Rate/Mathematica/"
                       "SR_n2l1m1_at0.990_aMin0.010_aMax0.500_20260310.dat"
        )
        f_band        = (1e2, 1e8)
        savepath      = f'{savedir}/reach_transition.pdf'

        print("Building transition source functions...")
        freq_func, h_func, tau_func = make_transition_source(
            alpha, transition, n_e, n_g, filepath, debug=False,
        )
        # Validate the superradiance file before committing to a long sweep
        if not _check_filepath(filepath, alpha, M_range):
            print("[ABORT] Cannot proceed without a valid superradiance file.")
            sys.exit(1)

    elif PROCESS == 'annihilation':
        # Annihilation: |n l m>
        level         = '2p'
        n, l, m       = 2, 1, 1
        process_label = r'$|211\rangle$ (annihilation)'
        f_band        = (1e2, 1e8)
        savepath      = f'{savedir}/reach_annihilation.pdf'

        print("Building annihilation source functions...")
        freq_func, h_func, tau_func = make_annihilation_source(
            alpha, level, n, l, m, astar_init, debug=False,
        )

    else:
        raise ValueError(f"Unknown PROCESS: {PROCESS!r}")

    # ── Run sweep across all detectors ────────────────────────────────────────
    print(f"\nRunning mass sweep ({PROCESS})...")
    results = run_sweep(
        freq_func, h_func, tau_func,
        M_range      = M_range,
        f_band       = f_band,
        rho_star     = rho_star,
        include_ligo = True,
    )

    # ── Print peak distances ──────────────────────────────────────────────────
    print("\nPeak distance reaches:")
    print("-" * 45)
    for name, data in results.items():
        if np.isfinite(data['d_res']):
            print(f"  {name:<15}: {data['d_res']:.3e} kpc  "
                  f"at M = {data['M_res']:.3e} Msun  "
                  f"(f = {data['f_res']:.3e} Hz)")
        else:
            print(f"  {name:<15}: no detectable signal in sweep range")

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\nPlotting...")
    plot_reach(
        results, alpha, process_label,
        savepath          = savepath,
        show_noise_curves = False,
        show_merger_reach = SHOW_MERGER_REACH,
        merger_spin_threshold = MERGER_SPIN_THRESHOLD,
        merger_mass_sigma = MERGER_MASS_SIGMA,
        merger_fpbh = MERGER_FPBH,
        merger_t_over_t0 = MERGER_T_OVER_T0,
        merger_num_points = MERGER_NUM_POINTS,
        merger_rate_grid_points = MERGER_RATE_GRID_POINTS,
    )
