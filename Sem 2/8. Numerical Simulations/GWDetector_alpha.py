"""
GWDetector_alpha.py
===================

Computes and plots the maximum detectable distance d_max(alpha) for
superradiance GW sources, using the peak-strain output files produced by
run_alpha_sweep() in superradiance_simulation.py.

For a fixed BH mass M_BH and spin a_star, one .dat file is produced per
alpha by the simulation sweep.  This script reads the entire alpha-sweep
data directory, converts the peak GW strain at 1 kpc into a detector
distance reach for each detector, and overlays the PBH merger-rate reach
as a horizontal line (constant for fixed mass).

Detectors
---------
- ADMX-EFR         (Magnetic Weber Bar)
- DMRadio-GUT      (Magnetic Weber Bar)
- LIGO HF          (IFO, Schnabel & Korobko extrapolation)

Usage
-----
Edit the USER PARAMETERS block at the bottom and run:

    python GWDetector_alpha.py

Physics
-------
Each simulation .dat file stores h_peak at 1 kpc and a GW frequency.
The conversion to detector reach is:

    h_unit     = h_peak_1kpc * KPC_TO_M            [strain at 1 m]
    tau_obs    = min(fwhm_yr * YEAR_S, ONE_YEAR_S)  [capped at 1 yr]
    d_max [m]  = h_unit * sqrt(tau_obs / S_h) / rho_star
    d_max [kpc]= d_max [m] / KPC_TO_M

where S_h is the detector noise PSD at the emission frequency [Hz^-1].

Filters applied per level before computing d_max
-------------------------------------------------
1. Superradiance condition:  alpha < m * a_star / (2*(1+sqrt(1-a_star^2)))
   Levels that violate this are not SR-active and are skipped.
2. Cosmological time cut:  t_peak_yr <= T_PEAK_MAX_YR (default 1e8 yr)
   Signals that peak after this are excluded.
3. Frequency gating:  _get_noise() returns NaN for frequencies outside
   each detector's sensitive band; compute_d_max_from_peak() propagates
   this to a NaN reach, so out-of-band signals never appear on the plot.
"""

import re
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Import all detector machinery from GWDetectors.py
# ─────────────────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "4. Detector Distance Reach"))
from GalacticMergerRate import (
    rate_density_to_distance_kpc as _rate_density_to_distance_kpc,
    effective_volume_kpc3, homogeneous_radius_to_galactic_kpc,
)
from GWDetectors import (
    G_N_NAT, EV_TO_SI, INV_EV_TO_M, KPC_TO_M,
    MagneticWeberBar, ADMX_EFR, DMRADIO_GUT, MWB_DETECTORS,
    mwb_noise_psd,
    IFOConfig, IFO_DETECTORS,
    ifo_noise_psd,
)

# ─────────────────────────────────────────────────────────────────────────────
# Resolve merger-rate module paths
# ─────────────────────────────────────────────────────────────────────────────

current_dir = Path(__file__).resolve().parent
sem2_dir    = None
for p in current_dir.parents:
    if p.name == "Sem 2":
        sem2_dir = p
        break
if sem2_dir is None:
    sem2_dir = current_dir.parent

merger_dir = sem2_dir / "6. PBH spin and mass distribution"
if not merger_dir.exists():
    for p in current_dir.parents:
        candidate = p / "6. PBH spin and mass distribution"
        if candidate.exists():
            merger_dir = candidate
            break
sys.path.append(str(merger_dir.resolve()))

from MergerRate import (
    convert_rate_volume_unit,
    integrate_rate_over_square_grid,
    total_rate_above_spin_threshold,
)

# ─────────────────────────────────────────────────────────────────────────────
# Physical constants
# ─────────────────────────────────────────────────────────────────────────────

ONE_YEAR_S = 365.25 * 24.0 * 3600.0    # [s]
YEAR_S     = ONE_YEAR_S

# SI constants used for the axion mass top axis
# mu [eV] = alpha / r_g [eV^-1],  r_g [eV^-1] = G M / c^2 / (hbar*c/eV)
_G_SI        = 6.674e-11    # m^3 kg^-1 s^-2
_C_SI        = 2.998e8      # m s^-1
_M_SUN_KG    = 1.989e30     # kg
_HBAR_C_EV_M = 1.973e-7     # hbar*c in eV*m
_EV_TO_J     = 1.602176634e-19  # J per eV
_H_PLANCK    = 6.62607015e-34   # J s

# For annihilation: f_GW = 2 * mu_a * eV / h  (~4.836e14 Hz/eV)
_MU_TO_FGW = 2.0 * _EV_TO_J / _H_PLANCK   # Hz per eV

# Maximum t_peak: signals peaking later than this are excluded
T_PEAK_MAX_YR = 1e9         # [yr]


def _detector_max_freq_hz(det, f_lo=1.0, f_hi=5e10, n_pts=2000):
    """
    Find the maximum frequency [Hz] where a detector has a finite, positive
    noise PSD, by scanning a log-spaced frequency grid.
    """
    freqs = np.geomspace(f_lo, f_hi, n_pts)
    f_max = np.nan
    for f in freqs:
        try:
            s = _get_noise(det, f)
            if np.isfinite(s) and s > 0:
                f_max = f
        except Exception:
            pass
    return f_max


# ═════════════════════════════════════════════════════════════════════════════
# Filename parsing
# ═════════════════════════════════════════════════════════════════════════════

def parse_alpha_from_filename(filename):
    """
    Extract the alpha value from a save_peak_tables() filename.

    Naming convention:
        peaks_{process}_M{mass}_alpha{alpha}_a{spin}.dat

    Handles both dot and underscore as decimal separator.

    Examples
    --------
    peaks_annihilation_M1e-6_alpha0.4_a0.65.dat   -> 0.4
    peaks_transitions_M1e-6_alpha0.001_a0.65.dat  -> 0.001
    peaks_annihilation_M1e-6_alpha0_4_a0_65.dat   -> 0.4
    """
    stem = filename
    if stem.endswith('.dat'):
        stem = stem[:-4]

    # Find 'alpha' then take up to the next '_a' (spin token)
    idx = stem.find('alpha')
    if idx == -1:
        raise ValueError(f"Could not parse alpha from filename: {filename!r}")

    raw = stem[idx + 5:]            # everything after 'alpha'
    end = raw.find('_a')
    if end != -1:
        raw = raw[:end]

    raw = raw.replace('_', '.').strip('.')
    raw = re.sub(r'\.{2,}', '.', raw)

    try:
        value = float(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    raise ValueError(f"Could not parse alpha from filename: {filename!r}")


def parse_mass_from_filename(filename):
    """
    Extract the BH mass from a save_peak_tables() filename.

    Examples
    --------
    peaks_annihilation_M1e-6_alpha0.4_a0.65.dat  -> 1e-6
    peaks_annihilation_M1e-11_alpha0.1_a0.65.dat -> 1e-11
    """
    stem = filename
    if stem.endswith('.dat'):
        stem = stem[:-4]

    # Find '_M' then take up to '_alpha'
    idx = stem.find('_M')
    if idx == -1:
        raise ValueError(f"Could not parse mass from filename: {filename!r}")

    raw = stem[idx + 2:]
    end = raw.find('_alpha')
    if end != -1:
        raw = raw[:end]

    raw = raw.replace('_', '.').strip('.')
    raw = re.sub(r'\.{2,}', '.', raw)

    try:
        value = float(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    raise ValueError(f"Could not parse mass from filename: {filename!r}")


def parse_spin_from_filename(filename):
    """
    Extract the initial BH spin a_star from a save_peak_tables() filename.

    The spin is the last token in the stem, after the final '_a'.

    Examples
    --------
    peaks_transitions_M1e-6_alpha0.001_a0.65.dat -> 0.65
    peaks_annihilation_M1e-6_alpha0_4_a0_65.dat  -> 0.65
    """
    stem = filename
    if stem.endswith('.dat'):
        stem = stem[:-4]

    # Take everything after the LAST '_a' in the stem
    idx = stem.rfind('_a')
    if idx == -1:
        raise ValueError(f"Could not parse spin from filename: {filename!r}")

    raw = stem[idx + 2:]
    raw = raw.replace('_', '.').strip('.')
    raw = re.sub(r'\.{2,}', '.', raw)

    try:
        value = float(raw)
        if 0.0 < value <= 1.0:
            return value
    except ValueError:
        pass
    raise ValueError(f"Could not parse spin from filename: {filename!r}")


# ═════════════════════════════════════════════════════════════════════════════
# Data loading
# ═════════════════════════════════════════════════════════════════════════════

def load_alpha_sweep_file(filepath):
    """
    Load a single peak-strain .dat file produced by save_peak_tables().

    Tab-delimited with a header row; one row per SR level.
    All columns are imported including t_peak_yr (stored for future use).

    Returns
    -------
    list of dicts with keys:
        label        : str   -- level label, e.g. '|211>'
        peak_strain  : float -- peak GW strain at 1 kpc  [dimensionless]
        fwhm_yr      : float -- FWHM signal duration  [yr]
        t_peak_yr    : float -- time of peak  [yr]
        frequency_hz : float -- GW emission frequency  [Hz]
    """
    rows = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            rows.append({
                'label'       : row['label'],
                'peak_strain' : float(row['peak_strain']),
                'fwhm_yr'     : float(row['fwhm_yr']),
                't_peak_yr'   : float(row['t_peak_yr']),
                'frequency_hz': float(row['frequency_hz']),
            })
    return rows


def load_all_sweep_files(data_dir, process='annihilation', mass_filter=None):
    """
    Load all peak-strain files for the requested process from data_dir,
    optionally restricting to files whose encoded BH mass matches mass_filter.

    Parameters
    ----------
    data_dir    : str or Path
    process     : str -- 'annihilation' or 'transitions'
    mass_filter : float or None -- if set, only files with a matching mass
                  token (within 0.1%) are loaded

    Returns
    -------
    sweep : list of dicts (sorted by ascending alpha), each with:
        'alpha'  : float
        'a_star' : float
        'levels' : list of level dicts from load_alpha_sweep_file()
    """
    data_dir = Path(data_dir)
    pattern  = f'peaks_{process}_*.dat'
    files    = sorted(data_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No '{pattern}' files found in '{data_dir}'.\n"
            f"  Check DATA_DIR and PROCESS in the USER PARAMETERS block."
        )

    sweep = []
    for fp in files:
        # ── Mass filter ───────────────────────────────────────────────────────
        if mass_filter is not None:
            try:
                file_mass = parse_mass_from_filename(fp.name)
            except ValueError as exc:
                print(f"  [WARN] Skipping {fp.name}: {exc}")
                continue
            if not np.isclose(file_mass, mass_filter, rtol=1e-3):
                continue

        # ── Parse metadata ────────────────────────────────────────────────────
        try:
            alpha  = parse_alpha_from_filename(fp.name)
            a_star = parse_spin_from_filename(fp.name)
            levels = load_alpha_sweep_file(fp)
        except Exception as exc:
            print(f"  [WARN] Skipping {fp.name}: {exc}")
            continue

        sweep.append({'alpha': alpha, 'a_star': a_star, 'levels': levels})
        print(f"  Loaded alpha = {alpha:.5g}  a* = {a_star}  "
              f"({len(levels)} levels)  [{fp.name}]")

    sweep.sort(key=lambda x: x['alpha'])
    print(f"Total: {len(sweep)} alpha points loaded.\n")
    return sweep


# ═════════════════════════════════════════════════════════════════════════════
# Superradiance condition helpers
# ═════════════════════════════════════════════════════════════════════════════

def _parse_m_from_label(label):
    """
    Extract the azimuthal quantum number m from a level label string.

    Takes the third digit of the first |nlm> state in the label, which is
    the excited state for transitions and the only state for annihilation.

    Examples:  '|211>' -> 1,  '|322>' -> 2,  '|644>->|544>' -> 4
    """
    match = re.search(r'\|(\d)(\d)(\d)', label)
    if match:
        return int(match.group(3))
    return None


def _is_superradiant(alpha, a_star, m):
    """
    Return True if the level satisfies the superradiance condition.

    The condition omega_nlm < m * Omega_H reduces (the binding correction
    alpha^2/n^2 cancels from both sides) to:

        alpha < m * a_star / (2 * (1 + sqrt(1 - a_star^2)))

    Parameters
    ----------
    alpha  : float -- gravitational fine-structure constant
    a_star : float -- dimensionless BH spin
    m      : int   -- azimuthal quantum number
    """
    if a_star <= 0.0 or m <= 0:
        return False
    Omega_H_factor = a_star / (2.0 * (1.0 + np.sqrt(max(0.0, 1.0 - a_star**2))))
    return alpha < m * Omega_H_factor


# ═════════════════════════════════════════════════════════════════════════════
# Detector noise helpers
# ═════════════════════════════════════════════════════════════════════════════

def _get_noise(det, f_t):
    """
    Return S_h_noise [Hz^-1] at frequency f_t.

    Returns NaN for frequencies outside the detector's sensitive band,
    which causes compute_d_max_from_peak() to return NaN -- those signals
    are automatically excluded from the plot.
    """
    if isinstance(det, MagneticWeberBar):
        return mwb_noise_psd(det, np.array([f_t]))[0]
    elif isinstance(det, str):
        return ifo_noise_psd(np.array([f_t]), detector_key=det)[0]
    else:
        raise TypeError(f"det must be MagneticWeberBar or str, got {type(det)}")


def _get_ring_up_time(det):
    """Return ring-up time [s] for a MWB or IFO detector."""
    if isinstance(det, MagneticWeberBar):
        return det.ring_up_time()
    elif isinstance(det, str):
        return IFO_DETECTORS[det].ring_up_time()
    else:
        raise TypeError(f"det must be MagneticWeberBar or str, got {type(det)}")


# ═════════════════════════════════════════════════════════════════════════════
# d_max computation from simulation peak data
# ═════════════════════════════════════════════════════════════════════════════

def compute_d_max_from_peak(peak_strain_1kpc, frequency_hz, fwhm_yr,
                             det, rho_star=1.0):
    """
    Compute the maximum detectable distance for a single SR level and detector.

    Parameters
    ----------
    peak_strain_1kpc : float -- peak GW strain at 1 kpc
    frequency_hz     : float -- GW emission frequency [Hz]
    fwhm_yr          : float -- signal duration (FWHM) [yr]
    det              : MagneticWeberBar | str
    rho_star         : float -- SNR threshold

    Returns
    -------
    d_max_kpc : float or nan

    Notes
    -----
    h_unit   = peak_strain_1kpc * KPC_TO_M      [strain at 1 m]
    tau_obs  = min(fwhm_yr * YEAR_S, ONE_YEAR_S)
    d_max(m) = h_unit * sqrt(tau_obs / S_h) / rho_star

    Out-of-band frequencies return NaN via _get_noise(); the ring-up
    threshold is enforced before any distance is computed.
    """
    if not (np.isfinite(peak_strain_1kpc) and peak_strain_1kpc > 1e-50):
        return np.nan
    if not (np.isfinite(frequency_hz) and frequency_hz > 0):
        return np.nan
    if not (np.isfinite(fwhm_yr) and fwhm_yr > 0):
        return np.nan

    h_unit = peak_strain_1kpc * KPC_TO_M       # strain at 1 m

    tau_val = fwhm_yr * YEAR_S                  # [s]
    try:
        t_ring = _get_ring_up_time(det)
    except Exception:
        t_ring = 0.0
    if tau_val < t_ring:
        return np.nan

    tau_obs = min(tau_val, 1*ONE_YEAR_S)

    try:
        S_h = _get_noise(det, frequency_hz)
    except Exception:
        return np.nan
    if not (np.isfinite(S_h) and S_h > 0):
        return np.nan

    d_max_m   = h_unit * np.sqrt(tau_obs / S_h) / rho_star
    d_max_kpc = d_max_m / KPC_TO_M

    return d_max_kpc if (np.isfinite(d_max_kpc) and d_max_kpc > 0) else np.nan


def best_d_max_for_alpha(levels, det, rho_star=1.0, level_label=None,
                          alpha=None, a_star=None,
                          t_peak_max_yr=T_PEAK_MAX_YR):
    """
    For a single alpha point, return the largest d_max across SR levels.

    Parameters
    ----------
    levels        : list of dicts from load_alpha_sweep_file()
    det           : MagneticWeberBar | str
    rho_star      : float
    level_label   : str or None -- if set, only that level is considered
    alpha         : float or None -- used for SR condition check
    a_star        : float or None -- used for SR condition check
    t_peak_max_yr : float -- signals peaking after this [yr] are excluded

    Returns
    -------
    d_max_kpc : float or nan
    """
    if level_label is not None:
        levels = [lev for lev in levels if lev['label'] == level_label]
        if not levels:
            return np.nan

    best = np.nan
    for lev in levels:

        # ── Superradiance condition ───────────────────────────────────────────
        if alpha is not None and a_star is not None:
            m = _parse_m_from_label(lev['label'])
            if m is not None and not _is_superradiant(alpha, a_star, m):
                continue

        # ── Cosmological time cutoff ──────────────────────────────────────────
        if lev['t_peak_yr'] > t_peak_max_yr:
            continue

        d = compute_d_max_from_peak(
            lev['peak_strain'],
            lev['frequency_hz'],
            lev['fwhm_yr'],
            det,
            rho_star,
        )
        if np.isfinite(d) and (not np.isfinite(best) or d > best):
            best = d
    return best


# ═════════════════════════════════════════════════════════════════════════════
# Main reach sweep over all alpha points and detectors
# ═════════════════════════════════════════════════════════════════════════════

def run_alpha_reach_sweep(sweep_data, rho_star=1.0, include_ligo=True,
                          level_label=None):
    """
    Compute d_max(alpha) for every detector.

    Parameters
    ----------
    sweep_data   : list -- output of load_all_sweep_files()
    rho_star     : float -- SNR threshold
    include_ligo : bool  -- include IFO detectors alongside MWB
    level_label  : str or None -- restrict to a single SR level

    Returns
    -------
    alphas : np.ndarray -- sorted alpha values
    reach  : dict -- {detector_name: np.ndarray of d_max_kpc}
    """
    alphas = np.array([pt['alpha'] for pt in sweep_data])

    detectors = []
    for det in MWB_DETECTORS:
        detectors.append((det.name, det))
    if include_ligo:
        for key, ifo in IFO_DETECTORS.items():
            detectors.append((ifo.name, key))

    reach = {name: np.full(len(alphas), np.nan) for name, _ in detectors}

    print(f"{'alpha':>10}  " + "  ".join(f"{name:>14}" for name, _ in detectors))
    print("-" * (12 + 16 * len(detectors)))

    for i, pt in enumerate(sweep_data):
        alpha  = pt['alpha']
        a_star = pt.get('a_star', None)
        levels = pt['levels']
        row    = f"{alpha:>10.5g}  "
        for det_name, det in detectors:
            d = best_d_max_for_alpha(
                levels, det, rho_star, level_label,
                alpha=alpha, a_star=a_star,
            )
            reach[det_name][i] = d
            tag = f"{d:.2e}" if np.isfinite(d) else "     ---"
            row += f"{tag:>14}  "
        print(row + "kpc")

    print()
    return alphas, reach


# ═════════════════════════════════════════════════════════════════════════════
# Merger rate reach for a fixed BH mass  (horizontal line on the plot)
# ═════════════════════════════════════════════════════════════════════════════

def _event_axis_transforms(reference_kpc):
    """Distance and event-count axes for one event per year at reference_kpc."""
    reference_volume = effective_volume_kpc3(reference_kpc)

    def distance_to_count(distance):
        data = np.ma.asarray(distance, dtype=float)
        valid = np.where(data.filled(np.nan) >= 0., data.filled(np.nan), np.nan)
        values = effective_volume_kpc3(valid) / reference_volume
        return np.ma.array(values, mask=np.ma.getmaskarray(data)) if np.ma.isMaskedArray(distance) else values

    def count_to_distance(count):
        data = np.ma.asarray(count, dtype=float)
        valid = np.where(data.filled(np.nan) >= 0., data.filled(np.nan), np.nan)
        uniform_radius = np.cbrt(3. * reference_volume / (4. * np.pi)) * np.cbrt(valid)
        values = homogeneous_radius_to_galactic_kpc(uniform_radius)
        return np.ma.array(values, mask=np.ma.getmaskarray(data)) if np.ma.isMaskedArray(count) else values

    return distance_to_count, count_to_distance


def compute_merger_reach_fixed_mass(
    M_BH_solar,
    a_star_threshold=0.6,
    spin_model='matched',
    mass_sigma=0.5,
    fpbh=1.0,
    t_over_t0=1.0,
    rate_grid_points=90,
):
    """
    Compute the 1-event/year PBH merger reach for a fixed post-merger mass.

    Returns two scalar distances (with and without a spin cut), which
    become horizontal lines on the alpha plot.
    """
    component_mass = 0.5 * M_BH_solar
    m_min = component_mass * np.exp(-5.0 * mass_sigma)
    m_max = component_mass * np.exp(+5.0 * mass_sigma)

    reach_spin = np.nan
    reach_all  = np.nan

    try:
        rate_spin = total_rate_above_spin_threshold(
            m_min=m_min, m_max=m_max, n_points=rate_grid_points,
            m_c=component_mass, sigma=mass_sigma,
            a_star_threshold=a_star_threshold, spin_model=spin_model,
            fpbh=fpbh, t_over_t0=t_over_t0, volume_unit='kpc',
        )
        reach_spin = _rate_density_to_distance_kpc(rate_spin)
        print(f"  Merger reach (a* >= {a_star_threshold}):  {reach_spin:.3e} kpc")
    except Exception as exc:
        print(f"  [WARN] Merger reach (spin cut) failed: {exc}")

    try:
        rate_all_gpc = integrate_rate_over_square_grid(
            m_min=m_min, m_max=m_max, n_points=rate_grid_points,
            m_c=component_mass, sigma=mass_sigma,
            fpbh=fpbh, t_over_t0=t_over_t0, nu_threshold=None,
        )
        rate_all_kpc = convert_rate_volume_unit(rate_all_gpc,
                                                from_unit='gpc',
                                                to_unit='kpc')
        reach_all = _rate_density_to_distance_kpc(rate_all_kpc)
        print(f"  Merger reach (no spin cut):        {reach_all:.3e} kpc")
    except Exception as exc:
        print(f"  [WARN] Merger reach (all mergers) failed: {exc}")

    return reach_spin, reach_all


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

_DET_STYLE = {
    'MWB-EFR'   : {'color': 'steelblue', 'ls': '-'},
    'MWB-DMR': {'color': 'teal',       'ls': '-'},
    'LIGO HF'    : {'color': 'black',      'ls': '-'},
}


def _parse_transition_ns(level_label):
    """
    Extract (n_upper, n_lower) from a transition label like '|644⟩→|544⟩'.

    Returns (n_upper, n_lower) as ints, or (None, None) if the label is not
    a transition (i.e. does not contain '→').
    """
    if level_label is None or '\u2192' not in level_label:
        return None, None
    parts = level_label.split('\u2192')          # split on '→'
    match_u = re.search(r'\|(\d)', parts[0])
    match_l = re.search(r'\|(\d)', parts[1])
    if match_u and match_l:
        return int(match_u.group(1)), int(match_l.group(1))
    return None, None


def _parse_transition_ns(level_label):
    """
    Extract (n_upper, n_lower) from a transition label like '|644⟩→|544⟩'.

    Returns (n_upper, n_lower) as ints, or (None, None) if the label is not
    a transition (i.e. does not contain '→').
    """
    if level_label is None or '\u2192' not in level_label:
        return None, None
    parts = level_label.split('\u2192')          # split on '→'
    match_u = re.search(r'\|(\d)', parts[0])
    match_l = re.search(r'\|(\d)', parts[1])
    if match_u and match_l:
        return int(match_u.group(1)), int(match_l.group(1))
    return None, None


def _nice_top_ticks(f_lo, f_hi, max_ticks=6):
    """
    Return an array of 'nice' tick values that span [f_lo, f_hi] evenly.

    For ranges spanning more than one decade (typical of the cubic
    transition f_GW ∝ μ³ mapping) logarithmic ticks at 1/2/5 × 10^n are
    used; they distribute evenly over a nonlinear secondary axis.

    For sub-decade ranges plain linear ticks are used instead.
    """
    if not (np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo < f_hi):
        return np.array([])

    log_range = np.log10(f_hi) - np.log10(max(f_lo, 1e-30))

    if log_range > 1.0:
        # Logarithmic: 1/2/5 × 10^n multiples inside [f_lo, f_hi]
        d_lo = int(np.floor(np.log10(max(f_lo, 1e-30))))
        d_hi = int(np.ceil(np.log10(f_hi)))
        cands = []
        for d in range(d_lo, d_hi + 1):
            for mult in [1, 2, 5]:
                v = mult * 10.0**d
                if f_lo <= v <= f_hi:
                    cands.append(v)
        return np.array(cands)
    else:
        # Linear: round step covering [f_lo, f_hi] in <= max_ticks steps
        span     = f_hi - f_lo
        step_raw = span / (max_ticks - 1)
        mag      = 10.0 ** np.floor(np.log10(step_raw))
        step     = mag  # will be overwritten below
        for nice in [1, 2, 2.5, 5, 10]:
            step = nice * mag
            if span / step <= max_ticks:
                break
        start = np.ceil(f_lo / step) * step
        ticks = np.arange(start, f_hi + 0.5 * step, step)
        return ticks[ticks <= f_hi * 1.001]


def plot_alpha_reach(
    alphas, reach, M_BH_solar, process_label,
    sweep_data=None,
    level_label=None,
    a_star=None,
    bottom_axis='mu',
    show_merger_reach=True,
    merger_spin_threshold=0.6,
    merger_spin_model='matched',
    merger_mass_sigma=0.5,
    merger_fpbh=1.0,
    merger_t_over_t0=1.0,
    merger_rate_grid_points=90,
    xlim=None,
    ylim=None,
    savepath=None,
):
    """
    Plot d_max as a joined scatter plot (log y).

    bottom_axis : 'mu' or 'alpha'
        'mu'    — bottom axis is mu_a [eV],  top axis is f_GW [Hz]  (default)
        'alpha' — bottom axis is alpha,      top axis is f_GW [Hz]

    Top-axis conversion is process-aware:
        Annihilation  → f_GW = 2 mu_a eV / h               (linear in mu_a)
        Transition    → f_GW = mu_a^3 r_g^2 C_nl eV / h    (cubic  in mu_a)
    where C_nl = 1/2 * (1/n_lower^2 - 1/n_upper^2).

    Ticks on the top axis are set explicitly via _nice_top_ticks() so that
    they cover the full visible frequency range regardless of the nonlinearity
    of the conversion.

    Y-limits are set automatically. Legend shows detector names only.
    All other annotations are drawn directly on the plot.
    """
    from matplotlib.transforms import blended_transform_factory

    if bottom_axis not in ('mu', 'alpha'):
        raise ValueError(f"bottom_axis must be 'mu' or 'alpha', got {bottom_axis!r}")

    plt.rcParams.update({
        "text.usetex"        : True,
        "font.family"        : "serif",
        "font.serif"         : ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}",
    })

    fig, ax = plt.subplots(figsize=(4, 3.5))
    fig.subplots_adjust(top=0.88)

    # ── Coordinate conversion ─────────────────────────────────────────────────
    r_g_m      = _G_SI * M_BH_solar * _M_SUN_KG / _C_SI**2   # [m]
    r_g_eV_inv = r_g_m / _HBAR_C_EV_M                         # [eV^-1]
    mu_a       = alphas / r_g_eV_inv                           # [eV]

    if bottom_axis == 'mu':
        x_data = mu_a
        _to_x  = lambda mu: mu               # mu_a -> mu_a (identity)
        _to_mu = lambda x:  x                # mu_a <- mu_a (identity)
    else:
        x_data = alphas
        _to_x  = lambda mu: mu * r_g_eV_inv  # mu_a -> alpha
        _to_mu = lambda x:  x / r_g_eV_inv  # mu_a <- alpha

    # ── Process-aware f_GW <-> axis-coordinate functions ─────────────────────
    # Detect whether this is a transition from the level label.
    n_upper, n_lower = _parse_transition_ns(level_label)
    is_transition = (n_upper is not None and n_lower is not None)

    if is_transition:
        # C_nl = 1/2 * (1/n_lower^2 - 1/n_upper^2)
        _C_nl = 0.5 * (1.0 / n_lower**2 - 1.0 / n_upper**2)
        print(f"  Transition {n_upper} -> {n_lower}: C_nl = {_C_nl:.6f}")

        # f_GW(mu_a) = mu_a^3 * r_g_eV_inv^2 * C_nl * EV/h    (cubic in mu_a)
        # f_GW(alpha) = alpha^3 * C_nl * EV / (h * r_g_eV_inv) (cubic in alpha)
        if bottom_axis == 'mu':
            _k_fwd = _C_nl * r_g_eV_inv**2 * _EV_TO_J / _H_PLANCK
            _k_inv = _H_PLANCK / (_EV_TO_J * _C_nl * r_g_eV_inv**2)
            _fgw_from_x = lambda x: np.asarray(x, dtype=float)**3 * _k_fwd
            _x_from_fgw = lambda f: (_k_inv * np.asarray(f, dtype=float))**(1.0 / 3.0)
        else:
            _k_fwd = _C_nl * _EV_TO_J / (_H_PLANCK * r_g_eV_inv)
            _k_inv = _H_PLANCK * r_g_eV_inv / (_EV_TO_J * _C_nl)
            _fgw_from_x = lambda x: np.asarray(x, dtype=float)**3 * _k_fwd
            _x_from_fgw = lambda f: (_k_inv * np.asarray(f, dtype=float))**(1.0 / 3.0)

        # Inverse used for detector-line positioning: f_max -> mu_a
        _mu_from_fgw = lambda f: (
            _H_PLANCK * np.asarray(f, dtype=float)
            / (_EV_TO_J * _C_nl * r_g_eV_inv**2)
        ) ** (1.0 / 3.0)

    else:
        # Annihilation: f_GW = 2 mu_a eV / h  (linear)
        if bottom_axis == 'mu':
            _fgw_from_x = lambda x: np.asarray(x, dtype=float) * _MU_TO_FGW
            _x_from_fgw = lambda f: np.asarray(f, dtype=float) / _MU_TO_FGW
        else:
            _fgw_from_x = lambda x: np.asarray(x, dtype=float) / r_g_eV_inv * _MU_TO_FGW
            _x_from_fgw = lambda f: np.asarray(f, dtype=float) / _MU_TO_FGW * r_g_eV_inv

        _mu_from_fgw = lambda f: np.asarray(f, dtype=float) / _MU_TO_FGW

    # ── Collect all finite d_max values for auto y-limits ─────────────────────
    all_d_finite = np.concatenate([
        d[np.isfinite(d) & (d > 0)] for d in reach.values()
    ])
    max_d = float(all_d_finite.max()) if len(all_d_finite) > 0 else np.nan
    min_d = float(all_d_finite.min()) if len(all_d_finite) > 0 else np.nan

    # ── Joined scatter detector reach curves ──────────────────────────────────
    for det_name, d_arr in reach.items():
        style = _DET_STYLE.get(det_name, {'color': 'gray', 'ls': '-'})
        mask  = np.isfinite(d_arr) & (d_arr > 0)
        if not mask.any():
            print(f"  [INFO] {det_name}: no finite d_max values to plot.")
            continue
        ax.semilogy(x_data[mask], d_arr[mask],
                    color=style['color'],
                    ls=style['ls'],
                    linewidth=1.5,
                    marker='.',
                    markersize=6,
                    label=det_name)

    if bottom_axis == 'mu':
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda val, _: f'{val * 1e6:g}')
        )
        
        

    # ── PBH merger reach: brown lines, shading above, direct text label ───────
    event_rate_d = np.nan
    if show_merger_reach:
        print("Computing PBH merger reach for fixed mass...")
        reach_spin, reach_all = compute_merger_reach_fixed_mass(
            M_BH_solar,
            a_star_threshold=merger_spin_threshold,
            spin_model=merger_spin_model,
            mass_sigma=merger_mass_sigma,
            fpbh=merger_fpbh,
            t_over_t0=merger_t_over_t0,
            rate_grid_points=merger_rate_grid_points,
        )
        if np.isfinite(reach_spin):
            ax.axhline(reach_spin, color='saddlebrown',
                       linewidth=1.5, linestyle='-')
            event_rate_d = reach_spin
        if np.isfinite(reach_all):
            ax.axhline(reach_all, color='saddlebrown',
                       linewidth=1.0, linestyle=':')
            if not np.isfinite(event_rate_d):
                event_rate_d = reach_all

        # ── Physical scale reference lines ───────────────────────────────────────────
        _scale_lines = [
            (1e-7, r'$\sim\!20\,\mathrm{AU}$'),
            (1e-3, r'$1\,\mathrm{pc}$'),
        ]
        for _d_ref, _lbl in _scale_lines:
            ax.axhline(_d_ref, color='dimgray', linewidth=0.8, linestyle=':', alpha=0.7)
            ax.text(0.8, _d_ref, _lbl,
                    transform=blended_transform_factory(ax.transAxes, ax.transData),
                    fontsize=10, color='dimgray',
                    ha='center', va='bottom')

    # ── Set x-limits (needed before shading and tick computation) ─────────────
    mu_tpeak_boundary = np.nan
    if sweep_data is not None and level_label is not None:
        for pt in sweep_data:
            levels_here = [lev for lev in pt['levels']
                           if lev['label'] == level_label]
            if not levels_here:
                continue
            if levels_here[0]['t_peak_yr'] > T_PEAK_MAX_YR:
                mu_tpeak_boundary = pt['alpha'] / r_g_eV_inv

    x_tpeak_boundary = _to_x(mu_tpeak_boundary) if np.isfinite(mu_tpeak_boundary) else np.nan

    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        all_x = [x_data[np.isfinite(d) & (d > 0)] for d in reach.values()]
        all_x = np.concatenate([m for m in all_x if len(m) > 0])
        if len(all_x) > 0:
            span     = all_x.max() - all_x.min()
            left_pad = 0.20 * span if np.isfinite(x_tpeak_boundary) else 0.05 * span
            ax.set_xlim(max(0.0, all_x.min() - left_pad),
                        all_x.max() + 0.1 * span)

    # ── Set y-limits ──────────────────────────────────────────────────────────
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        candidates = [v for v in [max_d, event_rate_d] if np.isfinite(v)]
        if candidates:
            y_top_ref = max(candidates)
            y_max     = 10.0 * y_top_ref * 2.0
            y_min     = min_d / 5.0 if np.isfinite(min_d) else y_max / 1e6
            ax.set_ylim(y_min, y_max)

    # ── Brown shading above merger line with text ─────────────────────────────
    if np.isfinite(event_rate_d):
        ax.axhspan(event_rate_d, ax.get_ylim()[1] * 10,
                   color='burlywood', alpha=0.25, zorder=0)
        trans_xd = blended_transform_factory(ax.transData, ax.transAxes)
        x_mid    = (ax.get_xlim()[0] + ax.get_xlim()[1]) / 2.0
        ax.text(x_mid, 0.98,
                r'Event Rate $> 1\,\mathrm{yr}^{-1}$',
                transform=trans_xd,
                fontsize=8, color='saddlebrown',
                ha='center', va='top')

    # ── Right-hand axis: events per year ──────────────────────────────────────
    # For this mass, the spin-selected cosmological rate is 1 / V_eff(R_1yr).
    if np.isfinite(event_rate_d) and event_rate_d > 0:
        _d_to_Nyr, _Nyr_to_d = _event_axis_transforms(event_rate_d)
        ax_right = ax.secondary_yaxis('right', functions=(_d_to_Nyr, _Nyr_to_d))
        ax_right.set_ylabel(r'Events per year $[\mathrm{yr}^{-1}]$', fontsize=13)

        # Place explicit log-spaced ticks that cover the visible y-range.
        y_lo, y_hi = ax.get_ylim()
        N_lo = _d_to_Nyr(y_lo)
        N_hi = _d_to_Nyr(y_hi)
        if np.isfinite(N_lo) and np.isfinite(N_hi) and N_lo > 0 and N_hi > 0:
            exp_lo = int(np.floor(np.log10(N_lo)))
            exp_hi = int(np.ceil (np.log10(N_hi)))
            cands  = []
            for e in range(exp_lo, exp_hi + 1, 4):
                for m in [1]:
                    v = m * 10.0**e
                    if N_lo <= v <= N_hi:
                        cands.append(v)
            if len(cands) >= 2:
                ax_right.set_yticks(cands)

                def _fmt_N(v):
                    exp = int(np.floor(np.log10(max(v, 1e-300))))
                    man = v / 10.0**exp
                    if np.isclose(man, 1.0):
                        return rf'$10^{{{exp}}}$'
                    return rf'${man:g}{{\times}}10^{{{exp}}}$'

                ax_right.set_yticklabels([_fmt_N(v) for v in cands])
        ax_right.yaxis.set_tick_params(labelsize=9)

    # ── Axis labels ───────────────────────────────────────────────────────────
    if bottom_axis == 'mu':
        _mu_unit_label = r'\mathrm{\mu eV}'# if is_transition else r'\mathrm{eV}'
        ax.set_xlabel(rf'$\mu_a\ [{_mu_unit_label}]$', fontsize=13)
    else:
        ax.set_xlabel(r'$\alpha$', fontsize=13)
    ax.set_ylabel(r'$d_{\rm max}\ [\mathrm{kpc}]$', fontsize=13)

    # ── Top axis: f_GW with explicit, evenly-distributed ticks ───────────────
    # Create secondary axis with the process-aware (forward, inverse) pair.
    ax_top = ax.secondary_xaxis('top', functions=(_fgw_from_x, _x_from_fgw))
    _f_unit_label = r'\mathrm{MHz}' if is_transition else r'\mathrm{GHz}'
    ax_top.set_xlabel(rf'$f_{{\rm GW}}\ [{_f_unit_label}]$', fontsize=13, labelpad=6)

    # Compute the f_GW range corresponding to the current x-limits, then
    # place ticks explicitly.  This is essential for the cubic transition
    # mapping: auto-ticking is linear in Hz and so crowds all ticks into the
    # right half of the plot (high frequencies), leaving the lower-frequency
    # left side completely unlabelled.  _nice_top_ticks() uses log-spacing
    # when the range exceeds one decade so ticks land evenly across the plot.
    x_lo_ax, x_hi_ax = ax.get_xlim()
    _x_pos = x_data[np.isfinite(x_data) & (x_data > 0)]
    _x_tick_lo = float(_x_pos.min()) if len(_x_pos) > 0 else x_lo_ax
    _x_tick_hi = float(_x_pos.max()) if len(_x_pos) > 0 else x_hi_ax
    f_lo_top = float(np.atleast_1d(_fgw_from_x(np.array([_x_tick_lo])))[0])
    f_hi_top = float(np.atleast_1d(_fgw_from_x(np.array([_x_tick_hi])))[0])
    top_ticks = _nice_top_ticks(f_lo_top, f_hi_top, max_ticks=6)
    if len(top_ticks) >= 2:
        _f_scale = 1e6 if is_transition else 1e9
        ax_top.set_xticks(top_ticks)
        ax_top.set_xticklabels([f'{v / _f_scale:g}' for v in top_ticks])

    # Blended transform for vertical text annotations (data-x, axes-y)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    x_lo, x_hi = ax.get_xlim()

    # ── Vertical line 1: max sensitive frequency per detector ─────────────────
    # Use the process-aware inverse to convert f_max -> mu_a -> x_bottom.
    all_detectors = [(det.name, det) for det in MWB_DETECTORS]
    all_detectors += [(ifo.name, key) for key, ifo in IFO_DETECTORS.items()]
    print("  Finding detector maximum frequencies...")
    for det_name, det in all_detectors:
        style = _DET_STYLE.get(det_name, {'color': 'gray', 'ls': '-'})
        f_max = _detector_max_freq_hz(det)
        if not np.isfinite(f_max):
            continue
        mu_max = float(_mu_from_fgw(f_max))
        x_max  = _to_x(mu_max)
        ax.axvline(x_max, color=style['color'],
                   linewidth=1.2, linestyle=':', alpha=0.8)
        print(f"    {det_name}: f_max = {f_max:.3e} Hz  ->  x_max = {x_max:.3e}")

    # ── Vertical line 2: superradiance boundary ───────────────────────────────
    if level_label is not None and a_star is not None:
        m = _parse_m_from_label(level_label)
        if m is not None and a_star > 0:
            alpha_sr = (m * a_star
                        / (2.0 * (1.0 + np.sqrt(max(0.0, 1.0 - a_star**2)))))
            mu_sr = alpha_sr / r_g_eV_inv
            x_sr  = _to_x(mu_sr)
            ax.axvline(x_sr, color='darkorange',
                       linewidth=1.5, linestyle='--')
            ax.text(x_sr * 1.03 if bottom_axis == 'mu' else x_sr + 0.01 * (x_hi - x_lo),
                    0.20, 'Superradiant Boundary',
                    transform=trans,
                    fontsize=10, color='darkorange',
                    rotation=270, va='center', ha='right',
                    rotation_mode='anchor')
            print(f"  SR boundary: alpha_SR = {alpha_sr:.4f}  ->  x_SR = {x_sr:.3e}")

    # ── Vertical line 3: cosmological t_peak cutoff ───────────────────────────
    if np.isfinite(x_tpeak_boundary):
        ax.axvspan(x_lo, x_tpeak_boundary,
                   color='red', alpha=0.12, zorder=0)
        ax.axvline(x_tpeak_boundary, color='red',
                   linewidth=1.5, linestyle='-')

        if x_lo < x_tpeak_boundary < x_hi:
            exp       = int(np.log10(T_PEAK_MAX_YR))
            label_txt = (rf'Cosmological Cutoff '
                         rf'$t > 10^{{{exp}}}\,\mathrm{{yr}}$')
            x_text = (x_lo + x_tpeak_boundary) / 2.0
            ax.text(x_text+0.1e-5, 0.50, label_txt,
                    transform=trans,
                    fontsize=10, color='darkred',
                    rotation=270, va='center', ha='center',
                    rotation_mode='anchor')
        print(f"  t_peak boundary: x = {x_tpeak_boundary:.3e}")

    # ── Legend (detector names only) and grid ─────────────────────────────────
    ax.legend(fontsize=9, loc=(0.2, 0.6), frameon=False)
    ax.grid(True, which='major', alpha=0.25, linestyle='--')
    ax.grid(True, which='minor', alpha=0.10, linestyle=':', axis='y')

    plt.tight_layout()

    if savepath is not None:
        save_dir = Path(savepath).parent
        if str(save_dir) not in ('', '.'):
            save_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f'[saved] {savepath}')

    plt.show()
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# Level shorthand resolver
# ═════════════════════════════════════════════════════════════════════════════

# Spectroscopic letter → azimuthal quantum number l
_SPEC_TO_L = {
    's': 0, 'p': 1, 'd': 2, 'f': 3, 'g': 4,
    'h': 5, 'i': 6, 'k': 7, 'l': 8, 'm': 9,
}


def resolve_level(shorthand):
    """
    Convert a human-readable spectroscopic shorthand into the process type
    and the full label string used in the .dat files.

    All superradiant modes have m = l, so only n and the spectroscopic
    letter are needed to fully specify a level.

    Parameters
    ----------
    shorthand : str
        One or two space-separated tokens of the form '<n><letter>'.
        One token  → annihilation.   e.g. '2p'      → |211⟩
        Two tokens → transition, excited state first.
                     e.g. '6g 5g'   → |644⟩→|544⟩

    Returns
    -------
    process : str   -- 'annihilation' or 'transitions'
    label   : str   -- full label matching the .dat file column

    Examples
    --------
    >>> resolve_level('2p')
    ('annihilation', '|211⟩')

    >>> resolve_level('3d')
    ('annihilation', '|322⟩')

    >>> resolve_level('6g 5g')
    ('transitions', '|644⟩→|544⟩')

    >>> resolve_level('4f 3d')
    ('transitions', '|433⟩→|322⟩')

    Raises
    ------
    ValueError for unrecognised tokens or more than two states.
    """
    def _parse_one(token):
        token = token.strip().lower()
        if len(token) < 2:
            raise ValueError(f"Cannot parse level token {token!r}: expected e.g. '2p'")
        n_str, letter = token[:-1], token[-1]
        if letter not in _SPEC_TO_L:
            raise ValueError(
                f"Unknown spectroscopic letter {letter!r}. "
                f"Known: {', '.join(sorted(_SPEC_TO_L))}"
            )
        try:
            n = int(n_str)
        except ValueError:
            raise ValueError(f"Cannot parse principal quantum number from {token!r}")
        l = _SPEC_TO_L[letter]
        m = l          # superradiant modes always have m = l
        return f'|{n}{l}{m}\u27e9'   # e.g. '|211⟩'

    tokens = shorthand.strip().split()
    if len(tokens) == 1:
        return 'annihilation', _parse_one(tokens[0])
    elif len(tokens) == 2:
        label = _parse_one(tokens[0]) + '\u2192' + _parse_one(tokens[1])
        return 'transitions', label
    else:
        raise ValueError(
            f"resolve_level expects 1 or 2 tokens, got {len(tokens)}: {shorthand!r}"
        )


# ═════════════════════════════════════════════════════════════════════════════
# Main -- edit ONLY this block
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # ── Fixed physical parameters ─────────────────────────────────────────────
    M_BH_SOLAR = 1e-11           # BH mass [solar masses] -- fixed across the sweep

    # ── Level selection ───────────────────────────────────────────────────────
    # Use spectroscopic shorthand: '<n><letter>' for annihilation,
    # '<n><letter> <n><letter>' for a transition (excited state first).
    # Set to None to plot the envelope over all levels of both processes.
    #
    # Examples:
    #   LEVEL_SHORTHAND = '2p'       →  annihilation  |211⟩
    #   LEVEL_SHORTHAND = '3d'       →  annihilation  |322⟩
    #   LEVEL_SHORTHAND = '6g 5g'    →  transitions   |644⟩→|544⟩
    #   LEVEL_SHORTHAND = '4f 3d'    →  transitions   |433⟩→|322⟩
    LEVEL_SHORTHAND = '3d'

    if LEVEL_SHORTHAND is not None:
        PROCESS, LEVEL = resolve_level(LEVEL_SHORTHAND)
        print(f"Resolved '{LEVEL_SHORTHAND}'  →  process='{PROCESS}'  label='{LEVEL}'")
    else:
        PROCESS = 'annihilation'   # fallback when plotting all levels
        LEVEL   = None
    # ── Data directory (output of run_alpha_sweep in superradiance_simulation.py)
    DATA_DIR = 'Sem 2/8. Numerical Simulations/Data/alpha_sweep'

    # ── Detection threshold ───────────────────────────────────────────────────
    RHO_STAR = 1.0              # SNR threshold rho*

    # ── Merger rate parameters ────────────────────────────────────────────────
    SHOW_MERGER_REACH       = True
    MERGER_SPIN_THRESHOLD   = 0.6
    MERGER_MASS_SIGMA       = 0.5
    MERGER_FPBH             = 0.1
    MERGER_T_OVER_T0        = 1.0
    MERGER_RATE_GRID_POINTS = 90

    # ── Plot parameters ───────────────────────────────────────────────────────
    SAVEDIR     = 'Sem 2/8. Numerical Simulations/Plots'
    SAVEPATH    = f'{SAVEDIR}/reach_vs_alpha_{PROCESS}.pdf'
    XLIM        = None# (25e-6, 115e-6)     # e.g. (0.001, 1.5); set None for auto
    YLIM        = None# (1e-15, 1e0)     # e.g. (1e-3, 1e6);  set None for auto
    BOTTOM_AXIS = 'mu'     # 'mu' for mu_a [eV] or 'alpha' for alpha

    level_str = f' -- level {LEVEL}' if LEVEL is not None else ' (all levels)'
    process_label = (
        rf'Axion cloud annihilation{level_str}'
        if PROCESS == 'annihilation'
        else rf'Axion cloud transitions{level_str}'
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    print("=" * 65)
    print(f"Alpha reach sweep  --  {PROCESS}  --  M_BH = {M_BH_SOLAR} M_sun")
    print("=" * 65)
    print(f"\nLoading alpha-sweep data from '{DATA_DIR}'...")
    sweep_data = load_all_sweep_files(DATA_DIR, process=PROCESS,
                                      mass_filter=M_BH_SOLAR)

    # ── Compute reach for all detectors ───────────────────────────────────────
    print("Computing d_max(alpha) for all detectors...\n")
    alphas, reach = run_alpha_reach_sweep(
        sweep_data, rho_star=RHO_STAR, include_ligo=True,
        level_label=LEVEL,
    )

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("Plotting...")
    plot_alpha_reach(
        alphas, reach, M_BH_SOLAR, process_label,
        sweep_data              = sweep_data,
        level_label             = LEVEL,
        a_star                  = sweep_data[0]['a_star'] if sweep_data else None,
        bottom_axis             = BOTTOM_AXIS,
        show_merger_reach       = SHOW_MERGER_REACH,
        merger_spin_threshold   = MERGER_SPIN_THRESHOLD,
        merger_spin_model       = 'matched',
        merger_mass_sigma       = MERGER_MASS_SIGMA,
        merger_fpbh             = MERGER_FPBH,
        merger_t_over_t0        = MERGER_T_OVER_T0,
        merger_rate_grid_points = MERGER_RATE_GRID_POINTS,
        xlim     = XLIM,
        ylim     = YLIM,
        savepath = SAVEPATH,
    )