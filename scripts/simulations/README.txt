Python superradiance simulations
================================

From the checkout root, install the project in an isolated environment.

  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install -e .

On Windows, create the environment with "py -m venv .venv" and activate
it with ".venv\Scripts\Activate.ps1" in PowerShell. Commands below use
the checkout root as their starting directory.

The self-interacting model and the original fixed-epsilon, free-field
reference are separate modules under src/pbh_sr/evolution/. The reference
can be imported as pbh_sr.evolution.superradiance_simulation. Keep the
signed-absorption option of the main model enabled for a free field with
horizon absorption. Set --fa inf to disable the axion self-interactions.

The following example integrates the cloud and saves its population archive,
run settings, peak tables and PNG/PDF figures. It uses local rate tables
and Matplotlib's built-in math rendering.

  python scripts/simulations/self_interacting_superradiance.py --mass-solar 1e-6 --alpha 0.1 --spin 0.69 --max-n 3 --fa 1e16 --solver BDF --end-years 1e-4

The command prints the path to its evolution archive in
runs/fixed_fa_1e16GeV/M_1e-6Msun/. Supply --outdir to choose a different
output root. Use --show to open the figures interactively. For the longer
default run or the full list of options:

  python scripts/simulations/self_interacting_superradiance.py
  python scripts/simulations/self_interacting_superradiance.py --help

The defaults are alpha0=0.1, spin0=0.69, max_n=3, fa=1e16 GeV and ONE AXION
per level at the chosen --mass-solar (default 22.2 solar masses). The code
computes epsilon_seed=1/(M_BH_solar*M_SUN_PLANCK)^2 before integrating. Distance
defaults to 1 kpc. --initial-axions sets a different physical count per level.
--seed explicitly selects a dimensionless epsilon for controlled comparisons;
it is mutually exclusive with --initial-axions. The default plot window ends at 1e7 years and starts at 1e-3 years or
earlier when cloud growth/spin-down would otherwise be hidden. Integration
always begins at t=0; the plotting limit never changes the initial conditions. --mass-solar, --start-years,
--end-years and --distance-kpc change these choices. --tau-end overrides the
physical endpoint for a dimensionless experiment.

Comparison runs and plots
-------------------------
For the n=8 native sweeps and the 1 kpc annihilation and transition comparison
runs, see native/README.md.

From the repository root, generate and plot a short four-coupling comparison
with the three base n<=3 levels and the 544 closure state:

  python scripts/simulations/run_self_interaction_comparison.py --end-years 1e-4
  python scripts/simulations/plot_self_interaction_comparison.py --target-years 1e-4
  python scripts/simulations/plot_annihilation_strain_comparison.py --target-years 1e-4

The n=8 equivalents are run_n8_self_interaction_comparison.py and
plot_n8_occupation_comparison.py. For custom alpha, mass, spin or end time,
pass matching selectors to the simulation and the plotter. Each simulation
command accepts --help.

To exercise the QCD mass-to-decay-constant relation with all 32 evolved states:

  python scripts/simulations/qcd_alpha_scan_n8.py --alpha 0.1 --mass-solar 1e-6 --end-years 1e-12 --tag example
  python scripts/simulations/plot_qcd_alpha_scan.py --alpha 0.1 --mass-solar 1e-6 --tag example

This very short QCD example checks setup and archive/figure generation.
Choose an end time appropriate for the physical signal in a production run.

To test the rate tables, physical normalisation and free-field reference, run

  python -m unittest discover -v -s tests/evolution

See scripts/simulations/METHODS.txt for the optional forced-field diagnostics.
The n=8 partial exporter and continuation scripts operate on saved runs. Only
resume a trusted checkpoint from the same simulation source and parameters.
Older population archives remain available for analysis even if a changed
source hash prevents restarting a previous integration.

Data and model
--------------
rates_data/self_interactions/rates contains 2,934 original .dat files copied from Axion_SR/Rates.zip.
rates_data/self_interactions/channels_nmax_2.json through channels_nmax_8.json select the required
m=l channels. Optional depletion levels above the base cutoff are included
by default, using the same closure prescription as Axion_SR. For example,
max_n=6 evolves 18 levels and 500 scattering channels, including the extra
depletion levels. --no-truncation-levels restricts the basis to n<=max_n.
This is an m=l truncation, not a calculation of every positive-m level.

The source archive/repository and checksums are recorded in
rates_data/self_interactions/provenance.json. Each loaded .dat file is checked against its manifest.
Runtime reads these local files and does not need the zip or network.

The tables are gamma/mu at fa=M_pl=1.22e19 GeV, using occupations normalized
to instantaneous GM^2. For epsilon=N/(G M0^2), the coefficient is multiplied
by (M_pl/fa)^4 / q^4, q=M/M0. Horizon r_plus scaling uses the reference spin
0.95, and nonzero-m horizon factors are restored as in Axion_SR. These are
tabulated radial amplitudes at a reference spin, not a new radial solution
at every evolving spin. Alpha=alpha0*q follows the evolving mass.

By default, interpolation follows the upstream loader: power-law (log-log)
extrapolation below each positive-data grid and zero above its maximum.
Actual initial/accepted coverage departures produce a warning. Use
--rate-bounds strict to reject those departures. Strict mode does not reject
temporary Newton trial states; the accepted trajectory is checked.

Signed horizon absorption is enabled. --no-absorption restores the original
positive-growth-only SR prescription. The base SR growth formula is still
the analytic hydrogenic approximation with the fourth-order horizon margin. The log-population Jacobian includes
scattering derivatives. Numerical occupations are bounded below by 1e-150.

The default --transition-model multipole uses all nonzero hydrogenic mass
quadrupoles through n=8 plus 322 -> 211 (mass octupole and current quadrupole).
Both contributions to one spectral line enter a single rate. For n=8 this
gives 127 lines. With a lower max-n, transitions are enabled between any
included states with tabulated rates, including closure states within n=8.
See rates/gw/DERIVATION.md for assumptions and sources.

Available comparisons include --transition-model legacy (the original
same-l formulas), same-l (new coefficients on the same 56 pairs), quadrupole
(126 lines), paper (add 433 -> 322 to the default) and all-leading (extend
to all available odd-parity lines). For old saved files without a model
field the recorded evolution is interpreted as legacy. For comparisons
use distinct output directories, especially when resuming checkpoints.

Physical-mass runs use epsilon_1 = 1/(G M0^2), the dimensionless occupation
of one axion at the initial mass, independently of the number used to seed
the cloud. GW transitions and scattering into a bound state now use
epsilon_j + epsilon_1 for a daughter j in the forward process. This applies
to escape and m_out = 0 horizon scattering. Other horizon rates are signed
net coefficients, so their existing stimulated factors are retained. This
prescription represents a mean occupation source. It does not simulate
quantum fluctuations or introduce a one-particle floor.

Each GW line contributes -T epsilon_i (epsilon_j + epsilon_1) to the upper
state and the opposite flux to the lower state. A change of m carries signed angular
momentum away in gravitational waves. Transitions have no direct horizon
term. For a DimensionlessResults object, .transition_fluxes() returns the
energy and signed angular momentum carried by all these lines per unit
tau, in units of M0 and G M0^2 respectively. The old P_GW_total field
remains an annihilation proxy. The waveform convention is unchanged,
including h_tr^2 = 8 (G M0/r)^2 epsilon_i (epsilon_j + epsilon_1) T / (omega_tr/mu).
Only the rates and population evolution change in these comparisons.

Not included: SI 3->1 relativistic emission, occupation-dependent frequency
shifts, cloud self-gravity, accretion, or nonlinear bosenova collapse. A run
stops at the approximate bosenova occupation threshold and records this in
termination_reason; it must not be mistaken for a completed full-window run.
The real frequency uses E_nl = omega_nlm/mu = 1 - alpha^2/(2 n^2)
+ alpha^4 (15/(8 n^4) - 3/[n^3(l+1/2)]). It enters the horizon margin
m Omega_H - omega_nlm, the SR mass and spin exchange, the scattering energy
balance, annihilation frequencies and transition gaps. The radial fits retain
their original approximation. The new spectrum omits spin splitting and all
occupation-dependent shifts. It is a low-alpha expansion whose high-alpha
end should be interpreted with caution.

Pairs are stored in descending n order to keep the table index stable. A
negative transition coefficient means the physical direction is reversed
at that instant. The lower-energy level receives the Bose factor. Strain
uses the absolute rate and absolute gap and vanishes at exact degeneracy.
The 211 annihilation loss and strain use the leading Schwarzschild power
by default. The other annihilations retain the original angular kernels.
New names include _curv211. The archive fields curvature_211, spectrum_order
and one_axion_epsilon identify the model. A missing curvature_211 means the
old flat-space 211 rate. Replotting and QCD continuation retain that choice.

Use --flat-211 to compare the previous 211 rate at the same fourth-order
spectrum and Bose enhancement. In measure_signal_peaks, --historical selects
the earlier stimulated-only, Bohr-spectrum flat tables. Without either flag
the newest available sweep is selected. Rate bundles must match their runs.
Changing the loss law requires a fresh integration before measuring peaks.

Results and validation
----------------------
Data files sit directly in a coupling and initial PBH mass folder:
  runs/fixed_fa_1e16GeV/M_1e-6Msun/
  runs/fixed_fa_infGeV/M_1e-6Msun/  (free field)
  runs/QCD_axion/M_1e-6Msun/

Each filename starts with the initial alpha, the quartic decay scale in GeV,
and the initial PBH mass in solar masses. The remaining fields identify the
basis, initial spin and type of file. For example, a fixed-coupling comparison
writes alpha_0.1_fa_1e16GeV_M_1e-6Msun_n3_spin0.69_comparison_end1e15yr_evolution.npz.
In the QCD folder, fa in the filename is the quartic-matched code input.
The physical QCD decay constant is recorded separately as F_QCD_GeV in
the parameter JSON. Multiple alpha values share the same mass directory.

The default run root is runs/ in the checkout. Set MPHYS_RUNS_DIR to
change this for all commands, or use --outdir for a simulation and --results
for its plotter. Each keeps the same coupling and mass structure. Generate
the archives before running the plotting commands. The input data under
rates_data/self_interactions/ must remain available independently of runs/.
Peak times and widths use the saved log-time/adaptively refined samples;
new peak tables report the frequency at the measured strain peak.
Historical tables retain their original initial-frequency convention.
No coherent waveform phase is produced.

New dimensionless NPZ files use schema 4 and include seed mode/reference mass,
fa, the selected channel
labels, actual termination reason and four SI flux histories. si_fluxes rows
are [BH dq/dtau, BH dj/dtau, infinity d(E/M0)/dtau, infinity d(J/(G M0^2))/dtau].
A fixed-count (default one-axion) trajectory is bound to its initial mass:
changing that mass requires a new integration to retain one axion initially.
The converter rejects such mass changes. Physical-mass trajectories with a fixed
epsilon seed also depend on the mass through the one-particle source.
Only a run_dimensionless call with explicit epsilon_seed and no M_BH_solar
keeps the stimulated-only, scale-free limit and remains rescalable at fixed alpha0, spin, epsilon_seed and fa/M_pl; any imposed
axion mass/decay-constant relation must also be respected.

For fixed-epsilon free-field comparisons with the new physical source, use
--seed 1e-60 --fa inf --no-absorption --no-truncation-levels. Omit the
mass via the Python API for a mass-independent calculation.

Early-time plots and replotting
------------------------------
The automatic left edge is at least a decade before the first saved tenfold
occupation growth or 1e-3 spin change, and never later than 1e-3 yr. Small PBHs
can evolve substantially before 1e-3 yr. --start-years sets an explicit crop.
When the left edge is earlier than 1e-3 yr, an extra occupations_spin_early
PNG/PDF shows that early interval in detail.

To update plots without recomputing a trajectory:
  python scripts/simulations/self_interacting_superradiance.py --replot "runs/<coupling>/<mass>/<prefix>_evolution.npz"
This reads the saved mass and distance from the matching settings JSON. Optional --start-years and --end-years override the display.


Very long integration windows
-----------------------------
--end-years changes the actual integration endpoint, not only the plot limit.
For the 1e15-year extension, --solver BDF avoids the very small late-time steps
seen with Radau near the superradiant threshold. Radau remains the default.
The BDF option was checked against Radau on the two-level interacting benchmark.
Example: python scripts/simulations/self_interacting_superradiance.py --mass-solar 1e-6 --max-n 3 --fa 1e16 --end-years 1e15 --solver BDF


Annihilation-strain plot selection
---------------------------------
Every population-active level with a supported annihilation formula is shown,
using the same activity criterion and colours/styles as the occupation plot.
There is no cutoff relative to the strongest strain. Samples below one axion
are omitted from this classical-cloud plot, and gaps are not joined. The
selected levels and policy are recorded in run_settings.json. This display
change does not alter the stored populations, rates, strains or peak tables.


Integration steps versus saved/plot samples
------------------------------------------
Radau/BDF still integrate adaptively in tau=mu*t, with rtol=1e-9 and
atol=1e-12. During the initial growth window, actual integration steps are
capped at 0.25 of the fastest initial e-folding time by default. This ceiling
is removed after the initial window so that long-time tails remain efficient.

Saved output combines every accepted solver endpoint with 100 uniformly
spaced points per decade in positive time; t=0 is retained separately.
Continuous output is evaluated using the ODE solver polynomial, not a spline
fitted to an old NPZ file. Extra samples are inserted until changes in each
relevant population are <=0.1 dex and spin changes <=1e-3, with an additional
curvature check. Population excursions below seed/1e6 do not drive refinement.
This changes output sampling rather than forcing uniform integration steps.

--samples-per-decade 200 increases the regular log-time output density.
--max-log10-change 0.05 refines the output more strongly around changing levels.
--max-spin-change controls the spin refinement threshold.
--early-step-efolds controls the initial integration step ceiling.
--samples-per-decade 0 keeps accepted endpoints only. The Python API accepts
early_step_efolds=None to remove the extra initial step ceiling.

Solver step counts, solver-reported RHS evaluation counts, and output sampling
settings are stored separately in the NPZ and run_settings.json. Old schema-3
archives remain readable; their unavailable step/evaluation counts are zero.


Initial axion count and seed metadata
------------------------------------
By default N_i(t=0)=1 for every evolved level, including closure levels. This
is an initial condition, not a floor: levels may subsequently become depleted.
A mass is required by run_dimensionless unless epsilon_seed is explicitly
supplied. Example: run_dimensionless(M_BH_solar=1e-6, tau_end=..., fa_GeV=1e16).
run_simulation passes its supplied M_BH_solar through to this initialization.

--initial-axions 10 sets ten axions per level. --seed 1e-60 selects a fixed
initial epsilon while the Bose source still uses the supplied mass. They cannot be specified together. Both the
resolved epsilon and physical count/mass convention are saved in NPZ and JSON;
fixed-count filenames include the initial mass and axion count.
Existing schema-3 files remain readable as fixed-epsilon runs. They are not
reseeded by replotting: recompute a run to use the new initial condition.
