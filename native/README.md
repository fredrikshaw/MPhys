# Native sweeps and strain comparisons

See [the Python simulation guide](../scripts/simulations/README.txt) for installation and short Python runs. The native solver evolves 32 levels with signed horizon rates. It evolves the existing \(m=\ell\) basis through \(n=8\) plus four closure states, using one axion per level, initial spin 0.69 and initial mass \(10^{-6}\) solar masses for these figures.

Run the commands below from the repository root after installing the project in editable mode. The optional native build requires a C++17 compiler and the **SUNDIALS 5.x** headers and serial CVODE, serial vector, dense matrix and dense linear solver libraries. For a source installation, configure the SUNDIALS 5.x source with CMake, build and install it, and set `SUNDIALS_PREFIX` to that installation's prefix. The following is a POSIX shell example for macOS and Linux.

```sh
METHOD=native/interacting
WORK="$PWD/runs/native-work"
mkdir -p "$WORK"
# Replace with the location of your SUNDIALS 5 installation.
SUNDIALS_PREFIX=/path/to/sundials5
SUNDIALS_LIB="$SUNDIALS_PREFIX/lib"   # use lib64 if appropriate
c++ -O3 -std=c++17 -I"$SUNDIALS_PREFIX/include" -L"$SUNDIALS_LIB" \
    -Wl,-rpath,"$SUNDIALS_LIB" "$METHOD/solver.cpp" \
    -lsundials_cvode -lsundials_nvecserial -lsundials_sunmatrixdense \
    -lsundials_sunlinsoldense -o "$WORK/solver"

python rates/native/generate_inputs.py "$WORK/inputs" --alphas 0.05 0.1 0.15 0.3 0.75
```

The generator reads the scattering tables in `rates_data/self_interactions/`. With no destination argument it writes to `rates_data/native/inputs/`. The generated rate bundles are shared across decay constants. Use a fresh input directory when changing grids. For a quick end-to-end check, run one case through one year into a separate output folder.

```sh
python scripts/sweeps/run_figure_cases.py --solver "$WORK/solver" --inputs "$WORK/inputs" \
    --figure transition --alpha 0.75 --fa 1e18 --end-years 1 --output "$WORK/check"
```

## Choosing the 211 annihilation model

Rebuild the solvers and generate a fresh set of inputs for the [Schwarzschild 211 rate](../PHYSICS_UPDATES.md#4-curvature-in-the-scalar-211-annihilation-line). The default version 5 bundle includes this loss in the 2p row. The solver applies the fourth-order frequency conversion once, as for version 4. Use `--flat-211` on the input generator to reproduce the previous version 4 calculation. Both versions have identical level and transition lists. The `--historical` bundles are for analysing older Bohr archives only.

The manifest, scan and population archives record `curvature_211`. Existing v4 inputs remain valid for the flat model. Regenerate inputs before running a new v5 calculation. Use separate output folders for the two grids. Do not resume a flat-space trajectory with the Schwarzschild loss.

## Run the comparison cases

Use the same driver with `--alpha 0.3 0.75 --fa inf 1e18 1e14 1e10` to evolve multiple couplings. Select `--figure transition` or `--figure annihilation` for the corresponding archive names. The default endpoint is one billion years. Strongly interacting cases can require hours and gigabytes of disk space. Use `--seconds` to bound the runtime per case and check the recorded completion status.

The archive contains the 32 occupations, time, black-hole mass and spin, and the annihilation (211, 322) and transition (644 to 544) strains/frequencies at 1 kpc. The eligibility masks use the one-axion seed for the corresponding levels. The settings JSON records completion status. If a run fails before publishing, its `.running` directory retains the native work files.

## Original ten-alpha, fourteen-mass sweeps

Use `native/interacting/solver.cpp` for the fixed 10¹⁸ GeV sweep, and
`native/free/solver.cpp` for the free-field sweep. The two executables share
the rate bundles. The free solver skips scattering and the bosenova check.
Build the interacting solver above first. Then compile the separate free
executable and generate the default ten-point alpha grid in a fresh directory.

```sh
c++ -O3 -std=c++17 -I"$SUNDIALS_PREFIX/include" -L"$SUNDIALS_LIB" \
    -Wl,-rpath,"$SUNDIALS_LIB" native/free/solver.cpp \
    -lsundials_cvode -lsundials_nvecserial -lsundials_sunmatrixdense \
    -lsundials_sunlinsoldense -o "$WORK/free-solver"
python rates/native/generate_inputs.py "$WORK/grid"
```

The input directory contains `manifest.json` with a hash for each generated
file. The previous reference values are in
`rates_data/native/rate_inputs_manifest.json`. Select a single grid cell
with `--indices 0 --powers 2` or omit both options for all 140 cells. The
commands below write to the standard `runs/` hierarchy, preserving completed
runs. Add `--output` with a fresh directory to isolate new runs.

```sh
python scripts/sweeps/interacting/sweep_jobs.py --solver "$WORK/solver" \
    --inputs "$WORK/grid" --seconds 75 --jobs 6
python scripts/sweeps/free/sweep_jobs.py --solver "$WORK/free-solver" \
    --inputs "$WORK/grid" --seconds 75 --jobs 6
```

Set `--work` to relocate scratch trajectories. The dispatchers reserve
25 GiB free disk space. Each records the actual endpoint and solver status.
Run the verification or ranking step only after saving all 140 archives for
that model. Ranking considers every saved time and alpha at each initial mass.
Free-field settings encode infinite fa as null, with `self_interactions_enabled`
false. The matching NPZ archive stores positive infinity.

```sh
python scripts/sweeps/interacting/finish.py runs "$WORK/grid/manifest.json"
python scripts/sweeps/free/rank_gw.py runs "$WORK/free_ranking.csv" "$WORK/grid"
```

## Direct continuation through population rebounds

In the fixed-coupling native figure driver, `--burst-policy continue` (the default)
monitors all 32 levels. The first time a populated level drops and rebounds by
half a decade within 20% of the crest age, it saves the accepted state and
continues solving the same equations. Both the crest and the recovery require
at least 100 axions. The code measures repeated excursions separately in each
level. It stops with `persistent_burst_train` when 16 successive periods in one
level are sufficiently regular, the crest and excursion depth are sustained,
the spin changes slowly, and the remaining direct integration is expensive.
It keeps evolving when that test is not satisfied, subject to the independent
step, sample, wall-time, disk, numerical-progress and physical threshold guards.
If a post-rebound run hits the step or sample budget and wall time remains,
the driver makes one direct restart with second-order BDF and the same error
tolerances. It checks the shared state and joins the two histories once.
The wall-time setting applies to the two native segments together. An isolated
first rebound can therefore be followed by a full-duration result.
Stopping criteria and sample counts appear in the run settings. Progress-cost
estimates depend on the machine and are not extrapolated populations.

Pass `--burst-policy stop` for a first-rebound cutoff or `--burst-policy off`
for an unmonitored native run. Rebuild the solver after updating the source
and keep `burst_policy.hpp` next to `solver.cpp`. The driver evolves from the
original seed, writes a complete or partial population archive and lists the
available auxiliary files in the `burst_files` field of the settings JSON.
Use a separate `--output` directory for comparisons between policies.

An onset checkpoint holds the internal state of all 32 levels, the mass
ratio, the near-corotation coordinate and its reference mode, and the flags
for levels parked at the numerical floor. A resumable termination also
writes its most recent accepted state. To integrate a new **native segment**
from one of those files, give the same rate bundle, initial alpha, mass and
decay constant as the original. Specify a global endpoint later than the
checkpoint and a fresh output directory, for example:

```sh
"$WORK/solver" "$BUNDLE" "$WORK/resumed-segment" "$ALPHA" 1e-6 1e10 \
    60 3e-11 3e-10 "$FA" continue "$CHECKPOINT" 2
```

Here `BUNDLE` is the original per-alpha input text file and `CHECKPOINT` is
the onset or latest checkpoint named in the settings. The native command
writes only the new segment. Its first row is the restored state at the
checkpoint's global time; join it to the earlier trajectory at this time,
retaining the boundary only once. A restart rebuilds the BDF integration
history and can use tighter tolerances. The physical bosenova stop remains
in force. No cycle averaging is used.

## Transition input and conservation checks

The generated table specifies the number of downward edges, their ordered
upper and lower level indices, and one Chebyshev series for each edge.
Both native evolution models read the same format through
`native/common/transitions.hpp`. The older 56-edge bundles remain usable.
The default multipole bundle has 127 distinct pairs, including the
change in azimuthal number for quadrupole and octupole emission. When
more than one multipole contributes to one pair, sum powers before
constructing its single rate coefficient.

For an edge i → j, the dimensionless event flux is
`T_ij * epsilon_i * epsilon_j`. The cloud loses one particle in i and
gains one in j per event. The gravitational wave carries their energy
difference and angular momentum difference. Only the cloud occupations
receive direct transition terms. The mass and spin respond through the
occupation-dependent terms in the existing horizon dynamics.

Run these C++17 checks without linking SUNDIALS.

```sh
mkdir -p runs/native-work
c++ -O2 -std=c++17 native/tests/transitions.cpp -o runs/native-work/test-transitions
runs/native-work/test-transitions
```

## Peak-only detector scans

The separate `peaks.cpp` programs retain each trajectory in memory and write a
14-column CSV of eligible signal peaks. Use the population solvers described
above when you need the full trajectory. Both peak programs use
`native/common/peaks.hpp` for the strain, frequency and FWHM calculation.
Use the same compiler and SUNDIALS variables set at the top of this guide.

```sh
build_peaks() {
    c++ -O3 -std=c++17 -I"$SUNDIALS_PREFIX/include" -L"$SUNDIALS_LIB" \
        -Wl,-rpath,"$SUNDIALS_LIB" "$@" -lsundials_cvode -lsundials_nvecserial \
        -lsundials_sunmatrixdense -lsundials_sunlinsoldense
}
build_peaks native/interacting/peaks.cpp -o "$WORK/peaks-interacting"
build_peaks -DPBH_SR_REPEATED_BURSTS native/interacting/peaks.cpp -o "$WORK/peaks-interacting-repeated"
build_peaks -DPBH_SR_REPEATED_BURSTS -DPBH_SR_OSCILLATIONS native/interacting/peaks.cpp -o "$WORK/peaks-interacting-oscillations"
build_peaks native/free/peaks.cpp -o "$WORK/peaks-free"
build_peaks -DPBH_SR_ROBUST native/free/peaks.cpp -o "$WORK/peaks-robust"
build_peaks -DPBH_SR_TIGHT native/free/peaks.cpp -o "$WORK/peaks-tight"
build_peaks -DPBH_SR_ROBUST -DPBH_SR_REPEATED_BURSTS native/free/peaks.cpp -o "$WORK/peaks-repeated"
build_peaks -DPBH_SR_ROBUST -DPBH_SR_REPEATED_BURSTS -DPBH_SR_OSCILLATIONS native/free/peaks.cpp -o "$WORK/peaks-oscillations"
build_peaks -DPBH_SR_ROBUST -DPBH_SR_UNGUARDED native/free/peaks.cpp -o "$WORK/peaks-unguarded"
```

The robust free-field build permits 30 error-test failures and caps the
initial restart step at one unit of dimensionless time. The tight build also
uses 0.01 dex population changes and 0.001 dex time spacing for the saved
samples, compared with 0.05 and 0.005 dex in the other free-field builds.
The interacting peak solver uses the same burst monitor as its population
solver.

### Resolved windows in the free-field scan

With any change in m enabled, the default free peak builds apply the
persistent-train test in `native/common/burst_monitor.hpp` and a sample
budget of 500,000 per source. They finish the current accepted step before
stopping. The older same-m bundle bypasses these guards. The separate
`solver.cpp` programs that write full populations retain their own controls.

* `peaks-repeated` can stop earlier with status `repeated_bursts`.
  Six rebounds in one level must span five periods within a factor of 1.4,
  with at least 32 of the longest observed periods left before the target.
  Each rebound requires a drop and recovery of at least half a decade,
  with the previous crest and recovered occupation at least 100 times
  the seed. This earlier test permits secular spin evolution.
* `peaks-unguarded` disables the train and sample guards. Keep a finite
  wall-time limit when testing individual long runs because the entire
  trajectory is kept in memory.

Treat all statuses other than `complete` as partial histories. A measured
peak can have two resolved half-maximum crossings even in a partial
history. Unresolved later activity could produce a larger peak. No cycle
averaging or extrapolation is applied by the native peak programs.

### Direct executable check

Each job is a whitespace-separated row `ia fa k full seconds` on standard
input. The grid maps to alpha = ia/100 and initial PBH mass = 10^(k/8) solar
masses. The interacting solver takes a decay constant of 10^fa GeV. Send 0
for the free solver. Use `full=1` to consider every eligible channel and
`full=0` for the 422 to 322 transition alone. The requested endpoint is
10⁹ years. The final field limits wall time in seconds, with 0 for unlimited.
A job reads `input{ia-1}` from its working directory. Use the bundle for the
correct alpha, irrespective of its position in the generator's manifest.

The following check uses `alpha_00.txt` from the default ten-point grid
generated above, where index 0 corresponds to alpha = 0.1. The output
filenames are replaced on each invocation.

```sh
mkdir -p "$WORK/cell"
cp "$WORK/grid/alpha_00.txt" "$WORK/cell/input9"
(
    cd "$WORK/cell" || exit 1
    printf '10 18 16 1 10\n' | "$WORK/peaks-interacting" interacting.csv
    printf '10 0 16 1 10\n' | "$WORK/peaks-free" free.csv 3e-9 3e-8
)
```

The free solver accepts optional relative and absolute tolerances after
the CSV filename, with the defaults shown above. The summary printed for
each job includes status, end time, sample count and the largest recorded
bosenova threshold ratio. The CSV uses `inf` or the coupling exponent in
`fa`. Strain `h` is at 1 kpc, `f` is in Hz, and `width`, `peak` and `end`
are in years. `lc` and `rc` indicate a missing half-maximum crossing on
either side of the peak. `last` identifies a peak at the final sample and
`count` is the number of saved samples inside the half-maximum interval.
Inspect `status` even when the executable returns successfully.


The optional `peaks-oscillations` build adds two safeguards for the larger network.
A multi-level stop requires three drops of a decade with recovery in each
of three modes within 0.01% of the elapsed time. A smaller-oscillation stop
requires 17 rebounds of at least 0.1 dex in one mode, with the longest of
the last 16 intervals less than 1.4 times the shortest and at least 32 such
intervals remaining. These stops only describe the observed interval.
See [the scan notes](../configs/reach/MULTIPOLES.md) for detector selection.

For [the self-interacting comparison](../configs/reach/INTERACTING_MULTIPOLES.md), the interacting peak solver accepts optional relative and absolute tolerances after the CSV path. Defining `PBH_SR_TIGHT` also refines both time and population output intervals by a factor of five. The repeated-burst and smaller-oscillation checks use the same thresholds as the free-field builds. They leave the original horizon and bosenova events enabled.

## Current rate file and checkpoint versions

Recompile all four native programs and regenerate the input bundles after the fourth-order spectrum update. Keep the old bundles for reading their matching old populations. The `--historical` flag on the generator recreates that earlier data format for postprocessing. Do not evolve a new run using old-format data. The number in the third column of the first header line is now 4. The leading fitted GW coefficients are followed by one octupole fraction per transition, or the sentinel −1 for the older power formulas. The solver evaluates the signed fine-structure correction at the current mass.

The spin coordinate is now measured relative to a particular threshold level rather than a single azimuthal number. Version 3 checkpoints save the reference level index. Older restart files must be used with the old program and its own rate files. The simulated histories retain their earlier file layout. New input and output metadata distinguish the spectrum and Bose factors. See [the physics updates](../PHYSICS_UPDATES.md).
