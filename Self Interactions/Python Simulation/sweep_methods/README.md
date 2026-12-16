# Native sweeps and strain comparisons

The Python simulation runs directly following the parent README. The native solver evolves 32 levels with signed horizon rates. It evolves the existing \(m=\ell\) basis through \(n=8\) plus four closure states, using one axion per level, initial spin 0.69 and initial mass \(10^{-6}\) solar masses for these figures.

Run the commands below from **Self Interactions/Python Simulation** with the Python dependencies installed. The optional native build requires a C++17 compiler and the **SUNDIALS 5.x** headers and serial CVODE, serial vector, dense matrix and dense linear solver libraries. For a source installation, configure the SUNDIALS 5.x source with CMake, build and install it, and set `SUNDIALS_PREFIX` to that installation's prefix. The following is a POSIX shell example for macOS and Linux.

```sh
METHOD=sweep_methods/fixed_fa_1e18_alpha_0.1_to_1.5
WORK="$PWD/native-work"
mkdir -p "$WORK"
# Replace with the location of your SUNDIALS 5 installation.
SUNDIALS_PREFIX=/path/to/sundials5
SUNDIALS_LIB="$SUNDIALS_PREFIX/lib"   # use lib64 if appropriate
c++ -O3 -std=c++17 -I"$SUNDIALS_PREFIX/include" -L"$SUNDIALS_LIB" \
    -Wl,-rpath,"$SUNDIALS_LIB" "$METHOD/solver.cpp" \
    -lsundials_cvode -lsundials_nvecserial -lsundials_sunmatrixdense \
    -lsundials_sunlinsoldense -o "$WORK/solver"

python "$METHOD/generate_inputs.py" . "$WORK/inputs" --alphas 0.05 0.1 0.15 0.3 0.75
```

The generated rate bundles are shared across decay constants. Use a fresh input directory when changing grids. For a quick end-to-end check, run one case through one year into a separate output folder.

```sh
python sweep_methods/run_figure_cases.py --solver "$WORK/solver" --inputs "$WORK/inputs" \
    --figure transition --alpha 0.75 --fa 1e18 --end-years 1 --output "$WORK/check"
```

## Run the comparison cases

Use the same driver with `--alpha 0.3 0.75 --fa inf 1e18 1e14 1e10` to evolve multiple couplings. Select `--figure transition` or `--figure annihilation` for the corresponding archive names. The default endpoint is one billion years. Strongly interacting cases can require hours and gigabytes of disk space. Use `--seconds` to bound the runtime per case and check the recorded completion status.

The archive contains the 32 occupations, time, black-hole mass and spin, and the annihilation (211, 322) and transition (644 to 544) strains/frequencies at 1 kpc. The eligibility masks use the one-axion seed for the corresponding levels. The settings JSON records completion status. If a run fails before publishing, its `.running` directory retains the native work files.

For the original ten-alpha, fourteen-mass sweeps see the per-method README files. Generate their input directory with the generator's **default grid** (omit `--alphas`). These legacy dispatchers use their own default fixed coupling or separate free-field solver.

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
