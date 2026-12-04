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
