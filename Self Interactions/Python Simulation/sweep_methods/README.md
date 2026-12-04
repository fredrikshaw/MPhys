# Native sweeps and strain comparisons

The Python simulation runs directly following the parent README. The comparison figures in `results/` can also be regenerated with the native, signed-rate, 32-level solver. It evolves the existing \(m=\ell\) basis through \(n=8\) plus four closure states, using one axion per level, initial spin 0.69 and initial mass \(10^{-6}\) solar masses for these figures.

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

## Regenerate the comparison figures

The figure scripts read saved archives under `data/fixed_fa_*GeV/M_1e-6Msun/`. Source downloads include the simulation inputs; produce those run archives with the following commands. Output names encode alpha, coupling, mass, spin and the requested endpoint. A comparison refuses to overwrite an existing archive; separate experiments can use `--output`.

```sh
python sweep_methods/run_figure_cases.py --solver "$WORK/solver" --inputs "$WORK/inputs" \
    --figure transition --alpha 0.3 0.75 --fa inf 1e18 1e14 1e10

python results/transition_644_to_544_alpha0.3_and_0.75_M1e-6_spin0.69_1kpc/plot_644_to_544.py
python results/transition_644_to_544_alpha0.3_and_0.75_M1e-6_spin0.69_1kpc/plot_644_to_544_paper.py
python results/annihilation_2p_3d_alpha0.3_and_0.75_M1e-6_spin0.69_1kpc/plot_annihilations.py
python results/dominant_gw_alpha0.3_and_0.75_M1e-6_spin0.69_1kpc/plot_dominant_channels.py

python sweep_methods/run_figure_cases.py --solver "$WORK/solver" --inputs "$WORK/inputs" \
    --figure annihilation --alpha 0.05 0.15 --fa inf 1e18 1e14 1e10 --seconds 180
python results/annihilation_2p_3d_alpha0.05_and_0.15_M1e-6_spin0.69_1kpc/plot_annihilations.py
```

The high-alpha plotters expect each simulation to reach the requested billion-year target. For the low-alpha figures, `--seconds` caps wall time per case. The low-alpha plotter marks the endpoint of each partial curve. Repeated bursts in some strongly interacting runs can require hours of integration and gigabytes of disk space. A fresh run's directly resolved endpoint and output sampling depend on the tolerances, machine and time cap; the original low-alpha calculations also used continuation segments.

For the additional \(\alpha=0.1,0.3\) transition comparison, first run the 0.3/0.75 commands above, then generate the extra archives:

```sh
python sweep_methods/run_figure_cases.py --solver "$WORK/solver" --inputs "$WORK/inputs" \
    --figure transition --alpha 0.1 --fa inf 1e30 1e18 1e14 1e10
python sweep_methods/run_figure_cases.py --solver "$WORK/solver" --inputs "$WORK/inputs" \
    --figure transition --alpha 0.3 --fa 1e30
python results/transition_644_to_544_alpha0.1_and_0.3_M1e-6_spin0.69_1kpc/plot_644_to_544.py
```

The archive contains the 32 occupations, time, black-hole mass and spin, and the annihilation (211, 322) and transition (644 to 544) strains/frequencies at 1 kpc. The eligibility masks use the one-axion seed for the corresponding levels. The settings JSON records completion status. If a run fails before publishing, its `.running` directory retains the native work files.

For the original ten-alpha, fourteen-mass sweeps see the per-method README files. Generate their input directory with the generator's **default grid** (omit `--alphas`). These legacy dispatchers use their own default fixed coupling or separate free-field solver.
