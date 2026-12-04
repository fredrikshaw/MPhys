Source used for the fixed-coupling mass/alpha sweep. Run from Python Simulation.
Set PYTHONPATH to the Python Simulation directory. The input generator requires the local simulation modules and rate tables. For example, with METHOD pointing to this methods folder and WORK to a fresh working directory:

python3 "$METHOD/generate_inputs.py" "$PWD" "$WORK/inputs"

Build with clang++ -O3 -std=c++17, SUNDIALS 5 headers/libraries, and link sundials_cvode, sundials_nvecserial, sundials_sunmatrixdense and sundials_sunlinsoldense. The parent sweep_methods/README.md gives the complete build command. Run:

PYTHONPATH="$PWD" python3 "$METHOD/sweep_jobs.py" --solver "$WORK/solver" --inputs "$WORK/inputs" --work "$WORK/scratch" --output "$WORK/data" --seconds 75 --jobs 6

The sweep does not require the working binaries to read its archived populations. The CSV manifest under data/fixed_fa_1e18GeV identifies the exact files. Use the separate fresh work/output paths above to protect the delivered run.
