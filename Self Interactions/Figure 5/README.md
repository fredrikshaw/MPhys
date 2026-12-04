# Figure 5 occupation-number comparison

This Julia example evolves the two- and five-level systems used for the Figure 5-style spin and occupation plots. The initial mass is 22.2 solar masses, the initial spin is 0.99, and the axion mass is $2\times10^{-12}$ eV. The solver evolves from zero and saves a logarithmic time grid from $10^{-3}$ through $10^7$ years. It uses analytic nonrelativistic scattering coefficients. The Python simulations in the sibling directory support tabulated scattering rates.

## Run from a fresh clone or source ZIP

Use Git, Julia 1.10 (tested with 1.10.13), and Python 3.11 or later with NumPy and Matplotlib. From the MPhys repository root, run the following in a terminal. The two setup commands use the internet on first use.

```sh
cd "Self Interactions/Figure 5"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy matplotlib
python prepare_figure5.py
julia setup_figure5.jl
julia run_figure5.jl 1e16
python plot_figure5.py --fa 1e16
```

On Windows, activate the environment with `.venv\Scripts\activate` before invoking Python. If using Juliaup with several Julia versions, use `julia +1.10` for both Julia commands.

The preparation script fetches [Sam Witte's Axion_SR](https://github.com/SamWitte/Axion_SR/tree/076959e7df7133f1c256677c681b99d772d0158a) at the pinned revision into the neighbouring `Axion_SR` folder, applies `source_changes.patch`, and extracts the required modes from its `src/rate_sve/Eigs.zip`. The patch selects the Julia solver interfaces used by the locked environment, sets the first logarithmic output time, and enforces the integration's occupation floor on saved interpolated states. Running the command again checks the existing checkout and tables. Julia installs its packages from `julia_env/Manifest.toml`.

For the four coupling panels, run `julia run_figure5.jl 1e18 1e16 1e14 1e12`, then `python plot_figure5.py`. The driver writes a trajectory CSV and parameter TOML for each basis and coupling under `output_1e-3_to_1e7/`. The plotter writes the PNG and PDF into `figures_1e-3_to_1e7/`. These are newly computed Figure 5-style comparisons using the pinned solver.
