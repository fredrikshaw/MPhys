# Rate generators

The simulation inputs are versioned separately in [rates_data](../rates_data/README.md). The Python modules that evaluate rates during evolution live in [src/pbh_sr/rates](../src/pbh_sr/rates). Run commands from the checkout root.

| Generator | Destination | Purpose |
| --- | --- | --- |
| [Hydrogenic multipoles](gw/DERIVATION.md) | `rates_data/gw/transitions_n8.csv` | Run `python rates/gw/generate_multipoles.py` to compute mass and current moments |
| [Wolfram GW notebooks and runner](wolfram/gw/README.md) | `rates_data/gw/differential_power.wl` | Cache symbolic differential power by process |
| [MathematicaToPythonConverter.py](wolfram/gw/MathematicaToPythonConverter.py) | `src/pbh_sr/rates/ConvertedFunctions.py` | Compile the reviewed `rates_data/gw/MathematicaFunctions.txt` expressions into annihilation and legacy transition functions |
| [Leaver notebooks](wolfram/superradiance) | `rates_data/superradiance/{Data,Convergence,optimised}/` | Compute continued-fraction tables and diagnostics. Run the notebooks from their saved location |
| [extract_rates.py](self_interactions/extract_rates.py) | `rates_data/self_interactions/rates/` | Verify and restore selected upstream scattering rates from the pinned Rates.zip |
| [prepare_figure5.py](julia/prepare_figure5.py) | `rates_data/julia/figure5/` | Prepare the pinned external Julia checkout and verify 15 mode tables from Eigs.zip |
| [generate_inputs.py](native/generate_inputs.py) | `rates_data/native/inputs/` or a specified directory | Generate rate bundles for the C++ solvers |

A new symbolic result is a candidate for review. Saving it in the Wolfram cache does not automatically add it to the implemented GW channels. This keeps the expressions and the solver's level selection in sync.

The Wolfram 211 expression is the retained flat-space reference. For new evolutions the [leading Schwarzschild flux](../PHYSICS_UPDATES.md#4-curvature-in-the-scalar-211-annihilation-line) replaces that one result in Python and in new native bundles.

## Examples

```sh
python rates/wolfram/gw/run_axion_rates.py annihilation --level 2 1 1
mkdir -p runs
python rates/wolfram/gw/MathematicaToPythonConverter.py --output runs/ConvertedFunctions.py
python rates/self_interactions/extract_rates.py /path/to/Rates.zip
python rates/julia/prepare_figure5.py
python rates/native/generate_inputs.py
```

Use an existing directory for the converter's optional output. Omitting `--output` regenerates the checked-in Python module. The archive extractor verifies the original archive digest and leaves modified local tables untouched. The separate [Kerr transition](julia/KerrTransition.jl) and [quadrupole calculation](wolfram/gw/QuadrupoleTransitions.wl) are research tools. The production evolution uses its existing rate model.
