# Historical mass-distribution analyses

Use [the current Vienna spectra](../spectrum.png) and [current status](../status.json)
for the 100-case sweep. This folder preserves earlier calculations, including
partial samples, pre-normalisation pilots and runs with other sampling methods.

- `early_spectra/` contains the pilot bundles, their launch and repair scripts,
  and plots from successive runs. The dated plot and metrics come from different
  days. The pilot launcher belongs beside the extracted pilot JSON. The repair
  script belongs in a working copy of the original [normalised h30 bundle](../previous_samples/cornell/massdist_sirius_full_normalized.zip).
- The `massdist_*.npz` files preserve checks of divisor constraints, radial
  rescaling, flux choices and paired masses and decay constants. The CSV tables
  record the earlier mass cutoffs. The coverage workbook is a snapshot from
  16 December 2026.
- `decay_constants/` covers 12 Hodge numbers. Its `joint_distributions/`
  subfolder covers 58, with the local Cornell h30 calculation added to the
  combined plots for 59 Hodge numbers and 948,967 modes.

## Redraw the combined plots

With NumPy, SciPy and Matplotlib installed, run these commands from this folder.
Choose an output directory separate from the archive.

```sh
out=$(mktemp -d)
python3 plotting/joint_figures.py --output-dir "$out"
python3 plotting/exclusion_figures.py --output-dir "$out" --input "$out/combined_mass_inverse_fpert.npz"
printf '%s\n' "$out"
```

The second script can also read the saved combined array by omitting `--input`.
The black-hole spin limits are the [Mehta, Marsh and Stott table in AxionLimits](https://github.com/cajohare/AxionLimits/blob/master/limit_data/fa/BlackHoleSpins_Mehta.txt).
Both scripts work offline. Some earlier diagnostics survive only as data and figures.

## Provenance

The NPZ files contain JSON metadata under `metadata_json`. In the paired arrays
each `mass_reference` gives the original filename. Where the archived mass file
matches its original hash, `archived_reference_path` gives its path relative to
the paired array. Some partial mass files have since been replaced. Original
reference hashes identify those earlier inputs. The joint histograms retain
the original source hash alongside the hash of the copy with local paths
removed. The numerical arrays are unchanged.
