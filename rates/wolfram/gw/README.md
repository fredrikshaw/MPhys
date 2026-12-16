# Labelled axion differential powers

`run_axion_rates.py` saves all completed processes in one file,
**`rates_data/gw/differential_power.wl` at the repository root**. Every entry contains a process
label and the full exact symbolic differential power. The verified annihilation
211 result is already included.

## Run or reuse a process

```sh
python3 rates/wolfram/gw/run_axion_rates.py annihilation --level 2 1 1
python3 rates/wolfram/gw/run_axion_rates.py annihilation --level 3 2 2
python3 rates/wolfram/gw/run_axion_rates.py transition --initial 3 1 1 --final 2 1 1
```

Quantum numbers are supplied separately as `n l m`. Each command first checks
the shared file:

- If the process exists, it prints the saved expression and skips the notebook.
- If it is missing, it evaluates the relevant notebook and appends a labelled
  entry, keeping all earlier expressions intact.
- An unsuccessful or interrupted calculation does not add an entry or change
  existing results.

Annihilation and transition processes have distinct labels. A transition label
includes both the initial and final states, in that order:

```text
annihilation: (2,1,1)
annihilation: (3,2,2)
transition: (3,1,1) -> (2,1,1)
```

This also distinguishes negative `m` and multi-digit quantum numbers.
Transitions require initial `n` greater than final `n`.

`--output DIRECTORY` selects another folder containing its own shared
`differential_power.wl`. Existing folders are supported. The default path is
resolved from the script, regardless of your current working directory.

Only the process type and quantum numbers identify a saved symbolic result.
Changing numerical parameter values does not trigger another notebook run.
Changing a source notebook also does not automatically invalidate saved entries;
use another output directory when you want a fresh calculation with revised
notebook definitions.

## Read the file

The file is a Wolfram Language association, mapping labels to expressions.
Load and select an entry in Mathematica:

```wolfram
powers = Get["differential_power.wl"];
powers["annihilation: (2,1,1)"]
Keys[powers]
```

Or read the expression strings in Python without starting Mathematica:

```python
from pathlib import Path
from run_axion_rates import read_results

powers = read_results(Path("differential_power.wl"))
print(powers["annihilation: (2,1,1)"])
```

Greek escapes such as `\[Alpha]` and `\[Theta]k` are Wolfram Language syntax.
Each entry occupies one line and retains the full expression. The runner
rejects duplicate labels or incomplete records instead of overwriting them.
New entries are saved atomically, and simultaneous runs using the same file
wait for one another and recheck the saved results before calculating.

No output notebook, report, total power, or series is saved. Kernel messages
are printed to the terminal. Internal request/status/log files and the
coordination lock are kept in the system temporary directory, outside the
results folder.

## Requirements and options

Reading an existing symbolic result requires only Python 3.10 or newer. New
calculations require a licensed Wolfram/Mathematica installation with
`wolframscript`. No additional Python packages are needed. Keep
`evaluate_axion_notebook.wls` beside the Python script.

On macOS the runner detects the kernel inside `/Applications/Wolfram.app`,
`Mathematica.app`, or `WolframEngine.app`. Existing `WolframKernel` or
`WOLFRAMSCRIPT_KERNELPATH` settings take precedence. Explicit paths can be set
with `--kernel PATH` and `--wolframscript PATH`.

Use `--notebook-dir DIRECTORY` to select the source notebooks. One kernel is
used by default; `--kernels 4` requests four licensed subkernels. `--timeout`
defaults to 3600 seconds for kernel execution and for waiting for another run.

Optional `--alpha`, `--rg`, `--gn`, `--occupation`, `--theta`, and `--phi` values
accept decimals or fractions. They produce a numerical substitution on the
terminal; the saved expression remains symbolic. Angles are in radians. If the
process is already saved, only the saved expression is evaluated in Wolfram
for this numerical substitution; the notebook calculation is still skipped.

## Meaning and verification

The notebooks return differential gravitational-wave power `dP/dOmega`, not a
particle-number decay rate. Their mathematical definitions and natural-unit
conventions remain unchanged. `Nocc` is annihilating-level occupation, `rg`
gravitational radius, and `GN` Newton's constant. The transition notebook
currently omits occupation factors; its existing normalization is preserved.

The saved 211 expression was computed in approximately 325 seconds with Wolfram
15.0.1 and verified against the project's saved `dPdOmega2p` expression. It was
moved unchanged from the previous example output into this labelled collection.

Run the cache regression checks without Mathematica:

```sh
python3 -m unittest discover -s tests/rate_inputs
```
