import subprocess
import shutil
import os
import math
import sys
from pathlib import Path

# Resolve the companion WL file from this script, independent of the cwd.
wl_script = Path(__file__).resolve().parent.parent / "Mathematica" / "RunFromPythonTest.wl"
if not wl_script.is_file():
    raise FileNotFoundError(f"Mathematica test script not found: {wl_script}")

wolframscript = shutil.which("wolframscript")
if wolframscript is None:
    raise FileNotFoundError("wolframscript was not found on PATH. Install or enable WolframScript first.")

# Pass arguments directly so spaces and '&' in the project path are preserved.
cmd = [wolframscript, "-file", str(wl_script)]
proc = subprocess.run(cmd, capture_output=True, text=True, cwd=wl_script.parent)

# Some macOS WolframScript installations do not discover Wolfram.app.
# Respect existing configuration first; retry only on discovery failure.
if (sys.platform == "darwin"
        and "A WolframKernel location could not be determined" in proc.stderr
        and not os.environ.get("WolframKernel")
        and not os.environ.get("WOLFRAMSCRIPT_KERNELPATH")):
    for app_name in ("Wolfram.app", "Mathematica.app", "WolframEngine.app"):
        kernel = Path("/Applications") / app_name / "Contents" / "MacOS" / "WolframKernel"
        if kernel.is_file():
            kernel_env = os.environ.copy()
            kernel_env["WolframKernel"] = str(kernel)
            print(f"Using Wolfram kernel: {kernel}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  cwd=wl_script.parent, env=kernel_env)
            break

# debug output
print("=== Mathematica stdout ===")
print(proc.stdout)
print("=== Mathematica stderr ===")
print(proc.stderr)

if proc.returncode != 0:
    raise RuntimeError(f"wolframscript failed with exit code {proc.returncode}:\n{proc.stderr.strip()}")

# parse lambda line (as before)
lambda_line = None
for line in proc.stdout.splitlines():
    line = line.strip()
    if line.startswith("PY_LAMBDA="):
        lambda_line = line[len("PY_LAMBDA="):].strip()
        break

if lambda_line is None:
    raise RuntimeError("Mathematica did not produce PY_LAMBDA.\nstdout:\n"
                       + proc.stdout + "\nstderr:\n" + proc.stderr)

print("Raw lambda_line:", lambda_line)

# --- robust unquoting ---
import ast, re, math

# find the colon separating "lambda y" and the body
m = re.match(r'^(lambda\s+\w+\s*:\s*)(.*)$', lambda_line)
if not m:
    raise RuntimeError("Parsed PY_LAMBDA doesn't look like a lambda: " + lambda_line)

lambda_head = m.group(1)   # e.g. "lambda y: "
lambda_body_raw = m.group(2).strip()

# If body is a Python string literal (starts and ends with matching quotes),
# unquote it with ast.literal_eval to get the inner text.
if (lambda_body_raw.startswith('"') and lambda_body_raw.endswith('"')) or \
   (lambda_body_raw.startswith("'") and lambda_body_raw.endswith("'")):
    # safe unquote
    try:
        lambda_body = ast.literal_eval(lambda_body_raw)
    except Exception as e:
        raise RuntimeError(f"Failed to literal_eval Mathematica string: {e}\n{lambda_body_raw}")
else:
    lambda_body = lambda_body_raw

# now compose final lambda string
final_lambda_str = lambda_head + lambda_body
print("Final lambda string to eval:", final_lambda_str)

# Only math functions are needed by this generated expression.
safe_globals = {"__builtins__": {}, "math": math}
f = eval(final_lambda_str, safe_globals)

# test
for y in (0.0, 0.5, 1.0, 1.570795):
    print(f"f({y}) = {f(y)}")
