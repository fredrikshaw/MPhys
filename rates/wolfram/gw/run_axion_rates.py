#!/usr/bin/env python3
"""Evaluate the companion Mathematica notebooks using a local Wolfram kernel.

Examples:
    python3 run_axion_rates.py annihilation --level 2 1 1
    python3 run_axion_rates.py transition --initial 3 1 1 --final 2 1 1

New calculations require Python 3.10+ and a licensed Wolfram/Mathematica
installation with wolframscript. Saved symbolic results need only Python. No third-party Python packages are required.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from fractions import Fraction
import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
NOTEBOOKS = {
    "annihilation": "AnnihilationRateCalculation.nb",
    "transition": "TransitionRateCalculation.nb",
}


def level(values: list[int]) -> list[int]:
    n, ell, m = values
    if n < 1 or not 0 <= ell < n or abs(m) > ell:
        raise ValueError(f"Invalid level {values}: require n >= 1, 0 <= l < n, |m| <= l.")
    return values


def positive_seconds(value: str) -> float:
    result = float(value)
    if not 0 < result < float("inf"):
        raise argparse.ArgumentTypeError("Must be a finite positive number.")
    return result


def rational(value: str) -> list[str]:
    """Pass exact decimal/rational values to Wolfram without evaluating input code."""
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("Use a finite decimal or fraction, e.g. 0.1 or 1/10.") from exc
    return [str(result.numerator), str(result.denominator)]


def wolfram_environment(kernel: str | None) -> dict[str, str]:
    env = os.environ.copy()
    if kernel:
        path = Path(kernel).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Wolfram kernel does not exist: {path}")
        env["WolframKernel"] = str(path)
    elif not env.get("WolframKernel") and not env.get("WOLFRAMSCRIPT_KERNELPATH"):
        if sys.platform == "darwin":
            for app in ("Wolfram.app", "Mathematica.app", "WolframEngine.app"):
                path = Path("/Applications") / app / "Contents/MacOS/WolframKernel"
                if path.is_file():
                    env["WolframKernel"] = str(path)
                    break
    return env


def stop_process(proc: subprocess.Popen) -> None:
    """Stop only this run and its child kernels on timeout/interruption."""
    if proc.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(proc.pid, signal.SIGTERM)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()


CACHE_HEADER = (
    "(* Differential gravitational-wave power dP/dOmega.\n"
    "   Process keys use (n,l,m); transitions list initial -> final. *)\n"
)


def process_label(mode: str, levels: dict[str, list[int]]) -> str:
    def triple(q: list[int]) -> str:
        return "(" + ",".join(map(str, q)) + ")"
    if mode == "annihilation":
        return f"annihilation: {triple(levels['level'])}"
    return f"transition: {triple(levels['initial'])} -> {triple(levels['final'])}"


def validate_label(label: str) -> None:
    triple = r"\((-?\d+),(-?\d+),(-?\d+)\)"
    ann = re.fullmatch(r"annihilation: " + triple, label)
    trans = re.fullmatch(r"transition: " + triple + r" -> " + triple, label)
    if ann:
        level(list(map(int, ann.groups())))
    elif trans:
        values = list(map(int, trans.groups()))
        level(values[:3])
        level(values[3:])
        if values[0] <= values[3]:
            raise ValueError(f"Invalid transition label: {label}")
    else:
        raise ValueError(f"Unrecognized process label: {label}")


def validate_expression(expression: str) -> None:
    """Catch incomplete records without requiring a Wolfram kernel on cache hits."""
    if not expression.strip() or any(c in expression for c in "\n\r;"):
        raise ValueError("Each process must contain one complete, single-line Wolfram expression.")
    stack = []
    in_string = escaped = False
    closing = {")": "(", "]": "[", "}": "{"}
    for char in expression:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "([{":
            stack.append(char)
        elif char in closing:
            if not stack or stack.pop() != closing[char]:
                raise ValueError("Incomplete or unbalanced differential-power expression.")
    if stack or in_string:
        raise ValueError("Incomplete or unbalanced differential-power expression.")


def read_results(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    source = path.read_text(encoding="utf-8")
    if not source.startswith(CACHE_HEADER):
        raise ValueError(f"Unlabelled or unrecognized results file: {path}. It was not changed.")
    body = source[len(CACHE_HEADER):].strip()
    if not body.startswith("<|") or not body.endswith("|>"):
        raise ValueError(f"Incomplete results file: {path}. It was not changed.")
    lines = [line.strip() for line in body[2:-2].splitlines() if line.strip()]
    entries = {}
    decoder = json.JSONDecoder()
    for index, line in enumerate(lines):
        if index < len(lines) - 1:
            if not line.endswith(","):
                raise ValueError(f"Missing entry separator in {path}.")
            line = line[:-1]
        elif line.endswith(","):
            raise ValueError(f"Incomplete trailing entry in {path}.")
        try:
            label, end = decoder.raw_decode(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid process label in {path}.") from exc
        if not isinstance(label, str) or not line[end:].startswith(" -> "):
            raise ValueError(f"Invalid labelled entry in {path}.")
        validate_label(label)
        if label in entries:
            raise ValueError(f"Duplicate process in {path}: {label}")
        expression = line[end + 4:]
        validate_expression(expression)
        entries[label] = expression
    return entries


def write_results(path: Path, entries: dict[str, str]) -> None:
    """Atomically append a logical entry: a failed write cannot truncate prior results."""
    lines = []
    for label, expression in entries.items():
        validate_label(label)
        validate_expression(expression)
        lines.append(f"  {json.dumps(label)} -> {expression}")
    content = CACHE_HEADER + "<|\n" + ",\n".join(lines) + "\n|>\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".differential-power-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def results_lock(path: Path, timeout: float):
    """Serialize check/calculate/append, including simultaneous requests for one process.

    The stable lock lives in the system temp directory, not beside the output.
    Leave its inode in place so a third process cannot bypass a waiting writer.
    """
    lock_dir = Path(tempfile.gettempdir()) / "axion-rate-locks"
    lock_dir.mkdir(exist_ok=True)
    lock_path = lock_dir / (hashlib.sha256(str(path.resolve()).encode()).hexdigest() + ".lock")
    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        started = time.monotonic()
        announced = False
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, PermissionError):
                if time.monotonic() - started > timeout:
                    raise TimeoutError("Timed out waiting for another calculation using this results file.")
                if not announced:
                    print("Another calculation is using this file; waiting, then checking saved results again.", flush=True)
                    announced = True
                time.sleep(0.2)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def evaluate(request: dict, args: argparse.Namespace) -> dict:
    helper = HERE / "evaluate_axion_notebook.wls"
    if not helper.is_file():
        raise ValueError(f"Required helper not found: {helper}")
    executable = args.wolframscript or shutil.which("wolframscript")
    if executable is None:
        raise ValueError("wolframscript was not found. Install Wolfram/Mathematica or pass --wolframscript PATH.")
    env = wolfram_environment(args.kernel)
    with tempfile.TemporaryDirectory(prefix="axion-request-") as tmp:
        config = Path(tmp) / "request.json"
        status = Path(tmp) / "status.json"
        request["status_file"] = str(status)
        config.write_text(json.dumps(request), encoding="utf-8")
        log_path = Path(tmp) / "kernel.log"
        with log_path.open("wb") as log, log_path.open("r", encoding="utf-8", errors="replace") as tail:
            proc = subprocess.Popen([executable, "-file", str(helper), str(config)], cwd=HERE,
                                    env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=(os.name == "posix"))
            started = time.monotonic()
            try:
                while proc.poll() is None:
                    chunk = tail.read()
                    if chunk:
                        print(chunk, end="", flush=True)
                    if time.monotonic() - started > args.timeout:
                        raise TimeoutError(f"Calculation timed out after {args.timeout:g} s.")
                    time.sleep(0.2)
            except BaseException:
                stop_process(proc)
                raise
            finally:
                print(tail.read(), end="", flush=True)
        if proc.returncode != 0 or not status.is_file():
            raise ValueError("Wolfram did not complete successfully; the results file was not changed.")
        result = json.loads(status.read_text(encoding="utf-8"))
        if result.get("status") != "success":
            raise ValueError(f"Calculation failed: {result.get('error', 'unknown error')}")
        validate_expression(result["differential_power_inputform"])
        return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=NOTEBOOKS)
    p.add_argument("--level", type=int, nargs=3, metavar=("N", "L", "M"))
    p.add_argument("--initial", type=int, nargs=3, metavar=("N", "L", "M"))
    p.add_argument("--final", type=int, nargs=3, metavar=("N", "L", "M"))
    p.add_argument("--notebook-dir", type=Path, default=HERE)
    p.add_argument("--output", type=Path, default=HERE.parents[2] / "rates_data" / "gw",
                   help="Directory containing the shared differential_power.wl (default: rates_data/gw).")
    p.add_argument("--wolframscript", help="Path to wolframscript if it is not on PATH.")
    p.add_argument("--kernel", help="Explicit path to WolframKernel.")
    p.add_argument("--timeout", type=positive_seconds, default=3600,
                   help="Maximum kernel runtime or lock wait in seconds (default: 3600 each).")
    p.add_argument("--kernels", type=int, default=1, help="1 uses serial evaluation; >1 launches parallel subkernels.")
    for name in ("alpha", "rg", "gn", "occupation", "theta", "phi"):
        p.add_argument(f"--{name}", type=rational, help="Optional value substituted AFTER calculation or cache lookup (console only).")
    return p


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.mode == "annihilation":
            if args.level is None or args.initial is not None or args.final is not None:
                raise ValueError("Annihilation requires --level N L M; do not use --initial/--final.")
            levels = {"level": level(args.level)}
        else:
            if args.initial is None or args.final is None or args.level is not None:
                raise ValueError("Transition requires --initial N L M and --final N L M.")
            levels = {"initial": level(args.initial), "final": level(args.final)}
            if args.initial[0] <= args.final[0]:
                raise ValueError("The transition notebook requires initial n > final n.")
            if args.occupation is not None:
                raise ValueError("--occupation applies only to annihilation; the transition notebook omits occupation factors.")
        if args.kernels < 1:
            raise ValueError("Require --kernels >= 1.")
        for name in ("alpha", "rg", "gn", "occupation"):
            val = getattr(args, name)
            if val is not None and Fraction(int(val[0]), int(val[1])) <= 0:
                raise ValueError(f"--{name} must be positive, matching the notebook assumptions.")
        if args.alpha is not None and Fraction(int(args.alpha[0]), int(args.alpha[1])) >= 1:
            raise ValueError("Use 0 < alpha < 1 for these nonrelativistic notebook calculations.")
        label = process_label(args.mode, levels)
        output = args.output.expanduser().resolve() / "differential_power.wl"
        parameters = {name: getattr(args, name) for name in ("alpha", "rg", "gn", "occupation", "theta", "phi") if getattr(args, name) is not None}
        request = {"mode": args.mode, "levels": levels, "kernels": args.kernels, "parameters": parameters}
        print(f"Process: {label}\nResults file: {output}", flush=True)
        with results_lock(output, args.timeout):
            entries = read_results(output)
            cached = label in entries
            if cached:
                print("Already calculated; using the saved differential power. Notebook evaluation skipped.", flush=True)
                result = {"differential_power_inputform": entries[label]}
                if parameters:
                    print("Evaluating supplied parameters using the saved expression only.", flush=True)
                    request["cached_expression"] = entries[label]
                    result = evaluate(request, args)
            else:
                notebook = args.notebook_dir.expanduser().resolve() / NOTEBOOKS[args.mode]
                if not notebook.is_file():
                    raise ValueError(f"Required notebook not found: {notebook}")
                request["notebook"] = str(notebook)
                print(f"Not yet calculated; running {notebook.name}.", flush=True)
                result = evaluate(request, args)
                # A lock spans lookup and calculation; no other cooperating runner can
                # insert this process or replace prior entries while it is in progress.
                entries[label] = result["differential_power_inputform"]
                write_results(output, entries)
                print(f"Appended {label} in {result['elapsed_seconds']:.2f} s.", flush=True)
        print(f"\ndP/dOmega [{label}] = {result['differential_power_inputform']}")
        if "substituted_value_inputform" in result:
            print(f"\nWith supplied parameters = {result['substituted_value_inputform']}")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted; no incomplete result was saved.", file=sys.stderr)
        return 130
    except TimeoutError as exc:
        print(str(exc), file=sys.stderr)
        return 124
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
