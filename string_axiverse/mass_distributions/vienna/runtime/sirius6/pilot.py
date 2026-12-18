"""Probe the production sampler and solve a reference checkpoint on Sirius6."""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np
from publish import _solve_one
from massdist_array import atomic_write

root = Path(__file__).resolve().parent
pilot = root / "pilot"
assert socket.gethostname().split(".")[0] == "sirius6"
command = [sys.executable, str(root / "bundle/massdist_array.py"), "prepare",
           "--output", str(pilot), "--h11", "10", "--polytopes", "1",
           "--workers", "1", "--triangulations", "1", "--group-size", "1",
           "--dps", "140", "--attempt-seconds", "90"]
subprocess.run(command, check=True, timeout=360)
plan = json.loads((pilot / "manifest.json").read_text())
checkpoint, = list(pilot.glob("partial_geometries/*/triangulation_*.npz"))
modes, error = _solve_one(checkpoint, plan, 120)
if error or len(modes) != 10 or not np.any(np.isfinite(modes) & (modes > 0)):
    raise RuntimeError(error or "Pilot did not produce a physical mass")
reference = pilot / "reference.npz"
control, error = _solve_one(reference, plan, 180)
if error or len(control) != 100 or not np.any(np.isfinite(control) & (control > 0)):
    raise RuntimeError(error or "Saved matrix control failed")
target = pilot / "pilot_result.npz"
atomic_write(target, lambda stream: np.savez_compressed(
    stream, masses_ev=modes, h100_control_ev=control, h11=10,
    sample_sha256=plan["sample_sha256"], precision_dps=plan["precision_dps"],
    planck_mass_ev=plan["planck_mass_ev"], kinetic_mass_factor=plan["kinetic_mass_factor"],
    geometry_id=checkpoint.stem, host=socket.gethostname()))
print("Pilot OK", int(np.isfinite(modes).sum()), "finite pilot masses and",
      int(np.isfinite(control).sum()), "finite control modes")
print("SHA256", hashlib.sha256(target.read_bytes()).hexdigest())
