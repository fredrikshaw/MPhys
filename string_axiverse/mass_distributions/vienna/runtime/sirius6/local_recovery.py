"""Advance independent Vienna proposals while Sirius6 is unreachable."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import dynamic_runner as engine
import run_sweep as sweep

BASE = Path(__file__).resolve().parent
RECOVERY = BASE / "local_recovery"
WORK = RECOVERY / "project"


def stage(h):
    folder = WORK / f"h{h:03d}"
    current = sweep.OUT / f"h{h:03d}_geometries.zip"
    if not folder.exists():
        folder.mkdir(parents=True)
        with ZipFile(current) as archive:
            for item in archive.infolist():
                if Path(item.filename).is_absolute() or ".." in Path(item.filename).parts:
                    raise ValueError("Unexpected archived path")
                archive.extract(item, folder)
        counters = sweep.read_json(sweep.OUT / "inputs" / f"h{h:03d}_next_attempts.json", {})
        for index in range(100):
            path = folder / "partial_geometries" / f"polytope_{index:04d}"
            path.mkdir(exist_ok=True)
            # Use a separate range of chain IDs from the paused/unreachable host.
            (path / "dynamic_attempt.txt").write_text(str(counters.get(path.name, 1_000_000)))
        results = RECOVERY / "results" / folder.name
        results.mkdir(parents=True, exist_ok=True)
        source = sweep.OUT / f"h{h:03d}_masses.npz"
        shutil.copyfile(source, results/source.name)
    return folder


def configure():
    engine.ROOT = RECOVERY
    engine.DATA = WORK
    engine.HALT = RECOVERY / "pause_dynamic"
    engine.STATE = RECOVERY / "dynamic_status.json"
    engine.SLOTS = 4
    engine.MAX_PER_QUEUE = 4
    engine.SAMPLE = {str(h):engine.SAMPLE[str(h)] for h in (98,99)}
    engine.PLAN = {"completion":[98],"infill":[99],"previous":{}}
    class RecoveryCase(engine.Case):
        def __init__(self, h):
            super().__init__(h)
            self.logs = Path(tempfile.gettempdir()) / f"massdist-rescue-{os.getuid()}" / self.label
            self.logs.mkdir(parents=True, exist_ok=True)
    engine.Case = RecoveryCase


def main():
    if not sweep.can_write(1_000_000_000):
        raise RuntimeError("Storage guard reached.")
    RECOVERY.mkdir(exist_ok=True)
    for item,target in (("bundle",sweep.BUNDLE),("dynamic_worker.py",BASE/"dynamic_worker.py")):
        link=RECOVERY/item
        if not link.exists():
            link.symlink_to(target, target_is_directory=target.is_dir())
    configure()
    for h in (98,99):
        folder = stage(h)
        engine.PLAN["previous"][str(h)] = json.loads((sweep.OUT/"status.json").read_text())[str(h)]["geometries"]
    asyncio.run(engine.Scheduler().run())


if __name__=="__main__":
    main()
