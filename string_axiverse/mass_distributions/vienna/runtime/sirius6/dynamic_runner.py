"""Sirius6: two equal sets of slots, reassigned after each geometry or solve."""
import asyncio
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fcntl
import hashlib
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import shutil
import socket
import sys
import time
import traceback

import numpy as np
import publish
from snapshot import write_snapshot
from massdist_array import OPTIONS, atomic_write

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "project"
HALT = ROOT / "pause_dynamic"
STATE = ROOT / "dynamic_status.json"
LOCK = ROOT / "runner.lock"
PLAN = json.loads((ROOT / "dynamic_queue.json").read_text())
MAX_PER_QUEUE = len(os.sched_getaffinity(0)) // 2 if hasattr(os, "sched_getaffinity") else os.cpu_count() // 2
SLOTS = min(PLAN["workers_per_queue"], MAX_PER_QUEUE)
SAMPLE = PLAN["sample_sha256"]
SNAPSHOTS = ThreadPoolExecutor(max_workers=1)
MAX_MISSES = 3


def stamp(path, data):
    publish._write_json(path, data)


def settings(folder, h):
    source = json.loads((folder / "sample_source.json").read_text())
    sample = json.loads((folder / "polytopes.json").read_text())
    digest = hashlib.sha256(json.dumps(sample["vertices"], separators=(",", ":")).encode()).hexdigest()
    if (source["catalogue"] != "Kreuzer–Skarke Vienna query" or source["limit"] != 800
            or digest != SAMPLE[str(h)] or len(sample["vertices"]) != 100
            or sample["request"] != dict(h11=h, limit=100, seed=0, source=None)):
        raise ValueError(f"Inconsistent input for h11={h}")
    expected = dict(h11=h, polytopes=100, triangulations=10, precision_dps=140,
                    planck_mass_ev=2.435e27, kinetic_mass_factor=0.5, W0=1.0, seed=0,
                    cytools=version("cytools"), geometry_options=OPTIONS, sample_sha256=digest,
                    preparation_sha256=hashlib.sha256((ROOT/"bundle/massdist_array.py").read_bytes()).hexdigest(),
                    code_sha256=hashlib.sha256((ROOT/"bundle/MassDist.py").read_bytes()).hexdigest())
    path = folder / "manifest.json"
    if not path.exists():
        stamp(path, dict(expected, group_size=100, source=source["catalogue"]))
    metadata = json.loads(path.read_text())
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Settings mismatch at h11={h}")
    return metadata


def solve(path, metadata):
    return publish._solve_one(path, metadata, 900)


def read_counts(folder):
    return [len(list((folder / "partial_geometries" / f"polytope_{i:04d}").glob("triangulation_*.npz")))
            for i in range(100)]


class Case:
    def __init__(self, h):
        self.h = h
        self.folder = DATA / f"h{h:03d}"
        self.meta = settings(self.folder, h)
        self.label = self.folder.name
        self.logs = self.folder / "geometry_logs"
        self.logs.mkdir(exist_ok=True)
        self.saved = read_counts(self.folder)
        self.targets = [10] * 100
        self.busy = [0] * 100
        self.misses = [0] * 100
        self.chains = [0] * 100
        self.pending = deque()
        self.solving = 0
        self.masses = {}
        self.errors = {}
        self.examined = set()
        self.certificates = {}
        self.last_update = time.monotonic()
        self.writing = None
        self.last_size = PLAN["previous"].get(str(h), 0)
        self.finished = False
        self.retry_after = 0.0
        self.pass_number = 1
        latest = ROOT / "snapshots" / self.label / "latest.json"
        cache = ROOT / "results" / self.label
        if latest.exists():
            record = json.loads(latest.read_text())
            self.last_size = record["geometries"]
            cache = latest.parent / record["generation"]
        self.masses = publish._previous_masses(cache, h, self.meta)
        self.old = {p.relative_to(self.folder).as_posix() for p in publish._checkpoint_paths(self.folder)}
        if not self.masses.keys() <= self.old or len(self.old) < self.last_size:
            raise RuntimeError(f"Missing previously saved checkpoints for {self.label}")
        self.pending.extend(sorted(self.old - self.masses.keys()))
        rng = np.random.default_rng(0)
        self.seeds = [int(rng.integers(2**32)) for _ in range(100)]
        for i in range(100):
            self.directory(i).mkdir(parents=True, exist_ok=True)
            counter = self.directory(i)/"dynamic_attempt.txt"
            self.chains[i] = int(counter.read_text()) if counter.exists() else int(self.saved[i] > 0)
            if self.h <= 9 and self.saved[i] < 10:
                self.read_certificate(i)
        print(f"{self.label}: restored {sum(self.saved)} geometries and {len(self.masses)} mass blocks", flush=True)

    def directory(self, i):
        return self.folder / "partial_geometries" / f"polytope_{i:04d}"

    def read_certificate(self, i):
        path = self.directory(i) / "frst_certificate.json"
        if path.exists():
            proof = json.loads(path.read_text())
            ids = set(proof["frst_ids"])
            saved = {p.stem.removeprefix("triangulation_") for p in self.directory(i).glob("triangulation_*.npz")}
            if (proof["sample_sha256"] != self.meta["sample_sha256"] or proof["polytope"] != i
                    or not 0 < len(ids) < 10 or not saved <= ids):
                raise ValueError("Inconsistent enumeration certificate")
            self.targets[i] = len(ids)
            self.certificates[i] = proof
            self.examined.add(i)

    def next_job(self, lane, last):
        if self.pending:
            self.solving += 1
            return self, "mass", self.pending.popleft(), lane
        choices = [i for i in range(100) if self.misses[i] < MAX_MISSES and
                   self.saved[i] + self.busy[i] < self.targets[i]]
        if not choices:
            return None
        if self.h <= 9:
            for i in choices:
                if i not in self.examined and not self.busy[i]:
                    self.busy[i] += 1
                    return self, "enumerate", i, lane
            choices = [i for i in choices if i in self.examined]
            if not choices:
                return None
        if last and last[0] == self.h and last[1] in choices:
            i = last[1]
        else:
            i = min(choices, key=lambda x:(self.busy[x], self.misses[x], self.saved[x], x))
        self.busy[i] += 1
        return self, "draw", i, lane

    def chain_seed(self, i):
        n = self.chains[i]
        self.chains[i] += 1
        atomic_write(self.directory(i)/"dynamic_attempt.txt",
                     lambda stream: stream.write(str(n + 1).encode()))
        seed = self.seeds[i] if n == 0 else int(np.random.SeedSequence(
            [self.seeds[i], 20261216, n]).generate_state(1)[0])
        return seed, (0.01, 0.03, 0.06)[n % 3], n

    def exhausted(self):
        return not self.pending and not self.solving and not any(self.busy) and all(
            n >= t or fails >= MAX_MISSES for n, t, fails in zip(self.saved, self.targets, self.misses))

    def retry_unfinished(self):
        """Reopen a partial case after a bounded pass, retaining every committed geometry."""
        if not self.finished or self.writing or len(self.masses) == sum(self.targets):
            return
        if not self.retry_after:
            self.retry_after = time.monotonic() + 120
        if time.monotonic() < self.retry_after:
            return
        self.pass_number += 1
        self.retry_after = 0
        self.misses = [0] * 100
        self.finished = False
        self.examined = set(self.certificates)
        self.pending.extend(sorted(self.errors))
        self.errors.clear()
        print(f"{self.label}: retry pass {self.pass_number}", flush=True)

    def publish_if_needed(self, final=False):
        if self.writing is not None:
            if not self.writing.done():
                return
            result = self.writing.result()
            self.last_size = result["geometries"]
            self.last_update = time.monotonic()
            self.writing = None
            print("Published", self.h, self.last_size, result["generation"], flush=True)
        if self.finished:
            return
        count = len(self.masses)
        enough = count >= self.last_size + 200 or time.monotonic() - self.last_update >= 1200
        changed = count > self.last_size
        certified = any(n < 10 for n in self.targets)
        if final and (not changed and not certified or not self.old <= self.masses.keys()):
            self.finished = True
            return
        if not self.old <= self.masses.keys() or not count:
            return
        if not final and (not enough or not changed or self.h <= 9):
            return
        if self.h <= 9:
            rows = [dict(polytope=i, saved=self.saved[i], target=self.targets[i],
                         eligible=self.targets[i] if i in self.certificates else None,
                         certificate=self.certificates.get(i)) for i in range(100)]
            stamp(self.folder/"triangulation_coverage.json", rows)
        if self.errors:
            stamp(self.folder/"mass_errors.json", self.errors)
        self.writing = SNAPSHOTS.submit(write_snapshot, ROOT, self.folder, self.h,
                                        self.masses.copy(), self.targets.copy())
        if final:
            self.finished = True

    def info(self):
        return dict(h=self.h, saved=sum(self.saved), solved=len(self.masses),
                    represented=sum(v>0 for v in self.saved), active=sum(self.busy)+self.solving,
                    target=sum(self.targets), published=self.last_size, finished=self.finished,
                    mass_errors=len(self.errors), stalled=sum(v>=MAX_MISSES for v in self.misses),
                    pass_number=self.pass_number)


class Worker:
    def __init__(self):
        self.proc = None
        self.key = None
        self.log = None

    async def close(self):
        if self.proc is not None:
            if self.proc.returncode is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(self.proc.wait(), 8)
                except asyncio.TimeoutError:
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await self.proc.wait()
            self.proc = None
        if self.log is not None:
            self.log.close()
            self.log = None
        self.key = None

    async def start(self, case, index, kind):
        await self.close()
        seed, step, n = case.chain_seed(index)
        self.log = (case.logs/f"polytope_{index:04d}_dynamic_{n:04d}.log").open("a")
        args = [sys.executable, "-u"]
        if kind == "enumerate":
            args.extend([str(ROOT/"small_completion.py"), str(case.folder), str(index)])
        else:
            args.extend([str(ROOT/"dynamic_worker.py"), str(case.folder), str(index), str(seed), str(step)])
        self.proc = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.PIPE,
                    stdout=self.log if kind == "enumerate" else asyncio.subprocess.PIPE,
                    stderr=self.log, start_new_session=True)
        self.key = (case.h, index)

    async def generate(self, case, i, kind):
        if self.key != (case.h, i) or kind == "enumerate":
            await self.start(case, i, kind)
        if kind == "enumerate":
            await asyncio.wait_for(self.proc.wait(), timeout=600)
            return
        self.proc.stdin.write(b"next\n")
        await self.proc.stdin.drain()
        seconds = max(600, case.h * (20 if case.h>=80 else 10))
        line = await asyncio.wait_for(self.proc.stdout.readline(), seconds)
        if not line:
            raise BrokenPipeError("Chain exited before returning a candidate")
        reply = json.loads(line)
        if reply["status"] == "eof":
            raise BrokenPipeError(reply.get("error", "Sampler exhausted"))
        if reply["status"] != "ok":
            raise RuntimeError(reply.get("error", reply["status"]))
        source = Path(reply["path"])
        identity = reply["identity"]
        if source.parent != case.folder/".pending" or not re.fullmatch("[a-f0-9]{64}", identity):
            raise ValueError("Unexpected geometry path or ID")
        target = case.directory(i)/f"triangulation_{identity}.npz"
        try:
            if case.saved[i] >= case.targets[i]:
                return
            os.link(source, target)
            case.saved[i] += 1
            case.misses[i] = 0
            case.pending.append(target.relative_to(case.folder).as_posix())
        finally:
            source.unlink(missing_ok=True)

    async def perform(self, job, pool):
        case, kind, item, _ = job
        if kind == "mass":
            try:
                values, error = await asyncio.get_running_loop().run_in_executor(
                    pool, solve, case.folder/item, case.meta)
                if error or np.shape(values) != (case.h,):
                    case.errors[item] = error or "Invalid mode count"
                else:
                    case.masses[item] = values
            finally:
                case.solving -= 1
            return
        i = item
        try:
            await self.generate(case, i, kind)
        except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as exc:
            case.misses[i] += 1
            if self.log is not None:
                print(type(exc).__name__, str(exc), file=self.log, flush=True)
            if isinstance(exc, (OSError, asyncio.TimeoutError)) or case.misses[i] >= MAX_MISSES or (
                    self.proc is not None and self.proc.returncode is not None):
                await self.close()
        finally:
            case.busy[i] -= 1
            if kind == "enumerate":
                old = case.saved[i]
                paths = list(case.directory(i).glob("triangulation_*.npz"))
                case.saved[i] = len(paths)
                for path in paths:
                    name = path.relative_to(case.folder).as_posix()
                    if name not in case.masses and name not in case.pending and name not in case.old:
                        case.pending.append(name)
                case.examined.add(i)
                case.read_certificate(i)
                if case.saved[i] > old:
                    case.misses[i] = 0
                await self.close()
            elif case.saved[i] >= case.targets[i]:
                await self.close()


class Scheduler:
    def __init__(self):
        self.cases = {}
        self.active = Counter()
        self.stopping = False
        self.lanes = ("completion", "infill")
        self.per_queue = SLOTS

    def refresh_capacity(self):
        # A lower allocation drains slots after the current geometry is saved.
        path = ROOT / "worker_limit.json"
        if path.is_file():
            limit = json.loads(path.read_text())["workers_per_queue"]
            if type(limit) is int and 1 <= limit <= MAX_PER_QUEUE:
                self.per_queue = limit

    def choose(self, lane, last):
        for h in PLAN[lane]:
            if h not in self.cases:
                self.cases[h] = Case(h)
            case = self.cases[h]
            if case.finished:
                continue
            job = case.next_job(lane, last)
            if job is not None:
                return job
        return None

    def retries(self, lane):
        # Keep the three replacement samples ahead of any other new cases.
        # Retry their gaps promptly while any slots left over continue infill.
        for h in PLAN[lane]:
            case = self.cases.get(h)
            if case is None:
                break
            if lane == "infill" and h not in (10, 15, 25) and len(self.cases) < len(SAMPLE):
                break
            case.retry_unfinished()

    async def slot(self, home, pool, index):
        chain = Worker()
        other = "infill" if home == "completion" else "completion"
        try:
            while not self.stopping:
                if index >= self.per_queue:
                    await chain.close()
                    await asyncio.sleep(2)
                    continue
                job = self.choose(home, chain.key) or self.choose(other, chain.key)
                if job is None:
                    await chain.close()
                    await asyncio.sleep(1)
                    continue
                self.active[job[3]] += 1
                try:
                    await chain.perform(job, pool)
                finally:
                    self.active[job[3]] -= 1
        finally:
            await chain.close()

    def record(self, stage):
        stamp(STATE, {"state":stage, "pid":os.getpid(), "time":time.time(),
                      "capacity":self.per_queue * 2, "active":dict(self.active),
                      "cases":{str(h): c.info() for h,c in self.cases.items()}})

    async def run(self):
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, HALT.touch)
        self.refresh_capacity()
        with ProcessPoolExecutor(max_workers=MAX_PER_QUEUE*2, mp_context=multiprocessing.get_context("spawn")) as pool:
            slots = [asyncio.create_task(self.slot(lane,pool,i)) for lane in self.lanes for i in range(MAX_PER_QUEUE)]
            try:
                while not HALT.exists():
                    self.refresh_capacity()
                    for task in slots:
                        if task.done():
                            task.result()
                            raise RuntimeError("A work slot stopped unexpectedly")
                    for case in list(self.cases.values()):
                        case.publish_if_needed(case.exhausted())
                    for lane in self.lanes:
                        self.retries(lane)
                    self.record("running")
                    if shutil.disk_usage(ROOT).free < 25 * 1024**3:
                        raise OSError("Disk space guard reached")
                    if len(self.cases)==len(SAMPLE) and all(c.finished and c.writing is None
                            and len(c.masses) == sum(c.targets) for c in self.cases.values()):
                        break
                    await asyncio.sleep(5)
            finally:
                self.stopping = True
                for task in slots:
                    task.cancel()
                await asyncio.gather(*slots, return_exceptions=True)
                for case in self.cases.values():
                    if case.writing is not None:
                        case.writing.result()
                self.record("paused" if HALT.exists() else "finished")


if __name__ == "__main__":
    if socket.gethostname().split(".")[0] != "sirius6":
        raise RuntimeError("Use the Sirius6 environment")
    with (ROOT/"runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            asyncio.run(Scheduler().run())
        except Exception:
            traceback.print_exc()
            raise
