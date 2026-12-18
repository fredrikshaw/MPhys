"""Publish one durable mass-spectrum case into the shared sweep outputs."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
import signal
import tempfile
import zipfile

import numpy as np


STORAGE_CAP = 20_000_000_000


@contextmanager
def _temporary(target):
    fd, name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=target.suffix, dir=target.parent)
    os.close(fd)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _write_text(path, text):
    with _temporary(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)


def _write_json(path, data):
    _write_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@contextmanager
def _lock(out):
    with (out / ".publication.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _checkpoint_paths(run):
    return sorted((run / "partial_geometries").glob("polytope_*/triangulation_*.npz"))


def _disk_total(out):
    size = 0
    for directory, _, filenames in os.walk(out):
        for name in filenames:
            path = Path(directory) / name
            try:
                size += path.lstat().st_size
            except FileNotFoundError:
                continue
    return size


def archive_case(out: Path, run: Path, h: int) -> Path:
    """Replace a geometry archive only when its saved checkpoint set is retained."""
    out, run = Path(out), Path(run)
    target = out / f"h{h:03d}_geometries.zip"
    checkpoints = _checkpoint_paths(run)
    checkpoint_names = {path.relative_to(run).as_posix() for path in checkpoints}
    members = [path for path in checkpoints]
    members.extend((run / "partial_geometries").glob("polytope_*/next_attempt.txt"))
    members.extend(path for path in (run / "geometry_logs").rglob("*.log") if path.is_file())
    for name in ("manifest.json", "polytopes.json", "sample_source.json",
                 "triangulation_coverage.json", "prepare.log", "mass_errors.json"):
        path = run / name
        if path.is_file():
            members.append(path)

    with _lock(out):
        if target.exists():
            with zipfile.ZipFile(target) as existing:
                infos = {info.filename: info for info in existing.infolist()}
                old_checkpoints = {name for name in infos if name.startswith("partial_geometries/")
                                   and Path(name).name.startswith("triangulation_") and name.endswith(".npz")}
                if old_checkpoints - checkpoint_names:
                    raise ValueError(f"Restore the archived checkpoints for h11={h} before publishing this run.")
                if old_checkpoints == checkpoint_names:
                    current = {path.relative_to(run).as_posix(): path for path in members}
                    if set(infos) == set(current) and all(current[name].stat().st_size == info.file_size
                                                         for name, info in infos.items()):
                        return target
        estimate = sum(path.stat().st_size + 2048 for path in members) + 4096
        if _disk_total(out) + estimate > STORAGE_CAP or shutil.disk_usage(out).free < estimate:
            raise OSError(f"Storage limit would be reached by the archive for h11={h}.")
        with _temporary(target) as temporary:
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                for path in sorted(members):
                    archive.write(path, path.relative_to(run).as_posix())
            with zipfile.ZipFile(temporary) as archive:
                damaged = archive.testzip()
                if damaged is not None or not checkpoint_names <= set(archive.namelist()):
                    raise OSError(f"Archive verification failed for h11={h}: {damaged}")
            if _disk_total(out) > STORAGE_CAP:
                raise OSError(f"Storage limit reached while archiving h11={h}.")
            temporary.replace(target)
    return target


def _time_limit(signum, frame):
    raise TimeoutError("Individual mass solve exceeded its time limit")


def _solve_one(path, settings, timeout):
    from MassDistMath import multiprecision_masses

    previous = signal.signal(signal.SIGALRM, _time_limit)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with np.load(path, allow_pickle=False) as data:
            masses = multiprecision_masses(
                data["q"], data["tau"], data["metric"], data["volume"].item(),
                settings["planck_mass_ev"], W0=settings["W0"], dps=settings["precision_dps"],
                divisor_volumes=data.get("precise"),
            )
        return masses, None
    except (ArithmeticError, OSError, TypeError, ValueError, KeyError) as error:
        return None, f"{type(error).__name__}: {error}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _previous_masses(out, h, settings):
    path = out / f"h{h:03d}_masses.npz"
    if not path.exists():
        return {}
    try:
        with np.load(path, allow_pickle=False) as previous:
            keys = ("sample_sha256", "precision_dps", "planck_mass_ev", "kinetic_mass_factor", "W0")
            if not all(previous[key].item() == settings[key] for key in keys):
                return {}
            modes = previous["masses_ev"].reshape((-1, h))
            return dict(zip(previous["checkpoint_paths"].tolist(), modes, strict=True))
    except (KeyError, OSError, ValueError):
        return {}


class _SiriusArrayReader(pickle.Unpickler):
    """Load the existing array-only Sirius result with a restricted class list."""

    def find_class(self, module, name):
        if (module, name) in {("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
                              ("numpy", "dtype")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unsupported Sirius pickle class: {module}.{name}")


def _plot_inputs(out, status):
    paths = {int(h): (out / row["mass_file"], bool(row.get("status") != "complete"), row)
             for h, row in status.items() if row.get("mass_file")}
    for h, (path, partial, row) in sorted(paths.items()):
        if not path.is_file():
            raise FileNotFoundError(f"Missing mass data for h11={h} at {path}")
        if path.suffix == ".pkl":
            with path.open("rb") as stream:
                masses = np.asarray(_SiriusArrayReader(stream).load())
            geometries, polytopes = None, row["represented_polytopes"]
        else:
            with np.load(path, allow_pickle=False) as data:
                masses = data["masses_ev"]
                geometries = int(data["geometries_per_polytope"].sum())
                polytopes = int(data["polytopes"]) if "polytopes" in data else row["represented_polytopes"]
        yield h, masses.ravel(), partial, geometries, polytopes


def _render_plot(out, status, destination=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FormatStrFormatter
    from scipy.ndimage import gaussian_filter1d

    destination = out if destination is None else Path(destination)
    destination.mkdir(exist_ok=True, parents=True)
    samples = list(_plot_inputs(out, status))
    if not samples:
        return
    edges = np.linspace(-33, math.log10(2.435e27), 1201)
    widths = np.diff(edges)
    centers = (edges[:-1] + edges[1:]) / 2
    norm = Normalize(1, max(100, max(h for h, *_ in samples)))
    cmap = matplotlib.colormaps["inferno_r"]
    metrics = {}
    with plt.rc_context({"font.family": "cmr10", "mathtext.fontset": "cm", "font.size": 10,
                         "axes.formatter.use_mathtext": True}):
        fig, ax = plt.subplots(figsize=(9.3, 5.2), layout="constrained")
        try:
            for h, masses, partial, geometries, polytopes in samples:
                positive = masses[np.isfinite(masses) & (masses > 0)]
                counts, _ = np.histogram(np.log10(positive), bins=edges)
                total = int(counts.sum())
                if not total:
                    continue
                density = counts / (total * widths)
                density = gaussian_filter1d(density, 2 / widths[0], mode="constant")
                density /= np.dot(density, widths)
                peak = density.argmax()
                ax.plot(centers, density, color=cmap(norm(h)), lw=1.3,
                        linestyle="--" if partial else "-")
                metrics[str(h)] = {
                    "polytopes": polytopes, "geometries": geometries,
                    "finite_positive_modes": len(positive), "modes_within_cutoffs": total,
                    "peak_log10_ev": float(centers[peak]), "peak_density": float(density[peak]),
                    "partial": partial,
                }
            if not metrics:
                return
            ax.set(xlabel=r"$\log_{10}(m_a/\mathrm{eV})$", ylabel="Probability density per decade",
                   xlim=(-33, 30), ylim=(0, 0.08))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                         label=r"$h^{1,1}$", pad=0.05)
            for suffix in ("png", "pdf"):
                target = destination / f"spectrum.{suffix}"
                with _temporary(target) as temporary:
                    fig.savefig(temporary, dpi=180)
                    temporary.replace(target)
            _write_json(destination / "spectrum_metrics.json", metrics)
            _update_comparison(destination, metrics)
        finally:
            plt.close(fig)


def _update_comparison(destination, metrics):
    path = destination / "figure4_comparison.md"
    if not path.is_file():
        return
    history = path.read_text(encoding="utf-8").split("\n## Continuation", 1)[0]
    lines = [
        "## Continuation",
        "",
        "Dashed curves show partial samples. For small Hodge numbers the target is up to ten eligible",
        "triangulations per sampled polytope.",
        "",
        "| Hodge number | Polytopes represented | Geometries | Peak log₁₀(m/eV) | Peak density per decade |",
        "|---:|---:|---:|---:|---:|",
    ]
    for h, row in metrics.items():
        geometries = "—" if row["geometries"] is None else f'{row["geometries"]:,}'
        lines.append(f'| {h} | {row["polytopes"]} | {geometries} | {row["peak_log10_ev"]:.2f} | {row["peak_density"]:.4f} |')
    _write_text(path, history.rstrip() + "\n\n" + "\n".join(lines) + "\n")


def record_status(out: Path, h: int, fields: dict) -> dict:
    """Merge one row while preserving all other cases and existing artifact fields."""
    out = Path(out)
    with _lock(out):
        status_path = out / "status.json"
        status = _read_json(status_path)
        row = status.setdefault(str(h), {})
        row.update(fields)
        _write_json(status_path, status)
        return row.copy()


def publish_error(out: Path, h: int, error) -> dict:
    return record_status(out, h, {"last_error": str(error)})


def publish_case(out: Path, run: Path, h: int, target_counts: list[int], workers: int) -> dict:
    """Archive the current geometry set and solve and publish its available modes."""
    out, run = Path(out), Path(run)
    settings = _read_json(run / "manifest.json")
    targets = np.asarray(target_counts, dtype=int)
    if (settings["h11"] != h or settings["precision_dps"] != 140
            or settings["planck_mass_ev"] != 2.435e27 or settings["kinetic_mass_factor"] != 0.5
            or targets.shape != (settings["polytopes"],) or np.any(targets < 0)):
        raise ValueError(f"Invalid manifest or geometry targets for h11={h}.")
    by_name = {path.relative_to(run).as_posix(): path for path in _checkpoint_paths(run)}
    archive_case(out, run, h)
    masses = {name: values for name, values in _previous_masses(out, h, settings).items()
              if name in by_name}
    pending = {name: path for name, path in by_name.items() if name not in masses}
    errors = {}
    if pending:
        timeout = float(os.environ.get("MASSDIST_MASS_TIMEOUT", "900"))
        with ProcessPoolExecutor(max_workers=min(workers, len(pending)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {pool.submit(_solve_one, path, settings, timeout): name
                    for name, path in pending.items()}
            for future in as_completed(jobs):
                name = jobs[future]
                try:
                    values, error = future.result()
                    if error or np.shape(values) != (h,):
                        errors[name] = error or f"Expected {h} mass modes."
                    else:
                        masses[name] = values
                except (ArithmeticError, OSError, TypeError, ValueError, KeyError) as error:
                    errors[name] = f"{type(error).__name__}: {error}"
    if errors:
        _write_json(run / "mass_errors.json", errors)
    else:
        (run / "mass_errors.json").unlink(missing_ok=True)
    names = sorted(masses)
    indices = [int(Path(name).parent.name.split("_")[-1]) for name in names]
    counts = np.bincount(indices, minlength=len(targets))
    filename = f"h{h:03d}_masses.npz"
    row = {
        "status": "complete" if np.array_equal(counts, targets) else "partial",
        "geometries": len(names), "saved_geometries": len(by_name),
        "target_geometries": int(targets.sum()), "represented_polytopes": int(np.count_nonzero(counts)),
        "requested_polytopes": len(targets),
    }
    if errors:
        row["mass_errors"] = len(errors)
    with _lock(out):
        status_path = out / "status.json"
        status = _read_json(status_path)
        current = status.get(str(h), {})
        if (len(names) < current.get("geometries", 0) and current.get("mass_file")
                and (out / current["mass_file"]).exists()):
            retained = current.copy()
            retained.update({"saved_geometries": len(by_name), "last_error": "Previous spectrum retained after mass-solve regressions."})
            if errors:
                retained["mass_errors"] = len(errors)
            status[str(h)] = retained
            _write_json(status_path, status)
            return retained
        if names:
            row["mass_file"] = filename
            target = out / filename
            with _temporary(target) as temporary:
                np.savez_compressed(
                    temporary, masses_ev=np.concatenate([masses[name] for name in names]),
                    h11=h, polytopes=row["represented_polytopes"], geometries_per_polytope=counts,
                    checkpoint_paths=np.asarray(names), precision_dps=settings["precision_dps"],
                    planck_mass_ev=settings["planck_mass_ev"], kinetic_mass_factor=settings["kinetic_mass_factor"],
                    W0=settings["W0"], cone_scale=1, sample_sha256=settings["sample_sha256"],
                )
                if _disk_total(out) > STORAGE_CAP:
                    raise OSError(f"Storage limit reached while saving masses for h11={h}.")
                temporary.replace(target)
        status[str(h)] = row
        _write_json(status_path, status)
        if names:
            _render_plot(out, status)
    return row
