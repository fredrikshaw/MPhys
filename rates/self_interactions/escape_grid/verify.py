"""Check the published Kerr grid or an independent build. Standard library only."""
import csv
import math
import sys
from collections import Counter
from pathlib import Path

CHANNELS = ("322_322_211_Inf", "322_544_211_Inf", "544_544_211_Inf", "544_544_311_Inf")
MODES = ((2, 1), (3, 1), (3, 2), (5, 4))
TRIPLETS = ((2, 2, 0), (2, 3, 0), (3, 3, 0), (3, 3, 1))


def read_csv(path):
    with path.open() as fh:
        yield from csv.DictReader(fh)


def verify(folder):
    modes = list(read_csv(folder / "modes.csv"))
    data = list(read_csv(folder / "escape.csv"))
    assert len(modes) == len(data) == 48000
    counts = Counter()
    grid = {}
    for base in range(0, len(data), 4):
        spin, ia = divmod(base // 4, 120)
        a, x = spin / 100, (ia + 1) / 100
        omega = []
        for idx, (n, ell) in enumerate(MODES):
            m = modes[base + idx]
            assert (float(m["spin"]), float(m["alpha"]), int(m["n"]), int(m["l"])) == (a, x, n, ell)
            assert 0 <= float(m["residual"]) < 2e-8
            omega.append(complex(float(m["omega_re"]), float(m["omega_im"])))
            assert 0 < omega[-1].real < x and math.isfinite(omega[-1].imag)
        for idx, (i, j, k) in enumerate(TRIPLETS):
            r = data[base + idx]
            key = float(r["spin"]), float(r["alpha"]), r["channel"]
            assert key == (a, x, CHANNELS[idx])
            grid[key] = r
            gap = (omega[i] + omega[j] - omega[k]).real - x
            assert abs(gap - float(r["gap"])) < 1e-14
            v, st, out, fine = (float(r[c]) for c in
                                ("rate", "stationary_rate", "outer_rate", "refined_rate"))
            assert all(math.isnan(z) or math.isfinite(z) and z >= 0 for z in (v, st, out, fine))
            if gap <= 0:
                assert v == st == out == fine == 0
                status = "closed"
            else:
                assert st > 0
                if math.isnan(v):
                    status = "wkb_unavailable"
                elif not int(r["radial_ok"]) or float(r["width_binding"]) >= 0.1:
                    status = "broad_or_distorted"
                elif any(not math.isfinite(z) or abs(z/v-1) > 0.1 for z in (st, out, fine)):
                    status = "sensitive"
                else:
                    status = "stable"
            assert r["status"] == status, key
            counts[status] += 1
    print("Grid", counts)
    refs = list(read_csv(folder / "comparison.csv"))
    assert len(refs) == 147
    for source, expected, tol in (("direct", 64, 1e-5), ("updated", 54, 2e-6), ("legacy", 60, 0.2)):
        diffs = []
        for r in refs:
            if source != "direct" and r["archive"] != source:
                continue
            col = "direct_rate" if source == "direct" else "archive_rate"
            val = float(r[col])
            if math.isnan(val):
                continue
            calculated = float(r["computed_rate"])
            diffs.append(abs(calculated/val - 1))
            key = float(r["spin"]), float(r["alpha"]), r["channel"]
            if key in grid:
                assert abs(float(grid[key]["rate"])/calculated - 1) < 1e-5
        assert len(diffs) == expected and max(diffs) < tol
        print(source, len(diffs), "maximum fractional difference", max(diffs))
    checks = list(read_csv(folder / "convergence.csv"))
    assert len(checks) == 160
    stable = []
    for r in checks:
        ref = grid[float(r["spin"]), float(r["alpha"]), r["channel"]]
        if ref["status"] == "stable":
            stable.append(abs(float(r["dense_rate"])/float(ref["rate"]) - 1))
    assert len(stable) > 50 and max(stable) < 0.001
    print("Dense bound-state test", len(stable), "stable rows, maximum fractional change", max(stable))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain enabled")
    verify(Path(sys.argv[1]))
