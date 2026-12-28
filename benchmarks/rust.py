"""Compare the Rust and NumPy backends on full Python decompositions."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from pimf import IMF, SmoothAbs, __version__, _rust

DATA = Path(__file__).parents[1] / "tests" / "data"


def workloads(sizes, fixtures):
    for n in sizes:
        # Same burst and noise as benchmarks/newton.py.
        rng = np.random.default_rng(20261020 + n)
        t = np.arange(n)
        x = (1 + 8 * np.exp(-0.5 * ((t - 0.45 * n) / (0.06 * n)) ** 2)) * np.sin(
            2 * np.pi * 0.018 * t
        )
        x += rng.normal(0, 0.08, n)
        y = (x - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))))
        h = 2 * np.median(np.abs(np.diff(y))) / (0.6745 * np.sqrt(2))
        if n == 2048:
            with np.load(DATA / "newton_reference.npz") as data:
                np.testing.assert_allclose(y, data["bursty_y"], rtol=0, atol=1e-14)
        yield "burst", y, float(h), {"k_max": None, "h_min": 1.5 / n}
    if fixtures:
        with np.load(DATA / "lookup_reference.npz") as data:
            yield "lookup", data["y"], 0.4, {"window_sizes": data["window_sizes"].tolist()}
        with np.load(DATA / "newton_reference.npz") as data:
            y = data["fill_y"]
            yield "fill", y, 0.02, {"k_max": None, "h_min": 1.5 / len(y)}


def compare(actual, expected, solver):
    assert actual.window_sizes == expected.window_sizes
    assert actual.bandwidths == expected.bandwidths
    diffs = {}
    for field in ("imfs", "residual"):
        a, b = getattr(actual, field), getattr(expected, field)
        if solver == "linear":
            assert np.array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)
        diffs[field] = float(np.max(np.abs(a - b)))
    for field in ("iterations", "unconverged_windows", "bisection_fallbacks", "converged"):
        assert [getattr(s, field) for s in actual.stages] == [
            getattr(s, field) for s in expected.stages
        ]
    if solver != "linear":
        for field in ("final_max_delta", "max_abs_score"):
            a = np.array([getattr(s, field) for s in actual.stages])
            b = np.array([getattr(s, field) for s in expected.stages])
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)
            diffs[field] = float(np.max(np.abs(a - b)))
    return diffs


def measure(y, h, schedule, solver, workers, repeats, direct):
    kwargs = dict(workers=workers, on_unconverged="ignore")
    if solver != "linear":
        kwargs.update(contrast=SmoothAbs(h, lookup=not direct), solver=solver)
    models = {name: IMF(backend=name, **kwargs) for name in ("numpy", "rust")}
    lib = _rust.library()
    if solver == "linear" and _rust._linear_mode(lib) is None:
        raise RuntimeError("Rust cannot match this NumPy build's dot product")
    if solver != "linear" and direct and not _rust._direct_matches(lib, h):
        raise RuntimeError("Rust cannot match this NumPy build's direct scores")
    expected = models["numpy"].decompose(y, **schedule)
    diffs = compare(models["rust"].decompose(y, **schedule), expected, solver)
    wall = {name: [] for name in models}
    cpu = {name: [] for name in models}
    for repeat in range(repeats):
        for name in reversed(models) if repeat % 2 else models:
            start_cpu = time.process_time()
            start = time.perf_counter()
            result = models[name].decompose(y, **schedule)
            wall[name].append(time.perf_counter() - start)
            cpu[name].append(time.process_time() - start_cpu)
            errors = compare(result, expected, solver)
            for field, difference in errors.items():
                diffs[field] = max(diffs[field], difference)
            del result
    median = {name: float(np.median(v)) for name, v in wall.items()}
    return {
        "length": len(y),
        "solver": solver,
        "lookup": None if solver == "linear" else not direct,
        "workers": workers,
        "H": h if solver != "linear" else None,
        "window_sizes": expected.window_sizes,
        "iterations": [s.iterations for s in expected.stages],
        "unfinished_stages": sum(not s.converged for s in expected.stages),
        "unfinished_windows": sum(s.unconverged_windows for s in expected.stages),
        "bisections": sum(s.bisection_fallbacks for s in expected.stages),
        "max_abs_differences": diffs,
        "median_seconds": median,
        "median_cpu_seconds": {name: float(np.median(v)) for name, v in cpu.items()},
        "speedup": median["numpy"] / median["rust"],
        "wall_seconds": wall,
        "cpu_seconds": cpu,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 1024, 2048])
    parser.add_argument(
        "--default-schedule", action="store_true", help="use decompose defaults on the burst"
    )
    parser.add_argument("--fixtures", action="store_true", help="also time lookup and fill data")
    parser.add_argument("--direct", action="store_true", help="use SmoothAbs(lookup=False)")
    parser.add_argument("--workers", nargs="+", type=int, default=[1])
    parser.add_argument("--repeats", type=int, default=6)
    solvers = ("linear", "gd", "newton")
    parser.add_argument("--solvers", nargs="+", choices=solvers, default=solvers)
    parser.add_argument("--output", type=Path, default=Path("rust_results.json"))
    args = parser.parse_args()
    if min(args.sizes) < 6 or min(args.workers + [args.repeats]) < 1:
        parser.error("lengths must be at least 6 and workers and repeats must be positive")
    limits = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    report = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pimf": __version__,
            "thread_limits": {name: os.environ.get(name) for name in limits},
        },
        "protocol": {
            "warmups": 1,
            "repeats": args.repeats,
            "burst_schedule": "default" if args.default_schedule else "k_max=None, h_min=1.5/L",
            "order": "alternate Rust and NumPy",
            "timing": "decompose including padding, threading, native calls and output",
            "gd": {"max_iter": 60, "tol": 1e-6},
            "newton": {"max_iter": 100, "tol": 1e-12},
            "on_unconverged": "ignore",
        },
        "cases": [],
    }
    for signal, y, h, schedule in workloads(args.sizes, args.fixtures):
        if signal == "burst" and args.default_schedule:
            schedule = {}
        for solver in args.solvers:
            if signal == "fill" and solver != "newton":
                continue
            for workers in args.workers:
                case = measure(y, h, schedule, solver, workers, args.repeats, args.direct)
                report["cases"].append({"signal": signal, **case})
                times = "  ".join(
                    f"{k} {v * 1000:.3f} ms" for k, v in case["median_seconds"].items()
                )
                print(f"{signal} {len(y)} {solver} workers={workers}  {times}", flush=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
