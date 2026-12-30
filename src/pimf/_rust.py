"""Optional Rust window fits. A None result requests the NumPy reference fit."""

import sys
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .contrasts import _GRID, _SCORE, _SCORE_DELTA, Quadratic, SmoothAbs
from .kernels import squared_triangle

_DIRECT = np.empty(0)


@cache
def library():
    suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    path = Path(__file__).resolve().with_name("_pimf_rust" + suffix)
    if not path.is_file():
        return None

    import ctypes as ct

    try:
        lib = ct.CDLL(str(path))
    except OSError:
        return None
    # Each slice crosses the ABI as a pointer and its length in doubles.
    windows = np.ctypeslib.ndpointer(float, ndim=2, flags="ALIGNED"), ct.c_size_t
    data = np.ctypeslib.ndpointer(float, ndim=1, flags="C_CONTIGUOUS, ALIGNED"), ct.c_size_t
    output = (
        np.ctypeslib.ndpointer(float, ndim=1, flags="C_CONTIGUOUS, ALIGNED, WRITEABLE"),
        ct.c_size_t,
    )
    lib.pimf_linear.argtypes = (*windows, *data, ct.c_uint32, *output)
    lib.pimf_direct.argtypes = (*data, ct.c_double, *output, *output)
    lib.pimf_fit.argtypes = (
        *windows,
        ct.c_uint64,
        *data,
        *data,
        ct.c_double,
        ct.c_double,
        ct.c_uint64,
        ct.c_double,
        ct.c_uint32,
        *output,
        *output,
    )
    for function in (lib.pimf_linear, lib.pimf_direct, lib.pimf_fit):
        function.restype = ct.c_int32
    return lib


def _check(status):
    if status != 1:
        raise RuntimeError("Rust library rejected the fit arguments")


@cache
def _linear_mode(lib):
    # NumPy builds vary in whether the strided dot product contracts a*b+c.
    samples = np.arange(-32.0, 67.0) / 13.0
    windows = sliding_window_view(samples, 65)
    weights = squared_triangle.weights(65)
    expected = windows @ weights
    out = np.empty_like(expected)
    for mode in (1, 0):
        _check(lib.pimf_linear(windows, samples.size, weights, 65, mode, out, out.size))
        if np.array_equal(out, expected):
            return mode
    return None


@lru_cache(maxsize=8)
def _direct_matches(lib, h):
    # Scalar exp and NumPy's vectorized exp can round differently.
    if h < np.finfo(float).tiny or not np.isfinite(8.0 * h):
        return False
    with np.errstate(under="ignore"):
        r = _GRID * h
    scores, slopes = np.empty_like(r), np.empty_like(r)
    _check(lib.pimf_direct(r, r.size, h, scores, r.size, slopes, r.size))
    contrast = SmoothAbs(h, lookup=False)
    with np.errstate(all="ignore"):
        return np.array_equal(scores, contrast.psi(r)) and np.array_equal(
            slopes, contrast.psi_prime(r)
        )


@lru_cache(maxsize=4)
def _table(h):
    with np.errstate(over="ignore", under="ignore"):
        slope = (256.0 * _SCORE_DELTA) / h
    table = np.column_stack((_SCORE, _SCORE_DELTA, slope)).ravel()
    table.setflags(write=False)
    return table


def fit(lib, windows, weights, contrast, solver, max_iter, tol):
    n, width = windows.shape
    if (
        type(contrast) not in (Quadratic, SmoothAbs)
        or type(weights) is not np.ndarray
        or type(windows) is not np.ndarray
        or weights.dtype != float
        or windows.dtype != float
    ):
        return None
    if weights.shape != (width,):
        raise ValueError("expected one weight per sample in a window")
    if type(contrast) is Quadratic:
        mode = _linear_mode(lib)
        if (
            mode is None
            or "solve" in vars(contrast)
            or n == 1
            or width == 1
            or windows.strides != (8, 8)
            or not windows.flags.aligned
            or not weights.flags.c_contiguous
            or not weights.flags.aligned
        ):
            return None
        out = np.empty(n)
        status = lib.pimf_linear(windows, n + width - 1, weights, width, mode, out, n)
        _check(status)
        if not np.all(np.isfinite(out)):
            return None
        return out, 1, float("nan"), 0, 0, float("nan")

    if (
        not vars(contrast).keys() <= {"H", "lookup"}
        or type(tol) not in (int, float, np.float16, np.float32, np.float64)
        or max_iter >= 2**64
        or (not contrast.lookup and not _direct_matches(lib, contrast.H))
    ):
        return None

    newton = solver == "newton"
    step = 0.0
    if newton:
        positive = np.flatnonzero(weights > 0)
        if not positive.size:
            raise ValueError("Newton needs positive weights")
        # Keep overlapping rows as views unless the support has holes.
        start, end = positive[0], positive[-1] + 1
        keep = slice(start, end) if end - start == len(positive) else positive
        windows, weights = windows[:, keep], weights[keep]
    else:
        curvature = contrast.curvature()
        if not np.isfinite(curvature) or curvature <= 0:
            raise ValueError("contrast curvature must be finite and positive")
        with np.errstate(over="ignore"):
            step = 0.95 / curvature
        if not np.isfinite(step):
            return None
    weights = weights / weights.sum()
    if windows.strides == (8, 8) and windows.flags.aligned:
        stride = 1
    else:
        windows = np.require(windows, dtype=float, requirements=("C", "A"))
        stride = len(weights)
    sample_len = (n - 1) * stride + len(weights)
    table = _table(contrast.H) if contrast.lookup else _DIRECT
    out, stats = np.empty(n), np.empty(5)
    status = lib.pimf_fit(
        windows,
        sample_len,
        stride,
        weights,
        len(weights),
        table,
        table.size,
        contrast.H,
        step,
        max_iter,
        tol,
        newton,
        out,
        n,
        stats,
        stats.size,
    )
    if status == -1:
        # Nonfinite intermediates and rounding-sensitive median ties need NumPy.
        return None
    _check(status)
    return out, int(stats[0]), float(stats[1]), int(stats[2]), int(stats[3]), float(stats[4])
