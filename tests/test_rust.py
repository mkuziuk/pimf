"""Public backend selection and Rust parity with the research and NumPy fits."""

from pathlib import Path

import numpy as np
import pytest

from pimf import IMF, Quadratic, SmoothAbs, _rust, epanechnikov, squared_triangle, triangle, uniform
from pimf._newton import _newton_fit_windows

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def reference():
    with np.load(DATA / "newton_reference.npz") as data:
        return dict(data)


@pytest.fixture(scope="module")
def lib():
    library = _rust.library()
    if library is None:
        pytest.skip("requires a wheel built with PIMF_BUILD_RUST=1")
    return library


@pytest.mark.parametrize("backend", ["", "other", None, 1, [], np.array(["rust"])])
def test_invalid_backend(backend):
    with pytest.raises(ValueError, match="backend"):
        IMF(backend=backend)


def test_missing_library(monkeypatch, reference):
    monkeypatch.setattr(_rust, "library", lambda: None)
    y = reference["bursty_y"][:512]
    expected = IMF(backend="numpy").decompose(y)
    assert np.array_equal(IMF().decompose(y).imfs, expected.imfs)
    with pytest.raises(ImportError, match="native pimf wheel"):
        IMF(backend="rust")


def test_numpy_and_short_linear_auto_bypass_rust(monkeypatch, reference):
    def unexpected():
        pytest.fail("unexpected Rust library load")

    monkeypatch.setattr(_rust, "library", unexpected)
    y = reference["bursty_y"]
    IMF(backend="numpy").decompose(y)
    IMF().decompose(y[:128])


@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize("tol", [None, np.float16(1e-6), np.float32(1e-6)])
def test_dispatch_runs_native_fits(lib, reference, monkeypatch, backend, tol):
    def unexpected(*args):
        pytest.fail("unexpected NumPy fallback")

    monkeypatch.setattr("pimf.decompose._gd_fit_windows", unexpected)
    monkeypatch.setattr("pimf.decompose._newton_fit_windows", unexpected)
    y = reference["bursty_y"][:512]
    for solver in ("gd", "newton"):
        IMF(SmoothAbs(1), solver=solver, backend=backend, tol=tol).decompose(y, window_sizes=[17])
        if _rust._direct_matches(lib, 1):
            IMF(SmoothAbs(1, lookup=False), solver=solver, backend=backend, tol=tol).decompose(
                y, window_sizes=[17]
            )
    if _rust._linear_mode(lib) is not None:
        monkeypatch.setattr(Quadratic, "solve", unexpected)
        IMF(backend=backend).decompose(y, window_sizes=[17])


def test_unknown_rounding_uses_numpy(monkeypatch, reference):
    monkeypatch.setattr(_rust, "library", object)
    monkeypatch.setattr(_rust, "_linear_mode", lambda lib: None)
    monkeypatch.setattr(_rust, "_direct_matches", lambda lib, h: False)
    y = reference["bursty_y"][:512]
    for contrast in (Quadratic(), SmoothAbs(1, lookup=False)):
        expected = IMF(contrast, backend="numpy").decompose(y, window_sizes=[17])
        actual = IMF(contrast, backend="rust").decompose(y, window_sizes=[17])
        np.testing.assert_allclose(actual.imfs, expected.imfs, rtol=0, atol=0)


def test_custom_contrasts_stay_in_python(monkeypatch, reference):
    class Shifted(Quadratic):
        def solve(self, windows, weights):
            return super().solve(windows, weights) + 1

    class Scaled(SmoothAbs):
        def psi(self, r):
            return 0.5 * super().psi(r)

    monkeypatch.setattr(_rust, "library", object)
    y = reference["bursty_y"][:64]
    for contrast in (Shifted(), Scaled(1)):
        expected = IMF(contrast, backend="numpy").decompose(y, window_sizes=[7])
        actual = IMF(contrast, backend="rust").decompose(y, window_sizes=[7])
        np.testing.assert_allclose(actual.imfs, expected.imfs, rtol=0, atol=1e-14)


@pytest.mark.parametrize("kernel", [uniform, triangle, squared_triangle, epanechnikov])
@pytest.mark.parametrize("boundary", ["wrap", "edge", "reflect"])
@pytest.mark.parametrize("workers", [1, 4])
def test_linear_rounding_and_singleton_tail(lib, reference, kernel, boundary, workers):
    config = dict(kernel=kernel, boundary=boundary, workers=workers)
    y = reference["bursty_y"][:129][::-1]
    expected = IMF(backend="numpy", **config).decompose(y)
    actual = IMF(backend="rust", **config).decompose(y)
    assert np.array_equal(actual.imfs, expected.imfs)
    assert np.array_equal(actual.residual, expected.residual)
    assert actual.window_sizes == expected.window_sizes
    assert actual.bandwidths == expected.bandwidths


@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("lookup", [True, False])
@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("boundary", ["wrap", "edge", "reflect"])
def test_capped_chunk_diagnostics(lib, reference, solver, lookup, workers, boundary):
    y = reference["bursty_y"][:129][::-1]
    original = y.copy()
    config = dict(
        contrast=SmoothAbs(0.4, lookup=lookup),
        solver=solver,
        workers=workers,
        boundary=boundary,
        max_iter=2,
        on_unconverged="ignore",
    )
    expected = IMF(backend="numpy", **config).decompose(y, window_sizes=[65, 17, 7])
    actual = IMF(backend="rust", **config).decompose(y, window_sizes=[65, 17, 7])
    np.testing.assert_allclose(y, original, rtol=0, atol=0)
    np.testing.assert_allclose(actual.imfs, expected.imfs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.residual, expected.residual, rtol=0, atol=1e-12)
    for a, b in zip(actual.stages, expected.stages, strict=True):
        assert a.iterations == b.iterations
        assert a.unconverged_windows == b.unconverged_windows
        assert a.bisection_fallbacks == b.bisection_fallbacks
        assert a.converged == b.converged
        np.testing.assert_allclose(a.final_max_delta, b.final_max_delta, rtol=0, atol=2e-14)
        np.testing.assert_allclose(a.max_abs_score, b.max_abs_score, rtol=0, atol=2e-14)


@pytest.mark.parametrize("size", [3, 5, 7, 65, 257, 1025])
@pytest.mark.parametrize("h", [0.01, 1.0, 10.0])
@pytest.mark.parametrize("lookup", [True, False])
def test_newton_research_roots(lib, reference, size, h, lookup):
    prefix = f"h{[0.01, 1.0, 10.0].index(h)}_w{size}_"
    windows, weights = reference[prefix + "windows"], reference[prefix + "weights"]
    result = _rust.fit(lib, windows, weights, SmoothAbs(h, lookup=lookup), "newton", 100, 1e-12)
    if not lookup and not _rust._direct_matches(lib, h):
        assert result is None
        return
    assert result[3] == 0
    np.testing.assert_allclose(
        result[0], reference[prefix + f"roots_{lookup}"], rtol=2e-12, atol=2e-12
    )


def test_plateau_restart_and_outlier_diagnostics(lib, reference):
    for case, h in [("flat", 1.0), ("spike", 1.0), ("stalled", 0.01), ("cluster", 0.2)]:
        windows = reference[case + ("_window" if case in ("spike", "stalled") else "_windows")]
        weights = reference[case + "_weights"]
        for cap in (1, 100):
            expected = _newton_fit_windows(windows, weights, SmoothAbs(h), cap, 1e-12)
            actual = _rust.fit(lib, windows, weights, SmoothAbs(h), "newton", cap, 1e-12)
            np.testing.assert_allclose(actual[0], expected[0], rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose(actual[1:], expected[1:], rtol=0, atol=2e-14)


def test_zero_weights_and_noncontiguous_rows(lib, reference):
    windows = np.insert(reference["flat_windows"], [1, 2], 1e100, axis=1)
    weights = np.insert(reference["flat_weights"], [1, 2], 0.0)
    fit = _rust.fit(lib, windows[:, ::-1], weights[::-1], SmoothAbs(1), "newton", 100, 1e-12)
    tolerance = 1e-12 * (1.0 + np.max(np.abs(reference["flat_boundaries"])))
    np.testing.assert_allclose(fit[0], reference["flat_root"], rtol=0, atol=tolerance)
    assert fit[3] == 0 and fit[4] > 0


def test_median_tie_rounding_at_half_mass(lib):
    # The order of unequal weights attached to tied samples can move the median.
    windows = np.array([[2, 3, 0, 0, 3, 0, 1, 0, 3, 0, 3, 3, 2, 2, 0, 0, 0]]) * 1e30
    weights = np.array([1, 2, 10, 5, 7, 7, 8, 7, 10, 7, 7, 3, 7, 6, 9, 4, 2], float)
    assert _rust.fit(lib, windows, weights, SmoothAbs(1), "newton", 1, 1e-12) is None


@pytest.mark.parametrize("size", [7, 15, 33])
@pytest.mark.parametrize("kernel", ["uniform", "squared_triangle"])
@pytest.mark.parametrize("h", [0.003, 0.01])
@pytest.mark.parametrize("lookup", [True, False])
def test_extreme_outliers(lib, reference, size, kernel, h, lookup):
    windows = reference[f"sweep_{size}_windows"]
    prefix = f"sweep_{size}_{kernel}_"
    contrast = SmoothAbs(h, lookup=lookup)
    fit = _rust.fit(lib, windows, reference[prefix + "weights"], contrast, "newton", 100, 1e-12)
    if not lookup and not _rust._direct_matches(lib, h):
        assert fit is None
        return
    assert fit[3] == 0
    np.testing.assert_allclose(fit[0], reference[f"{prefix}{h}_{lookup}"], rtol=2e-12, atol=2e-12)


def test_direct_score_matches_research(lib):
    with np.load(DATA / "lookup_reference.npz") as data:
        r = data["z"]
        expected = data["direct_score"]
    scores, slopes = np.empty_like(r), np.empty_like(r)
    assert lib.pimf_direct(r, r.size, 1, scores, r.size, slopes, r.size) == 1
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-15)
    if _rust._direct_matches(lib, 1):
        contrast = SmoothAbs(1, lookup=False)
        assert np.array_equal(scores, contrast.psi(r))
        np.testing.assert_allclose(slopes, contrast.psi_prime(r), rtol=0, atol=0)
