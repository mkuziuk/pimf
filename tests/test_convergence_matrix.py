"""Convergence through the public API, including a one-window final worker chunk."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from pimf import IMF, Quadratic, SmoothAbs, epanechnikov, squared_triangle, triangle, uniform

KERNELS = [squared_triangle, epanechnikov, triangle, uniform]
BOUNDARIES = ["wrap", "reflect", "edge"]


@pytest.fixture(scope="module")
def observation():
    with np.load(Path(__file__).parent / "data" / "solver_reference.npz") as data:
        return data["your_gd_1000_y"][:129]


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda kernel: type(kernel).__name__)
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize(
    "contrast",
    [Quadratic(), SmoothAbs(0.4), SmoothAbs(0.4, lookup=False)],
    ids=["quadratic", "lookup", "direct"],
)
@pytest.mark.parametrize(
    ("schedule", "sizes"),
    [
        pytest.param({}, [67, 47, 35, 25, 19, 13, 11, 7], id="default"),
        pytest.param({"window_sizes": [17, 9, 1]}, [17, 9, 1], id="explicit"),
        pytest.param({"h1": 8.5 / 129, "a": 2, "k_max": 2}, [19, 11], id="fractional"),
        pytest.param(
            {"h1": 8 / 129, "a": 2, "k_max": None, "h_min": 4 / 129}, [17, 9], id="minimum"
        ),
    ],
)
def test_window_scores(observation, kernel, boundary, workers, solver, contrast, schedule, sizes):
    method = IMF(
        contrast, kernel, boundary=boundary, workers=workers, solver=solver, on_unconverged="raise"
    )
    result = method.decompose(observation, **schedule)
    assert result.window_sizes == sizes
    residual = observation.copy()
    for stage, size, component in zip(result.stages, sizes, result.imfs, strict=True):
        assert stage.window_size == size
        assert stage.converged and stage.unconverged_windows == 0
        bandwidth = None if "window_sizes" in schedule else stage.bandwidth * len(observation)
        weights = kernel.weights(size, bandwidth=bandwidth)
        windows = sliding_window_view(np.pad(residual, size // 2, mode=boundary), size)
        if isinstance(contrast, Quadratic):
            assert stage.iterations == 1
            assert np.isnan(stage.max_abs_score) and np.isnan(stage.final_max_delta)
            np.testing.assert_allclose(component, windows @ weights, rtol=0, atol=2e-15)
        else:
            assert np.isfinite(stage.final_max_delta) and np.isfinite(stage.max_abs_score)
            # Reconstruction alone also succeeds for unfinished fits.
            scores = np.sum(weights * contrast.psi(windows - component[:, None]), axis=1)
            np.testing.assert_allclose(scores, 0, rtol=0, atol=2 * method.tol)
        residual -= component
    np.testing.assert_allclose(result.reconstruction, observation, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda kernel: type(kernel).__name__)
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("solver", ["gd", "newton"])
@pytest.mark.parametrize("lookup", [False, True])
def test_capped_window_policies(observation, kernel, boundary, workers, solver, lookup):
    options = dict(
        contrast=SmoothAbs(0.4, lookup=lookup),
        kernel=kernel,
        boundary=boundary,
        workers=workers,
        solver=solver,
        max_iter=1,
    )
    with pytest.warns(RuntimeWarning) as caught:
        result = IMF(**options).decompose(observation, window_sizes=[17, 9])
    assert len(caught) == len(result.stages) == 2
    for stage, warning in zip(result.stages, caught, strict=True):
        assert stage.iterations == 1 and not stage.converged
        assert stage.unconverged_windows == len(observation)
        assert f"Stage {stage.stage} (window size {stage.window_size})" in str(warning.message)
        assert f"{len(observation)} windows did not converge" in str(warning.message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = IMF(**options, on_unconverged="ignore").decompose(observation, window_sizes=[17, 9])
    assert quiet.stages == result.stages
    np.testing.assert_allclose(quiet.imfs, result.imfs, rtol=0, atol=1e-14)
    with pytest.raises(RuntimeError, match=r"Stage 1 .*129 windows did not converge"):
        IMF(**options, on_unconverged="raise").decompose(observation, window_sizes=[17, 9])


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda kernel: type(kernel).__name__)
@pytest.mark.parametrize("lookup", [False, True])
def test_alternating_signal_needs_more_than_default_gd_budget(kernel, lookup):
    y = np.arange(128) % 2
    contrast = SmoothAbs(0.2, lookup=lookup)
    with pytest.warns(RuntimeWarning, match="128 windows did not converge after 60 iterations"):
        capped = IMF(contrast, kernel).decompose(y, k_max=1)
    assert capped.stages[0].unconverged_windows == len(y)
    longer = IMF(contrast, kernel, max_iter=256, on_unconverged="raise").decompose(y, k_max=1)
    newton = IMF(contrast, kernel, solver="newton", on_unconverged="raise").decompose(y, k_max=1)
    assert longer.stages[0].iterations > capped.stages[0].iterations
    assert np.max(np.abs(capped.imfs - newton.imfs)) > 1e-3
    np.testing.assert_allclose(longer.imfs, newton.imfs, rtol=0, atol=5e-5)
