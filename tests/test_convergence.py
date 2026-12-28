import re
import warnings

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from pimf import IMF, Quadratic, SmoothAbs, uniform


@pytest.fixture
def spike():
    y = np.zeros(64)
    y[len(y) // 2] = 100.0
    return y


@pytest.mark.parametrize("lookup", [False, True])
def test_default_gd_can_stop_short_of_a_single_positive_weight(lookup):
    y = [0, 100, 0, 0]
    contrast = SmoothAbs(1, lookup=lookup)
    with pytest.warns(RuntimeWarning, match="1 window did not converge after 60 iterations"):
        result = IMF(contrast).decompose(y)
    assert result.window_sizes == [3, 1]
    assert [s.unconverged_windows for s in result.stages] == [1, 0]
    # The research GD starts at the unweighted median, even for weights [0, 1, 0].
    np.testing.assert_allclose(result.imfs[0, 1], 71.43890582698359, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.reconstruction, y, rtol=0, atol=1e-12)
    longer = IMF(contrast, max_iter=200, on_unconverged="raise").decompose(y)
    newton = IMF(contrast, solver="newton", on_unconverged="raise").decompose(y)
    np.testing.assert_allclose(longer.imfs[0], y, rtol=0, atol=1e-5)
    np.testing.assert_allclose(newton.imfs[0], y, rtol=0, atol=1e-12)


def test_tight_direct_gd_reports_a_two_cycle():
    # The notebook's direct erf approximation has a small jump at zero.
    y = [0, 1, 2, 3, 0]
    contrast = SmoothAbs(1, lookup=False)
    estimates = []
    for cap in (60, 61, 62):
        with pytest.warns(RuntimeWarning, match="1 window did not converge"):
            result = IMF(contrast, tol=1e-10, max_iter=cap).decompose(y, window_sizes=[5])
        assert result.stages[0].iterations == cap
        estimates.append(result.imfs[0, 2])
    assert estimates[0] < 2 < estimates[1]
    np.testing.assert_allclose(estimates[0], estimates[2], rtol=0, atol=1e-14)
    newton = IMF(contrast, solver="newton", on_unconverged="raise").decompose(y, window_sizes=[5])
    np.testing.assert_allclose(newton.imfs[0, 2], 2, rtol=0, atol=3e-12)


@pytest.mark.parametrize(("tol", "scale"), [(np.float16(1e-6), 1.0), (np.float32(1e-6), 1e35)])
def test_low_precision_tolerance_does_not_hide_unfinished_windows(tol, scale):
    y = scale * (1e5 + np.array([0, 0, 100, 0, 0, 0, 0]))
    method = IMF(SmoothAbs(scale), tol=tol)
    with np.errstate(over="raise"), pytest.warns(RuntimeWarning, match="1 window did not converge"):
        result = method.decompose(y, window_sizes=[5])
    stage = result.stages[0]
    assert stage.unconverged_windows == 1
    assert stage.iterations == method.max_iter
    assert stage.final_max_delta > float(tol) * (1 + np.max(np.abs(result.imfs[0])))


def test_issue_3_spike_warns_by_default(spike):
    with pytest.warns(RuntimeWarning, match=r"Stage 1 \(window size 7\)") as caught:
        result = IMF(SmoothAbs(1.0)).decompose(spike, h1=2 * np.sqrt(2) / len(spike), k_max=1)
    stage = result.stages[0]
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert str(caught[0].message) == (
        "Stage 1 (window size 7): 1 window "
        'did not converge after 60 iterations. Increase max_iter or set on_unconverged="ignore".'
    )
    assert stage.iterations == 60
    assert not stage.converged
    assert stage.unconverged_windows > 0
    np.testing.assert_allclose(result.imfs[0, len(spike) // 2], 2.43134204, rtol=0, atol=5e-9)


def test_one_unconverged_window_uses_singular_message():
    with pytest.warns(RuntimeWarning) as caught:
        result = IMF(SmoothAbs(1), max_iter=1, tol=0.1).decompose([4, 4, 4, 4, 3], window_sizes=[5])
    assert result.stages[0].unconverged_windows == 1
    assert str(caught[0].message) == (
        "Stage 1 (window size 5): 1 window did not converge after 1 iteration. "
        'Increase max_iter or set on_unconverged="ignore".'
    )


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("policy", ["warn", "raise", "ignore"])
def test_unconverged_policy_and_total_count_across_chunks(spike, workers, policy):
    single = IMF(SmoothAbs(1.0), on_unconverged="ignore").decompose(
        spike, h1=2 * np.sqrt(2) / len(spike), k_max=1
    )
    expected_count = 4 * single.stages[0].unconverged_windows
    y = np.tile(spike, 4)
    method = IMF(SmoothAbs(1.0), workers=workers, on_unconverged=policy)
    message = (
        f"Stage 1 (window size 7): {expected_count} windows did not converge after 60 iterations. "
        'Increase max_iter or set on_unconverged="ignore".'
    )
    if policy == "raise":
        with pytest.raises(RuntimeError, match=re.escape(message)):
            method.decompose(y, h1=2 * np.sqrt(2) / len(y), k_max=1)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = method.decompose(y, h1=2 * np.sqrt(2) / len(y), k_max=1)
    assert result.stages[0].unconverged_windows == expected_count
    assert not result.stages[0].converged
    assert len(caught) == (1 if policy == "warn" else 0)
    if caught:
        assert caught[0].category is RuntimeWarning
        assert str(caught[0].message) == message
    np.testing.assert_allclose(result.imfs[0], np.tile(single.imfs[0], 4), rtol=0, atol=1e-12)


@pytest.mark.parametrize("large_first", [False, True])
@pytest.mark.parametrize("max_iter", [1, 60])
@pytest.mark.parametrize("policy", ["warn", "raise", "ignore"])
def test_row_diagnostics_use_research_stopping_threshold(large_first, max_iter, policy):
    large = np.full(128, 1e9)
    small = np.tile([0.0, 0.0, 10.0, 2.0, 0.0, 1.0, 0.0, 0.0], 16)
    y = np.concatenate((large, small) if large_first else (small, large))
    result = IMF(
        SmoothAbs(0.2), boundary="edge", max_iter=max_iter, on_unconverged=policy
    ).decompose(y, window_sizes=[5])
    stage = result.stages[0]
    initial = np.median(sliding_window_view(np.pad(y, 2, mode="edge"), 5), axis=1)
    final = result.imfs[0]
    delta = np.abs(final - initial)
    threshold = 1e-6 * (1 + np.max(np.abs(final)))
    assert stage.iterations == 1
    assert stage.final_max_delta <= threshold
    assert np.any(delta > 1e-6 * (1 + np.abs(final)))
    assert stage.unconverged_windows == np.count_nonzero(delta > threshold) == 0
    assert stage.converged


def test_issue_3_bursty_signal_warns_at_defaults():
    n = 2048
    rng = np.random.default_rng(20261020 + n)
    t = np.arange(n)
    x = (1 + 8 * np.exp(-0.5 * ((t - 0.45 * n) / (0.06 * n)) ** 2)) * np.sin(2 * np.pi * 0.018 * t)
    x += rng.normal(0, 0.08, n)
    y = (x - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))))
    H = 2 * np.median(np.abs(np.diff(y))) / (0.6745 * np.sqrt(2))
    with pytest.warns(RuntimeWarning) as caught:
        result = IMF(SmoothAbs(H)).decompose(y, k_max=None, h_min=1.5 / n)
    unfinished = [stage for stage in result.stages if not stage.converged]
    assert len(result.stages) == 17
    assert len(caught) == len(unfinished)
    assert all(stage.iterations == 60 for stage in unfinished)
    for warning, stage in zip(caught, unfinished, strict=True):
        assert 0 < stage.unconverged_windows <= n
        assert str(warning.message) == (
            f"Stage {stage.stage} (window size {stage.window_size}): "
            f"{stage.unconverged_windows} windows did not converge "
            f"after {stage.iterations} iterations. "
            'Increase max_iter or set on_unconverged="ignore".'
        )
    np.testing.assert_allclose(result.reconstruction, y, rtol=0, atol=1e-12)


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("policy", ["warn", "raise", "ignore"])
@pytest.mark.parametrize("contrast", [Quadratic(), SmoothAbs(0.4)])
def test_converged_runs_are_silent(contrast, policy, workers):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = IMF(contrast, workers=workers, on_unconverged=policy).decompose(
            np.ones(256), window_sizes=[63, 31]
        )
    assert not caught
    assert all(stage.converged and stage.unconverged_windows == 0 for stage in result.stages)


@pytest.mark.parametrize("policy", ["", "WARN", "error", None, True, 1, [], {}, np.array(["warn"])])
def test_invalid_unconverged_policy_raises_value_error(policy):
    with pytest.raises(ValueError, match="on_unconverged"):
        IMF(on_unconverged=policy)


def test_nan_estimates_trigger_unconverged_policy():
    with np.errstate(all="ignore"):
        with pytest.raises(RuntimeError, match="3 windows did not converge"):
            IMF(SmoothAbs(1.7e308), max_iter=1, on_unconverged="raise").decompose(
                np.ones(3), window_sizes=[3]
            )
        result = IMF(SmoothAbs(1.7e308), max_iter=1, on_unconverged="ignore").decompose(
            np.ones(3), window_sizes=[3]
        )
    assert not result.stages[0].converged
    assert result.stages[0].unconverged_windows == 3
    assert np.isnan(result.stages[0].final_max_delta)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("workers", [1, 3])
def test_nan_score_is_unconverged_and_propagates_across_chunks(reverse, workers):
    class NanScore:
        def psi(self, r):
            return np.where(r > 5, np.nan, r)

        def curvature(self):
            return 1.0

    y = np.zeros(129)
    y[-2] = 10
    if reverse:
        y = y[::-1]
    method = IMF(NanScore(), workers=workers, max_iter=1, on_unconverged="ignore")
    result = method.decompose(y, window_sizes=[3])
    stage = result.stages[0]
    assert not stage.converged
    assert stage.unconverged_windows > 0
    assert np.isnan(stage.final_max_delta)
    method.on_unconverged = "raise"
    with pytest.raises(RuntimeError, match="windows did not converge"):
        method.decompose(y, window_sizes=[3])


@pytest.mark.parametrize("workers", [1, 4])
def test_nan_rows_do_not_mark_finite_neighbors_unconverged(workers):
    class NanScore(SmoothAbs):
        def psi(self, r):
            return np.where(r > 50, np.nan, super().psi(r))

    y = np.zeros(512)
    y[10] = 100
    result = IMF(NanScore(1), kernel=uniform, workers=workers, on_unconverged="ignore").decompose(
        y, window_sizes=[3]
    )
    stage = result.stages[0]
    assert stage.unconverged_windows == 3
    assert stage.iterations == 60
    assert not stage.converged
    assert np.isnan(stage.final_max_delta)
    assert np.count_nonzero(np.isnan(result.imfs[0])) == 3
    np.testing.assert_allclose(result.imfs[0, :9], 0.0, rtol=0, atol=0)
    np.testing.assert_allclose(result.imfs[0, 12:], 0.0, rtol=0, atol=0)
