"""Full-length convergence sweep. Run with python tests/sweep_convergence.py > results.csv."""

import csv
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
from conftest import gen_signal, generate_observation

from pimf import IMF, Quadratic, SmoothAbs, epanechnikov, squared_triangle, triangle, uniform

data = Path(__file__).parent / "data"
with np.load(data / "solver_reference.npz") as reference:
    noisy = reference["your_gd_1000_y"]
    zero = reference["quantlet_zero_2000_y"]
with np.load(data / "newton_reference.npz") as reference:
    bursty, H_bursty, fill = (
        reference["bursty_y"],
        float(reference["bursty_H"]),
        reference["fill_y"],
    )
contaminated = generate_observation(
    gen_signal(np.linspace(0, 1, 1000)), 0.1, 0.2, 2.0, np.random.default_rng(777)
)
cases = [
    ("your_gd_1000", noisy, 0.4, {"window_sizes": [501, 355, 251, 177, 125, 89, 63, 45, 31]}),
    ("quantlet_zero_2000", zero, 1.0, {"h1": 0.2, "k_max": 8}),
    ("contaminated", contaminated, 0.2, {"window_sizes": [151, 107, 75, 53, 37, 27, 19, 13]}),
    ("bursty", bursty, H_bursty, {"k_max": None, "h_min": 1.5 / len(bursty)}),
    ("fill", fill, 0.02, {"k_max": None, "h_min": 1.5 / len(fill)}),
]

report = csv.writer(sys.stdout)
report.writerow(
    [
        "signal",
        "kernel",
        "boundary",
        "workers",
        "solver",
        "contrast",
        "H",
        "stages",
        "unfinished_stages",
        "unfinished_windows",
        "unfinished_windows_by_stage",
        "max_iterations",
        "max_reconstruction_error",
    ]
)
for name, y, H, schedule in cases:
    contrasts = {
        "quadratic": Quadratic(),
        "lookup": SmoothAbs(H),
        "direct": SmoothAbs(H, lookup=False),
    }
    for kernel, boundary, workers, solver, mode in product(
        [squared_triangle, epanechnikov, triangle, uniform],
        ["wrap", "reflect", "edge"],
        [1, 4],
        ["gd", "newton"],
        contrasts,
    ):
        model = IMF(contrasts[mode], kernel, boundary=boundary, workers=workers, solver=solver)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = model.decompose(y, **schedule)
        unfinished = [stage for stage in result.stages if not stage.converged]
        assert len(caught) == len(unfinished)
        for warning, stage in zip(caught, unfinished, strict=True):
            assert warning.category is RuntimeWarning
            assert f"Stage {stage.stage} " in str(warning.message)
            assert stage.iterations == model.max_iter
        assert all(s.converged == (s.unconverged_windows == 0) for s in result.stages)
        assert np.isfinite(result.imfs).all() and np.isfinite(result.residual).all()
        report.writerow(
            [
                name,
                type(kernel).__name__,
                boundary,
                workers,
                solver,
                mode,
                H if mode != "quadratic" else "",
                len(result.stages),
                len(unfinished),
                sum(s.unconverged_windows for s in unfinished),
                " ".join(str(s.unconverged_windows) for s in result.stages),
                max(s.iterations for s in result.stages),
                np.max(np.abs(result.reconstruction - y)),
            ]
        )
