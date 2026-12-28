# pimf

pimf is a Python library for intrinsic multiscale filtering of
one-dimensional signals. It extracts components from coarse to fine scales
using linear or robust local fits, with optional parallel execution. NumPy
is the only runtime dependency.

```sh
pip install pimf
```

```python
import numpy as np
from pimf import IMF, SmoothAbs

y = np.sin(2 * np.pi * np.arange(256) / 256)
result = IMF(SmoothAbs(H=0.2)).decompose(y, k_max=6)
components = result.imfs
residual = result.residual
```

Gradient descent preserves the research numerics. For robust fits that need
more accurate score roots, use `IMF(SmoothAbs(H=0.2), solver="newton")`.
Unfinished stages emit a warning by default. Inspect `result.stages` for details.

## Choosing a backend

`IMF()` uses the bundled Rust library when available and falls back to NumPy.
Prebuilt wheels need no compiler. Pass `backend="numpy"` to use the reference
implementation or `backend="rust"` to require a native build. Custom contrasts
always run in Python.

For a Rust-enabled editable install from this repository, use Rust 1.88 or
later and run the following command again after changing the Rust sources.

```sh
PIMF_BUILD_RUST=1 uv sync --frozen --reinstall-package pimf
```

See the [backend benchmarks](https://github.com/mkuziuk/pimf/blob/main/benchmarks/README.md)
for reproduction steps, rounding checks and cases where NumPy is faster.

See the [documentation and examples](https://mkuziuk.github.io/pimf/) for
kernels, contrasts, solver settings, convergence diagnostics and benchmarks.
[Release notes](https://github.com/mkuziuk/pimf/blob/main/CHANGELOG.md)
