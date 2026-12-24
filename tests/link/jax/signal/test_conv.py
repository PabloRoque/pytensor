import numpy as np
import pytest

import pytensor.tensor as pt
from pytensor.tensor import dmatrix, dvector
from pytensor.tensor.signal import convolve1d
from tests.link.jax.test_basic import compare_jax_and_py


@pytest.mark.parametrize("mode", ["full", "valid", "same"])
def test_convolve1d(mode):
    x = dmatrix("x")
    y = dmatrix("y")
    out = convolve1d(x[None], y[:, None], mode=mode)

    rng = np.random.default_rng()
    test_x = rng.normal(size=(3, 5))
    test_y = rng.normal(size=(7, 11))
    compare_jax_and_py([x, y], out, [test_x, test_y])


@pytest.mark.parametrize("mode", ["full", "valid"])
def test_convolve1d_grad_unknown_lengths(mode):
    # The gradient computes the convolution mode from the input lengths
    x = dvector("x")
    y = dvector("y")
    out = pt.grad(convolve1d(x, y, mode=mode).sum(), [x, y])

    rng = np.random.default_rng()
    compare_jax_and_py(
        [x, y], out, [rng.normal(size=7), rng.normal(size=3)], jax_mode="JAX"
    )
