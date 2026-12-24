import jax
import numpy as np

from pytensor.link.jax.dispatch import jax_funcify
from pytensor.link.jax.dispatch.shape import is_concrete_under_tracing
from pytensor.tensor.basic import get_underlying_scalar_constant_value
from pytensor.tensor.exceptions import NotScalarConstantError
from pytensor.tensor.signal.conv import Convolve1d


@jax_funcify.register(Convolve1d)
def jax_funcify_Convolve1d(op, node, **kwargs):
    _, _, full_mode = node.inputs
    try:
        full_mode = get_underlying_scalar_constant_value(full_mode)
    except NotScalarConstantError:
        # The gradient computes the mode from the input shapes, which JAX knows while tracing
        if not is_concrete_under_tracing(full_mode):
            raise NotImplementedError(
                "Cannot compile Convolve1D to jax without static mode"
            )
        static_mode = None
    else:
        static_mode = "full" if full_mode else "valid"

    def conv1d(data, kernel, runtime_full_mode):
        mode = static_mode or (
            "full" if np.asarray(runtime_full_mode).item() else "valid"
        )
        return jax.numpy.convolve(data, kernel, mode=mode)

    return conv1d
