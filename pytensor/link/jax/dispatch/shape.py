import jax
import jax.numpy as jnp
import numpy as np

from pytensor.compile.builders import OpFromGraph
from pytensor.graph import Constant
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.link.jax.dispatch.basic import jax_funcify, jax_funcify_OpFromGraph
from pytensor.tensor.shape import Reshape, Shape, Shape_i, SpecifyShape
from pytensor.tensor.type import TensorType


class JAXShapeTuple(Op):
    """Dummy Op that represents a `size` specified as a tuple."""

    def make_node(self, *inputs):
        dtype = inputs[0].type.dtype
        otype = TensorType(dtype, shape=(len(inputs),))
        return Apply(self, inputs, [otype()])

    def perform(self, *inputs):
        return tuple(inputs)


@jax_funcify.register(JAXShapeTuple)
def jax_funcify_JAXShapeTuple(op, **kwargs):
    def shape_tuple_fn(*x):
        return tuple(x)

    return shape_tuple_fn


class JAXShapeGraph(OpFromGraph):
    """Dummy Op for a graph that depends on its inputs only through their shapes.

    Shapes are concrete while JAX traces a function, so the whole graph is
    evaluated at that point and its output is concrete as well.
    """


@jax_funcify.register(JAXShapeGraph)
def jax_funcify_JAXShapeGraph(op, **kwargs):
    fgraph_fn = jax_funcify_OpFromGraph(op, **kwargs)
    [dtype] = [out.type.dtype for out in op.fgraph.outputs]

    def shape_graph(*inputs):
        with jax.ensure_compile_time_eval():
            return np.asarray(fgraph_fn(*inputs), dtype=dtype)

    return shape_graph


def is_concrete_under_tracing(var) -> bool:
    """Whether JAX knows the value of ``var`` while it traces the function.

    That is the case for constants, for the shape of any traced value or an
    entry of it, and for what the ``jax_shape_graph`` rewrite computes from
    shapes.
    """
    from pytensor.tensor.basic import ScalarFromTensor
    from pytensor.tensor.subtensor import Subtensor

    match var.owner_op_and_inputs:
        case (Shape() | Shape_i() | JAXShapeTuple() | JAXShapeGraph(), *_):
            return True
        case (ScalarFromTensor(), tensor):
            return is_concrete_under_tracing(tensor)
        case (Subtensor(), shape, *idxs):
            return isinstance(shape.owner_op, Shape) and all(
                isinstance(idx, Constant) for idx in idxs
            )
    return isinstance(var, Constant)


SHAPE_NOT_COMPATIBLE = """JAX requires concrete values for the `shape` parameter of `jax.numpy.reshape`.
Concrete values are either constants:

>>> import pytensor.tensor as pt
>>> x = pt.ones(6)
>>> y = x.reshape((2, 3))

Or the shape of an array:

>>> mat = pt.matrix('mat')
>>> y = x.reshape(mat.shape)
"""


def assert_shape_argument_jax_compatible(shape):
    """Assert whether the current node can be JIT-compiled by JAX.

    JAX can JIT-compile functions with a `shape` or `size` argument if it is
    given a concrete value, i.e. either a constant or the shape of any traced
    value.

    """
    if not is_concrete_under_tracing(shape):
        raise NotImplementedError(SHAPE_NOT_COMPATIBLE)


@jax_funcify.register(Reshape)
def jax_funcify_Reshape(op, node, **kwargs):
    shape = node.inputs[1]

    if isinstance(shape, Constant):
        constant_shape = shape.data

        def reshape(x, shape):
            return jnp.reshape(x, constant_shape)

    else:
        assert_shape_argument_jax_compatible(shape)

        def reshape(x, shape):
            return jnp.reshape(x, shape)

    return reshape


@jax_funcify.register(Shape)
def jax_funcify_Shape(op, **kwargs):
    def shape(x):
        return jnp.shape(x)

    return shape


@jax_funcify.register(Shape_i)
def jax_funcify_Shape_i(op, **kwargs):
    i = op.i

    def shape_i(x):
        return jnp.shape(x)[i]

    return shape_i


@jax_funcify.register(SpecifyShape)
def jax_funcify_SpecifyShape(op, node, **kwargs):
    def specifyshape(x, *shape):
        assert x.ndim == len(shape)
        for actual, expected in zip(x.shape, shape, strict=True):
            if expected is None:
                continue
            if actual != expected:
                raise ValueError(f"Invalid shape: Expected {shape} but got {x.shape}")
        return x

    return specifyshape
