import dataclasses

import pytensor.tensor as pt
from pytensor.compile import optdb
from pytensor.graph.basic import Constant
from pytensor.graph.fg import Output
from pytensor.graph.replace import clone_replace
from pytensor.graph.rewriting.basic import (
    GraphRewriter,
    copy_stack_trace,
    dfs_rewriter,
    node_rewriter,
)
from pytensor.scalar.basic import ScalarType
from pytensor.tensor.basic import MakeVector, get_underlying_scalar_constant_value
from pytensor.tensor.blockwise import Blockwise, JAXBlockwise, _squeeze_left
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.math import Sum
from pytensor.tensor.rewriting.elemwise import apply_local_dimshuffle_merge
from pytensor.tensor.shape import Reshape, Shape, Shape_i
from pytensor.tensor.subtensor import AdvancedIncSubtensor, AdvancedSubtensor
from pytensor.tensor.type import TensorType
from pytensor.tensor.variable import TensorVariable


@node_rewriter([AdvancedIncSubtensor])
def boolean_indexing_set_or_inc(fgraph, node):
    """Replace `AdvancedIncSubtensor` when using boolean indexing using `Switch`.

    JAX cannot JIT-compile functions that use boolean indexing to set values in
    an array. A workaround is to re-express this logic using `jax.numpy.where`.
    This rewrite allows to improve upon JAX's API.

    """

    # Get out if there is more than one indexing group
    if len(node.inputs) != 3:
        return None

    op = node.op
    [x, y, cond] = node.inputs

    # This rewrite only works when `y` is a scalar, so it can broadcast to the shape of x[cond]
    if y.type.ndim > 0:
        return

    if not isinstance(cond, TensorVariable):
        return

    if not cond.type.dtype == "bool":
        return

    if op.set_instead_of_inc:
        out = pt.where(cond, y, x)
        return out.owner.outputs
    else:
        out = pt.where(cond, x + y, x)
        return out.owner.outputs


optdb.register(
    "jax_boolean_indexing_set_or_inc",
    dfs_rewriter(boolean_indexing_set_or_inc),
    "jax",
    position=100,
)


@node_rewriter([Sum])
def boolean_indexing_sum(fgraph, node):
    """Replace the sum of `AdvancedSubtensor` with exclusively boolean indexing.

    JAX cannot JIT-compile functions that use boolean indexing, but can compile
    those expressions that can be re-expressed using `jax.numpy.where`. This
    rewrite re-rexpressed the model on the behalf of the user and thus allows to
    improve upon JAX's API.

    """
    operand = node.inputs[0]

    if not isinstance(operand, TensorVariable):
        return

    # If it's not a scalar reduction, it couldn't have been a pure boolean mask
    if node.outputs[0].ndim != 0:
        return

    if operand.owner is None:
        return

    if not isinstance(operand.owner.op, AdvancedSubtensor):
        return

    # Get out if AdvancedSubtensor has more than a single indexing operation
    if len(operand.owner.inputs) > 2:
        return

    [x, cond] = operand.owner.inputs

    if not isinstance(cond, TensorVariable):
        return

    if not cond.type.dtype == "bool":
        return

    # Output must be a scalar, since pure boolean indexing returns a vector
    # No need to worry about axis
    out = pt.sum(pt.where(cond, x, 0))
    return out.owner.outputs


optdb.register(
    "jax_boolean_indexing_sum", dfs_rewriter(boolean_indexing_sum), "jax", position=100
)


@node_rewriter([Reshape])
def shape_parameter_as_tuple(fgraph, node):
    """Replace `MakeVector` and `DimShuffle` (when used to transform a scalar
    into a 1d vector) when they are found as the input of a `shape`
    parameter by `JAXShapeTuple` during transpilation.

    The JAX implementations of `MakeVector` and `DimShuffle` always return JAX
    `TracedArrays`, but JAX only accepts concrete values as inputs for the `size`
    or `shape` parameter. When these `Op`s are used to convert scalar or tuple
    inputs, however, we can avoid tracing by making them return a tuple of their
    inputs instead.

    Note that JAX does not accept scalar inputs for the `size` or `shape`
    parameters, and this rewrite also ensures that scalar inputs are turned into
    tuples during transpilation.

    """
    from pytensor.link.jax.dispatch.shape import JAXShapeTuple

    shape_arg = node.inputs[1]
    shape_node = shape_arg.owner

    if shape_node is None:
        return

    if isinstance(shape_node.op, JAXShapeTuple):
        return

    if isinstance(shape_node.op, MakeVector) or (
        isinstance(shape_node.op, DimShuffle)
        and shape_node.op.input_ndim == 0
        and shape_node.op.new_order == ("x",)
    ):
        # Here PyTensor converted a tuple or list to a tensor
        new_shape_args = JAXShapeTuple()(*shape_node.inputs)
        new_inputs = list(node.inputs)
        new_inputs[1] = new_shape_args

        new_node = node.clone_with_new_inputs(new_inputs)
        return new_node.outputs


optdb.register(
    "jax_shape_parameter_as_tuple",
    dfs_rewriter(shape_parameter_as_tuple),
    "jax",
    position=100,
)


@node_rewriter([Blockwise])
def blockwise_unbatched_scalar_inputs(fgraph, node):
    """Lower Blockwise with explicit scalar inputs that bypass vectorization.

    Removing padding before JAX conversion preserves concrete values such as
    ``Shape_i`` outputs. Unbatched scalars that are already traced stay traced.
    """
    unbatched_inputs = tuple(
        i
        for i, (inp, sig) in enumerate(
            zip(node.inputs, node.op.inputs_sig, strict=True)
        )
        if not sig and all(inp.type.broadcastable)
    )
    if not unbatched_inputs:
        return None

    batch_ndim = node.op.batch_ndim(node)
    inputs = list(node.inputs)
    for i in unbatched_inputs:
        scalar_input = apply_local_dimshuffle_merge(
            fgraph, _squeeze_left(inputs[i], batch_ndim)
        )
        inputs[i] = pt.as_tensor_variable(
            get_underlying_scalar_constant_value(
                scalar_input, raise_not_constant=False
            ),
            dtype=scalar_input.dtype,
        )
    inner_inputs = [inp.type() for inp in inputs]
    padded_inputs = [
        pt.shape_padleft(inp, batch_ndim) if i in unbatched_inputs else inp
        for i, inp in enumerate(inner_inputs)
    ]
    inner_outputs = node.op(*padded_inputs, return_list=True)
    outputs = JAXBlockwise(
        inner_inputs, inner_outputs, destroy_map=node.op.destroy_map
    )(*inputs, return_list=True)
    return copy_stack_trace(node.outputs, outputs)


optdb.register(
    "jax_blockwise_unbatched_scalar_inputs",
    dfs_rewriter(blockwise_unbatched_scalar_inputs),
    "jax",
    position=100,
)


class JAXShapeGraphRewriter(GraphRewriter):
    """Wrap what is computed from shapes in a `JAXShapeGraph`.

    The shape of a traced value is concrete in JAX, but anything computed from
    it with a ``jax.numpy`` function is traced again. Arguments that JAX needs
    to be concrete, such as the bounds of an ``arange`` or of a slice, can then
    not be computed from shapes. A `JAXShapeGraph` is evaluated while JAX
    traces the function, so that its output is concrete as well.

    Only scalars and vectors of static length are wrapped, which is what shapes
    and indices are made of. Larger values computed from shapes, such as
    ``zeros(x.shape)``, are left for JAX to compile.

    The inputs of an inner graph are traced as well. Those that are a shape, or
    were computed from shapes, are replaced by the arrays whose shape they read,
    and computed inside the inner graph instead.
    """

    def apply(self, fgraph):
        from pytensor.compile.builders import OpFromGraph
        from pytensor.conditional.op import LazyIfElse
        from pytensor.link.jax.dispatch.basic import (
            jax_funcify,
            jax_funcify_OpFromGraph,
        )
        from pytensor.link.jax.dispatch.shape import JAXShapeGraph
        from pytensor.scan.op import Scan

        concrete_ops = (Shape, Shape_i, JAXShapeGraph)

        # Variables that only depend on shapes and constants, and the arrays whose shape they read
        shape_arrays = {}
        for node in fgraph.toposort():
            if isinstance(node.op, concrete_ops):
                shape_arrays[node.outputs[0]] = set(node.inputs)
            elif all(
                isinstance(inp, Constant) or inp in shape_arrays for inp in node.inputs
            ) and all(
                isinstance(out.type, ScalarType)
                or (
                    isinstance(out.type, TensorType)
                    and out.type.ndim <= 1
                    and None not in out.type.shape
                )
                for out in node.outputs
            ):
                arrays = set().union(
                    *(shape_arrays.get(inp, ()) for inp in node.inputs)
                )
                if arrays:
                    shape_arrays.update(dict.fromkeys(node.outputs, arrays))

        for var, arrays in reversed(shape_arrays.items()):
            if isinstance(var.owner.op, concrete_ops) or all(
                isinstance(client.op, Output) or client.outputs[0] in shape_arrays
                for client, _ in fgraph.clients.get(var, ())
            ):
                # Already concrete, or only used in further shape arithmetic
                continue
            arrays = list(arrays)
            inner_arrays = [array.type() for array in arrays]
            inner_var = clone_replace(var, dict(zip(arrays, inner_arrays, strict=True)))
            new_var = JAXShapeGraph(inner_arrays, [inner_var])(*arrays)
            copy_stack_trace(var, new_var)
            fgraph.replace(var, new_var, reason="jax_shape_graph")

        def move_inside(inner_fgraph, inner_inputs, outer_inputs):
            # Compute the concrete inputs inside of the inner graph, from the arrays whose
            # shape they read. Returns the outer inputs that the inner graph needs after that.
            kept_inputs, new_inputs = [], []
            for inner, outer in zip(list(inner_inputs), outer_inputs, strict=True):
                if not isinstance(outer.owner_op, concrete_ops):
                    kept_inputs.append(outer)
                    continue
                inner_arrays = [array.type() for array in outer.owner.inputs]
                for inner_array in inner_arrays:
                    inner_fgraph.add_input(inner_array)
                inner_fgraph.replace(inner, outer.owner.op(*inner_arrays))
                inner_fgraph.remove_input(inner_fgraph.inputs.index(inner))
                new_inputs.extend(outer.owner.inputs)
            self.apply(inner_fgraph)
            return [*kept_inputs, *new_inputs]

        for node in fgraph.toposort():
            op = node.op
            if isinstance(op, Scan):
                outer_inputs = op.outer_non_seqs(node.inputs)
            elif isinstance(op, LazyIfElse):
                outer_inputs = node.inputs[1:]
            elif (
                isinstance(op, OpFromGraph)
                and jax_funcify.dispatch(type(op)) is jax_funcify_OpFromGraph
            ):
                # An OpFromGraph that JAX calls as a plain function of its inputs
                outer_inputs = node.inputs
            else:
                continue
            if not any(isinstance(inp.owner_op, concrete_ops) for inp in outer_inputs):
                continue

            if isinstance(op, Scan):
                inner_fgraph = op.fgraph.unfreeze()
                non_seqs = move_inside(
                    inner_fgraph, op.inner_non_seqs(inner_fgraph.inputs), outer_inputs
                )
                new_inputs = [
                    *node.inputs[: len(node.inputs) - len(outer_inputs)],
                    *non_seqs,
                ]
                new_op = Scan(
                    inner_fgraph.inputs,
                    inner_fgraph.outputs,
                    dataclasses.replace(op.info, n_non_seqs=len(non_seqs)),
                    mode=op.mode,
                    profile=op.profile,
                    truncate_gradient=op.truncate_gradient,
                    name=op.name,
                    allow_gc=op.allow_gc,
                )
            elif isinstance(op, LazyIfElse):
                branches = []
                for branch in (op.true_branch, op.false_branch):
                    inner_fgraph = branch.fgraph.unfreeze()
                    new_inputs = [
                        node.inputs[0],
                        *move_inside(inner_fgraph, inner_fgraph.inputs, outer_inputs),
                    ]
                    branches.append(branch.clone_with_inner_graph(inner_fgraph))
                new_op = LazyIfElse(*branches, op.output_types)
            else:
                inner_fgraph = op.fgraph.unfreeze()
                new_inputs = move_inside(
                    inner_fgraph, inner_fgraph.inputs, outer_inputs
                )
                new_op = op.clone_with_inner_graph(inner_fgraph)
            fgraph.replace_all(
                zip(node.outputs, new_op(*new_inputs, return_list=True), strict=True),
                reason="jax_shape_graph",
            )


optdb.register("jax_shape_graph", JAXShapeGraphRewriter(), "jax", position=101)
