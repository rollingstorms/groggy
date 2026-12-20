# Feature matrices and neural computation primitives

This guide covers Groggy's implemented matrix feature exports, activations and
supported differentiation helpers. Each operation retains its documented dtype,
sparsity, shape, ownership and tracking limits. See the
[capability matrix](../api/capability-matrix.md#matrix-helpers) for current support.

The examples below use the existing graph and matrix APIs. GCN/GAT model classes,
a complete training/optimizer framework and general PyTorch interoperability are
not established by these primitives or by lower-level source declarations.

## Export owned feature data

```python
from groggy import Graph

graph = Graph()
first = graph.add_node(feature=-1.0)
second = graph.add_node(feature=2.0)
frozen = graph.read_view()
features = graph.to_matrix()
assert features.columns == ["feature"]
assert features.row_labels == [f"node_{first}", f"node_{second}"]
assert features.shape == (2, 1)

activated = features.relu()
assert activated.get(0, 0) == 0.0
assert activated.get(1, 0) == 2.0

graph.set_node_attr(first, "feature", 99.0)
assert frozen.node_attr(first, "feature") == -1.0
assert features.get(0, 0) == -1.0
```

`to_matrix()` produces an owned numerical value. It follows the
[feature-conversion policy](../api/matrix-feature-conversion.md), including node
order, feature names and zero imputation for missing/nonnumeric cells. Keep row
identity explicit when joining features to other data. Editing a result does not
write it back to the graph.

## Supported matrix differentiation

```python
from groggy import GraphMatrix

weights = GraphMatrix.from_data([[2.0]]).requires_grad_(True)
energy = weights.elementwise_multiply(weights)
energy.backward()
assert weights.grad.get(0, 0) == 4.0
```

This is a matrix computation tape, not a promise that graph topology, every
conversion or every numerical operation is differentiable. Supported arithmetic
and factor derivatives have explicit domain restrictions; unsupported tracked
solvers reject rather than silently detach. Read the
[derivative contracts](../api/matrix-decomposition-contracts.md) and
[arithmetic composition contract](../api/matrix-arithmetic-autodiff.md).

## Building graph-learning applications

Captured topology, feature matrices, native aggregation and supported numerical
operators can be combined in an application. A conceptual GCN expression such as
`activation(normalized_adjacency @ features @ weights)` describes that composition;
it is not a `GCNLayer` class supplied by this guide. The same distinction applies
to attention layers, graph-classification training loops and framework adapters.

Use the [builder execution contracts](../api/topics/execution.md) for supported
message/aggregation programs, and test the particular composition you need.
General GraphMatrix Conv2D integration remains explicitly unsupported in the
[capability matrix](../api/capability-matrix.md#matrix-convolution).

Matrix results and tapes are transient unless supported values are explicitly
attached to graph attributes. Saving graph data does not imply that a model,
optimizer or arbitrary training state has been serialized.

## Related contracts

- [Matrix helpers](../api/matrix-helper-operations.md),
  [statistics](../api/matrix-statistics.md), and [matrix guide](matrices.md).
- [Feature conversion](../api/matrix-feature-conversion.md) and
  [native graph-table feature adapters](../api/graph-table-features.md).
- [Captured computations and explicit writeback](../api/captured-table-attachment.md).
