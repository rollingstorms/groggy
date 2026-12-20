# Working with Matrices

Use an adjacency matrix for structure or a feature matrix for numeric node attributes. Both are owned numerical results, not live graph views. Keep axis labels when relating results back to entities.

---

## Follow the matrix axes

```python
from groggy import Graph

g = Graph(directed=True)
a, b = g.add_nodes(2)
edge = g.add_edge(a, b, weight=1.5)
g.add_edge(a, b, weight=2.0)
captured = g.view()
g.set_edge_attr(edge, "weight", 9.0)
matrix = captured.adjacency_matrix(weight_attr="weight", sparse=True)

assert matrix.is_sparse
assert matrix.row_labels == [f"node_{a}", f"node_{b}"]
assert matrix.get(0, 1) == 3.5  # The two captured parallel weights add.
assert matrix.get(1, 0) == 0.0
```

Matrix position 0 is the first row, not a promise that the row's entity ID
is 0. Parallel edges are combined in matrix entries. Preserve an edge table
or adjacency list when individual occurrences matter. See [matrix construction](../api/graph-matrix-construction.md),
[selected adjacency lists](../api/view-adjacency-export.md), and
[feature conversion](../api/matrix-feature-conversion.md).

## What are GraphMatrices?

GraphMatrix owns numerical data. The rest of this page builds on this small undirected graph. Its adjacency records connections; its combinatorial Laplacian subtracts adjacency from the diagonal degree matrix.

```python
import groggy as gr

g = gr.Graph()
a, b, c = g.add_nodes([
    {"age": 10, "score": 1.5},
    {"age": 20, "score": 2.5},
    {"age": 30, "score": 3.5},
])
g.add_edge(a, b, weight=2.0)
g.add_edge(b, c, weight=3.0)

A = g.adjacency_matrix()
L = g.laplacian_matrix()
assert A.shape == L.shape == (3, 3)
assert A.to_list() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
assert L.to_list() == [[1, -1, 0], [-1, 2, -1], [0, -1, 1]]
```

## Creating Matrices

### From Graph Structure

Use adjacency for edge counts and the Laplacian when an algorithm expects graph differences. In this simple graph, each adjacency entry is 0 or 1; parallel instances can make entries larger.

```python
assert g.adj().to_list() == A.to_list()
assert g.laplacian_matrix().to_list() == L.to_list()
```

### From Subgraphs

Select the desired nodes before exporting, so the output axes describe that selection.

```python
sub = g.nodes[[b, c]]
A_sub = sub.adjacency_matrix()
assert A_sub.row_labels == [f"node_{b}", f"node_{c}"]
assert A_sub.to_list() == [[0, 1], [1, 0]]
```

### From Attributes

To use an explicit edge-weight attribute, pass its name to adjacency export.

```python
W = g.view().adjacency_matrix(weight_attr="weight")
assert W.to_list() == [[0, 2, 0], [2, 0, 3], [0, 3, 0]]
```

### Manual Creation

Use an identity matrix or reshape a one-dimensional numerical array to specify row and column counts explicitly. The nested lists passed to the matrix factory represent columns.

```python
M = gr.matrix([[1, 3], [2, 4]])  # Columns
I = gr.GraphMatrix.identity(3)
arr = gr.num_array([1, 2, 3, 4, 5, 6])
rectangle = arr.reshape(2, 3)
assert M.to_list() == [[1, 2], [3, 4]]
assert I.get(2, 2) == 1
assert rectangle.to_list() == [[1, 2, 3], [4, 5, 6]]
```

## Matrix Properties

### Shape and Type

Read the shape, dtype and storage representation as properties.

```python
rows, cols = A.shape
assert (rows, cols) == (3, 3)
dtype = A.dtype
assert not A.is_sparse
```

### Checking Properties

Shape and structure flags are properties; the emptiness check is a method.

```python
assert A.is_square and A.is_symmetric and A.is_numeric
assert not A.is_empty()
```

## Matrix Operations

### Basic Arithmetic

Elementwise transforms and norms return numerical outputs. Use positive inputs for a finite real logarithm.

```python
positive = gr.num_array([1.0, 2.0, 3.0, 4.0]).reshape(2, 2)
assert A.abs().to_list() == A.to_list()
assert positive.log().get(0, 0) == 0.0
assert A.exp().get(0, 0) == 1.0
assert A.norm() == 2.0
assert A.norm_l1() == 4.0
assert A.norm_inf() == 1.0
```

### Activation Functions

These activations operate on numerical matrices; they are not a complete model API.

```python
activation_input = gr.num_array([-1.0, 0.0, 1.0]).reshape(1, 3)
assert activation_input.relu().to_list() == [[0, 0, 1]]
assert activation_input.sigmoid().get(0, 1) == 0.5
```

### Statistical Operations

Global reductions return scalars. Axis 0 reduces down rows, returning one value per column; axis 1 reduces across columns.

```python
assert A.max() == 1 and A.min() == 0
assert A.sum() == 4 and abs(A.mean() - 4 / 9) < 1e-12
assert A.max_axis(0).to_list() == [1, 1, 1]
assert A.sum_axis(1).to_list() == [1, 2, 1]
```

### Matrix Multiplication

Use the matrix-matrix operator. Represent a vector as a one-column matrix when using this operator.

```python
two_step = A @ A
column = gr.num_array([1, 2, 3]).reshape(3, 1)
assert two_step.to_list() == [[1, 0, 1], [0, 2, 0], [1, 0, 1]]
assert (A @ column).to_list() == [[2], [4], [2]]
```

## Accessing Matrix Data

### Row and Column Access

Access an individual row or column as a numerical array.

```python
assert A.get_row(0).to_list() == [0, 1, 0]
assert A.get_column(1).to_list() == [1, 0, 1]
assert [row.to_list() for row in A.iter_rows()] == A.to_list()
```

### Conversion

Use the nested list form for dense data or flatten in row-major order. Keep the axis labels if you will map results back to graph entities.

```python
flat = A.flatten().to_list()
assert flat[:3] == [0, 1, 0]
assert A.to_list() == A.data
assert A.columns == A.row_labels
```

## Sparse vs Dense

### Checking Sparsity

Request sparse adjacency for a sparse export rather than relying on an automatic density heuristic.

```python
S = g.view().adjacency_matrix(sparse=True)
assert S.is_sparse and S.shape == A.shape
assert S.get(0, 1) == 1
```

### Converting

Densification allocates space for the logical shape. Keep sparse inputs sparse if the operation supports them.

```python
dense_A = S.dense()
assert not dense_A.is_sparse
assert dense_A.to_list() == A.to_list()
```

## Common Patterns

### Pattern 1: Spectral Analysis

Use the supported undirected spectral path. Signs and bases can differ across solvers; verify output shape and preserved node labels before comparing geometry. See the [spectral embedding contract](../api/spectral-embedding.md).

```python
coordinates = g.spectral_embedding(2)
assert coordinates.shape == (3, 2)
assert coordinates.row_labels == A.row_labels
```

### Pattern 2: Power Iteration

A matrix power applies the same matrix repeatedly. For this unweighted adjacency, entry (i, j) of the square counts two-step walks.

```python
assert A.power(2).to_list() == two_step.to_list()
assert A.power(2).get(0, 2) == 1
```

### Pattern 3: Adjacency Properties

This density formula applies only to a simple undirected graph without self-loops. Weighted or parallel entries require a different definition.

```python
n = A.shape[0]
edges = A.sum() / 2
density = edges / (n * (n - 1) / 2)
assert abs(density - 2 / 3) < 1e-12
```

### Pattern 4: Degree Calculation

For this simple undirected graph, row sums equal the degrees. With directed adjacency, rows count outgoing edge mass and columns count incoming edge mass; edge weights change the sums.

```python
assert A.sum_axis(1).to_list() == [1, 2, 1]
assert A.sum_axis(0).to_list() == [1, 2, 1]
```

### Pattern 5: Matrix to NumPy

This example requires optional NumPy. Convert the matrix contents explicitly and keep the axis labels alongside the resulting array.

```python
import numpy as np

np_matrix = np.asarray(A.to_list())
assert np_matrix.shape == A.shape
assert np_matrix[0, 1] == 1
```

### Pattern 6: Feature Matrix

The feature export takes numeric columns in sorted-name order; retain row labels with any output you plan to join. Check the [feature conversion rules](../api/matrix-feature-conversion.md) before using missing values and large integers.

```python
X = g.to_matrix()
assert X.row_labels == [f"node_{a}", f"node_{b}", f"node_{c}"]
assert X.columns == ["age", "score"]
assert X.to_list() == [[10, 1.5], [20, 2.5], [30, 3.5]]
```

### Pattern 7: Weighted Adjacency

Use the matrix returned by explicit weighted export when the calculation depends on edge mass. The same graph can also produce an unweighted adjacency.

```python
assert A.get(0, 1) == 1
assert W.get(0, 1) == 2
assert W.get(1, 2) == 3
```

## Matrix Transformations

### Apply Functions

When the built-in transformation you want is unavailable, use a callable on a small dense input and check the output; do not assume it has the throughput of a native operation.

```python
squared = positive.map(lambda value: value ** 2)
assert squared.to_list() == [[1, 4], [9, 16]]
```

### Neural Network Ops

For the available numerical primitives and their limits, see [neural primitives](neural.md). This example is a matrix calculation, not a training loop.

```python
hidden = activation_input.relu()
probabilities = hidden.softmax()
assert probabilities.shape == hidden.shape
assert abs(probabilities.sum() - 1.0) < 1e-12
```

## Performance Considerations

### Sparse Matrices

Sparse storage can avoid allocating zeros. Check the [CSR contract](../api/matrix-csr.md) before exchanging the buffers or using a numerical operation.

### Dense Operations

A dense matrix stores every entry. Choose it consciously; dimensions and the numerical routine's temporary workspace determine memory use, not graph density alone.

### Memory

A dense 10,000 × 10,000 matrix of f64 entries needs 800 MB for the raw values, before workspace, labels or Python materialization. Sparse storage depends on stored entries, indices and row offsets; measure the actual workload.

## Limitations

### Matrix Size

A selected view can keep a matrix export small when the task admits that selection. For local topology questions, consider direct graph traversal rather than materializing adjacency.

### Missing Operations

The matrix API is not a NumPy or SciPy drop-in. Check the [matrix topic contracts](../api/topics/matrices.md) before assuming that an operation supports your representation and dtype.

## Quick Reference

### Creating Matrices

| Need | Use |
| --- | --- |
| Adjacency | `g.adjacency_matrix()` |
| Weighted adjacency | `g.view().adjacency_matrix(weight_attr="weight")` |
| Feature matrix | `g.to_matrix()` |
| Identity | `gr.GraphMatrix.identity(n)` |

### Properties

`A.shape`, `A.dtype`, `A.is_sparse`, `A.is_square`, `A.is_symmetric`.

### Operations

`A @ B` for matrix multiplication; `A.sum()`, `A.sum_axis(1)` and
`A.norm()` for examples of reductions.

### Conversion

`A.dense()` for explicit densification, `A.flatten()` for a NumArray, and
`A.to_list()` for nested Python lists.

## See Also

- **[GraphMatrix API Reference](../api/graphmatrix.md)**: Complete method reference
- **[Graph Core Guide](graph-core.md)**: Getting matrices from graphs
- **[Subgraphs Guide](subgraphs.md)**: Subgraph matrices
- **[Arrays Guide](arrays.md)**: Working with array data
- **[Algorithms Guide](algorithms.md)**: Matrix-based algorithms
