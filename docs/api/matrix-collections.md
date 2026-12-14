# Matrix collections

The registered `groggy._groggy.MatrixArray` class owns f64 GraphMatrix values.
It is also returned by collection APIs; it is not a new top-level `groggy` export.
Native `matrix::collection::MatrixArray` owns its numerical and metadata behavior.
Python performs argument/result translation and callback invocation.

- `stack()` vertically concatenates every matrix, requiring matching column counts.
  Different row counts are allowed. All-CSR input stays CSR; mixed input produces
  owned dense output. Column names come from the first matrix. Row labels combine
  when every input supplies valid labels. Empty collections, invalid shapes/labels
  and tracked stacking reject. This is bulk construction, without repeated growing
  concatenations.
- `iter().multiply(other)` computes pairwise **Hadamard** products, requiring equal
  collection lengths and matching corresponding shapes. It preserves the input
  collections. Use individual GraphMatrix matrix products for matrix multiplication.
- `iter().eigen()` returns actual real symmetric eigenvalues, descending within each
  matrix and flattened in collection order. Nonsquare, nonsymmetric, nonfinite or
  unsupported solver domains reject through the existing native solver.
  `mean_eigenvalue()` weights all eigenvalues equally, not all matrix sizes equally;
  no observations return zero. These methods return plain numerical values.
- `iter().transform(name)` supports `transpose`, `abs`, `exp`, `log`, `sqrt`, `relu`,
  `sigmoid`, `tanh` and `gelu`, using the corresponding native GraphMatrix method.
  Unknown names reject even for empty collections. Supported native derivative
  bindings remain supported; tracked inputs execute on the GIL path.
- `dimension_stats()` summarizes row counts. `stats_summary()` summarizes checked
  element counts. Empty collections return empty dictionaries. `filter_by_size`
  uses actual element counts; metadata arithmetic overflow rejects.
- `filter(predicate)` and its chaining counterpart preserve order and propagate
  both callback and truth-conversion errors. Failed selection leaves the collection
  unchanged; external side effects inside a caller's callback are caller-owned.
- `table()` returns one owned coordinate table per matrix. The same native capture
  backs `GraphMatrix.to_table_for_streaming()`. Columns are `row`, `column`, `value`;
  every logical cell, including zero, appears in row-major order. Coordinates use
  checked i64 values and cells retain f64 precision. Invalid storage errors rather
  than substituting Null or skipping an entire matrix. This explicitly materializes
  the logical grid, including for CSR input; it is not a graph/edge identity export.

Heavy untracked collection operations capture owned numerical inputs, compute and
prepare result data outside the GIL, then create Python/table owners on the caller
thread. Input capture and output reconstruction have allocation/copy costs. These
are owned results, with no graph mutation/publication or live writeback authority.
The chaining wrapper is non-consuming; shared read receivers allow an iterator
to be its own multiplication operand. `collect()` returns its owned matrix values.

## Intentional corrections and open contracts

Older stack/product/transform methods returned unchanged inputs, eigen methods
returned dimensions, and table conversion swallowed errors and returned an empty
collection. Those outputs were placeholders, not valid numerical behavior.
Callback exceptions were also silently discarded. The corrected methods perform
actual native computation and report unsupported domains explicitly.

`correlation_matrix()` now returns an owned pairwise Pearson matrix, replacing the
former scalar dimension proxy. Source shapes must match exactly; cells are compared
in logical row-major order. Output axes follow collection order, labeled
`matrix_0`, `matrix_1`, etc. Undefined correlations (constant, insufficient or
nonfinite observations) are NaN, including diagonal entries. No matrices yield a
0×0 result. Sparse inputs follow the existing implicit dense-input budget before
flattening; explicit dense conversion opts into larger work. Tracked correlation
inputs reject because no correlation derivative binding is provided.
`subgraphs()` raises `NotImplementedError`: numerical values alone do not
specify graph identity, relation direction or interpretation. That graph-interpretation contract stays in the existing roadmap; no extra stable
checklist row is added.

```python
from groggy import GraphMatrix
from groggy._groggy import MatrixArray

left = GraphMatrix.from_data([[1., 3.], [2., 4.]])  # Columns, giving two rows.
right = GraphMatrix.from_data([[5.], [6.]])
collection = MatrixArray([left, right])
assert collection.stack().shape == (3, 2)
assert collection.table()[0]["value"].to_list() == [1., 2., 3., 4.]
assert collection.iter().transform("transpose").collect()[1].shape == (2, 1)

spectra = MatrixArray([GraphMatrix.from_data([[10., 0.], [0., 6.]]),
                       GraphMatrix.from_data([[2.]])])
assert spectra.iter().eigen() == [10., 6., 2.]
assert spectra.mean_eigenvalue() == 6.
correlations = MatrixArray([left, left]).correlation_matrix()
assert correlations.shape == (2, 2)
assert abs(correlations.get(0, 1) - 1.) < 1e-12
```
