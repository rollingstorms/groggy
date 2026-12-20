# Matrix callbacks and owned Python conversions

`matrix.apply(function)` and its alias `matrix.map(function)` return an owned
dense f64 matrix with one callback result per input cell. `matrix.filter(predicate)`
keeps each cell whose predicate returns a Python Boolean and replaces other cells
with zero. It preserves shape; it does not select rows or columns.

Callbacks run in the established **column-first** order: all rows of column zero,
then all rows of column one. Every logical cell is visited, including implicit CSR
zeros. Callback outputs preserve positional column names and row labels, including
repeated names and `(0, N)` or `(N, 0)` shapes. Inputs remain unchanged. Callback
exceptions and invalid result types propagate to the caller.

Rust owns checked value capture and result construction. Native owned snapshots
now prepare callback payloads directly, without reconstructing intermediate
GraphMatrix owners. Callback values and labels move through the result wire;
filter masks update their captured buffer in place. Dense results can use physical
column-major storage, preserving all logical row-major readers and conversions.
Aligned matrix storage is still allocated/copied on the receiving thread; this
is not a general zero-copy promise. Python callbacks execute
with the GIL; owned numerical preparation/construction can release it. Arbitrary
callbacks have no derivative contract, so tracked inputs reject before the first
callback. Detach explicitly when an untracked result is intended. This does not
introduce callback differentiation or a performance guarantee. Capturing logical
cells and building dense outputs costs O(rows × columns) storage, including for CSR.

`to_list()`, `to_dict()` and `flatten()` use the same checked native logical
row-major transfer instead of substituting zeros on failed reads. `to_list()`
returns one list per row; `to_dict()` also preserves shape and reports float64.
`flatten()` returns an owned NumArray in row-major order. These conversions are
explicit copies and do not preserve matrix shape in the flattened vector.

```python
from groggy import GraphMatrix

m = GraphMatrix.from_data([[1.0, 3.0], [2.0, 4.0]])  # columns
seen = []
def record(value):
    seen.append(value)
    return value + 10
assert m.map(record).to_list() == [[11.0, 12.0], [13.0, 14.0]]
assert seen == [1.0, 3.0, 2.0, 4.0]
assert m.filter(lambda value: value > 2).to_list() == [[0.0, 0.0], [3.0, 4.0]]
assert GraphMatrix.zeros(3, 0).map(lambda value: value).shape == (3, 0)
assert list(m.flatten()) == [1.0, 2.0, 3.0, 4.0]
```

## Symmetry and empty sparse reductions

`is_symmetric` and native `MatrixProperties.analyze` agree: a valid empty square
matrix is symmetric, rectangular matrices are not, and any NaN diagonal or pair
fails. Matching infinities are equal; opposite infinities are not. Unequal finite
pairs retain the existing absolute tolerance of strictly less than 1e-10. Failed
reads, malformed CSR metadata and unsupported view/lazy storage return false.
This structural probe does not relax the finite-input requirements of solvers.

Global minimum/maximum return None for valid empty matrices; square empty trace
returns zero. Empty CSR inputs are validated before those identities are returned.
Malformed sparse storage raises an error instead of looking like valid empty data.
