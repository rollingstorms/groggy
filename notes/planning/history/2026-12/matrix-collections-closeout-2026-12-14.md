# Matrix collections: actual numerical execution — 2026-12-14 / 29.4

Existing registered MatrixArray numerical methods now perform real native work.
**29.4 remains open** for the wider direct-matrix provided-method/domain exit;
this completes a concrete collection component, not that whole parent.
Master remains **226 checked / 42 open / 31 release-scope / 11 deferred**, with no
new stable rows or deferrals.

## Replaced placeholders and duplicated authority

**6c92fc55** introduces native `matrix::collection::MatrixArray` as the authority
for owned f64 matrix collections. The old FFI stored and manipulated Python matrix
wrappers directly, with numerical placeholder loops. Those numerical decisions
now belong to Rust; FFI handles conversions, error mapping and Python callbacks.

- Vertical stack consumes all inputs, allowing different row counts with matching
  columns. Bulk construction preserves all-CSR storage; mixed storage produces
  dense output. Positional labels follow the existing concatenation rules. The
  former implementation simply returned the first matrix.
- Chaining multiplication computes pairwise Hadamard products with strict length/
  shape checks. The former implementation copied the left inputs unchanged.
- Eigen methods use actual symmetric real spectra; eigenvalues flatten in source
  order, descending per matrix, and the mean weights actual eigenvalues equally.
  Dimension-derived proxy values are retired. Native solver errors propagate.
- Named unary transformations share existing native GraphMatrix methods. Unknown
  names reject, including on empty collections; they no longer silently do nothing.
- Native metadata summaries, checked size filtering and position resolution share
  collection authority. Callback and truth-conversion exceptions propagate instead
  of silently dropping records. Inputs and chaining wrappers are non-consuming.
- Collection table conversion and individual `to_table_for_streaming` share owned
  native coordinate capture. Every logical cell, including zero, is retained with
  checked i64 coordinates and f64 values. Invalid storage errors instead of becoming
  Null; collection conversion no longer discards failed matrices into an empty
  result. This is an explicit logical-grid materialization, not graph identity.
- `subgraphs()` now explicitly reports unsupported graph interpretation instead
  of returning a fabricated empty collection. No implicit nodes/relations are
  invented. Its interpretation remains in the existing graph/interop scope.

The variable-size numerical bridge sends owned numerical snapshots/results across
`allow_threads`, including pure coordinate-column data. Python/table owners are
created on the caller thread. Supported tracked operations keep the GIL/native
tapes; unsupported tracked stack/correlation reject. This does not claim a
zero-copy capture, universal derivative coverage or universal GIL release.

**9717f404** makes non-consuming chaining receivers shared reads. A final
reproducer exposed `iterator.multiply(iterator)` failing with an unnecessary
mutable-borrow conflict; it now computes correctly. Fresh focused/full Python
and documentation gates pass again. Native core/manifests are byte-identical to
f1177e66, so its full native/Clippy/recovery/benchmark evidence remains applicable;
the final receipt records this distinction. Run 49406009455 was superseded for
this FFI-only correction and is not credited for final-source qualification.

## Owner-approved correlation contract

**f1177e66** implements the owner's accepted answer: an owned pairwise Pearson
matrix over equally shaped, logically flattened inputs, with NaN for undefined
correlations. Both axes follow collection order and use `matrix_INDEX` labels.
Empty collections yield 0×0; constant/insufficient/nonfinite pairs yield NaN,
including diagonal entries. The existing native Pearson kernel supplies numerical
policy; CSR flattening respects the established implicit expansion budget, and
explicit dense conversion opts into larger work. Unsupported tracked correlation
rejects. Python's old dimension-based scalar is intentionally replaced by a matrix.

The [API contract/example](../../../../docs/api/matrix-collections.md), scoped type stubs
and workbook record this decision. Ordinary Python floats remain f64; no new
property widths, graph publication behavior or service scope is introduced.

## Validation and performance boundary

Numerical runtime **f1177e665f0a0f3911cbd8f90a6985c474c3cb26**, with final readonly
FFI receiver correction **9717f4048c0f30b23b2517065369c9ae475f588f**, has ten focused native
collection cases and nineteen focused Python collection/GIL/helper cases passing.
The fresh unpacked wheel passes **5,385 Python / one skip / 52 expected validation
warnings / 344 maintained examples**; the foundation example is also checked
separately. Native cases cover sparse stacking without logical-grid expansion,
logical layouts, positional labels, actual spectra, shapes, tracked behavior,
invalid storage/size, extreme indices and correlation undefined/expansion domains.
Independent Python NumPy comparisons cover the pairwise Pearson result.

Full local gates pass **1,912 native / 53 ignored**, including ten doctests across
278 suite result groups, strict all-target Clippy/root formatting, and separate
serial checkpoint-process recovery. The editable release build and fresh wheel
retain three preexisting FFI warnings. All **508 production / 63 packaged Python
files** match the pinned runtime/wheel. Python 3.8 syntax, scoped Black/isort and
changed FFI rustfmt checks pass. [Local receipt](../../../benchmarks/history/2026-12/matrix-collections-local-qualification-2026-12-14.json)
and [wheel receipt](../../../benchmarks/history/2026-12/matrix-collections-wheel-qualification-2026-12-14.json)
retain source/configuration and gate-log hashes.

The [final platform run](https://github.com/rollingstorms/groggy/actions/runs/49409954434)
passed **21 required jobs / 19 wheel combinations**, native gates and source rebuild; publication was skipped. The [CI receipt](../../../benchmarks/history/2026-12/matrix-collections-ci-qualification-2026-12-14.json) includes an independently downloaded source archive whose 508 production files match exact candidate 9717f404. Only Linux CPython 3.12 runs the full Python/docs suite; other wheels run smoke checks. CI resolves ignored locks independently. This certifies collection source, not subsequent changes. Earlier run 49404488833/local gates were
superseded when the owner approved the correlation return contract; they are not
credited as final-source qualification. The earlier pool-only source has a
separate successful 21-job/19-wheel receipt, which does not qualify these changes.

**9bc2598f** adds the native `matrix_collections` benchmark: bulk stack versus
repeated correct native concatenation, dense/CSR 32×32 inputs at 1/10/100 matrices,
seven observations per algorithm with alternating order. Identical full values
are checked before measurement; each observation checks shape/storage/checksum.
Fixture construction, checks and output destruction are excluded. Requested
allocation calls/bytes are not RSS or peak memory; this does not measure Python
snapshot/GIL costs. The former placeholder is an invalid performance baseline
because it returned only one input. [Raw final-source observations](../../../../benches/results/matrix-collections-2026-12-14.json)
record six cases / 84 observations, compiler/source/binary hashes, UTC interval and
machine load, after local builds/tests finished. At 100 input matrices:

| Storage | Bulk median | Repeated median | Bulk requested bytes | Repeated requested bytes |
| --- | --- | --- | --- | --- |
| Dense | 0.285 ms | 15.916 ms | 2,459,966 | 124,337,208 |
| CSR | 0.034 ms | 2.216 ms | 79,086 | 11,555,544 |

The raw receipt retains every 1/10/100 case. Single-input bulk medians are about
6–8% slower than materialize, and dense single-input bulk requests 8,192 more
bytes; these small-input costs remain visible. These
are same-binary native controls of correct work, not an old-placeholder speedup,
RSS/peak-memory budget or Python/FFI acceleration claim. No headline was added to
main README.

## Concrete remaining exit

Continue the finite **direct GraphMatrix / UnifiedMatrix native and Python alias,
layout and documented-domain reconciliation**, reusing the completed arithmetic,
constructor/indexing, CSR, reductions, solve/refinement, conditioning and PCA
consumer fixtures. Collection numerical semantics are now implemented; graph
interpretation/unsupported frontend conversion and broad FFI ownership retain
their existing rows. Decomposition promises remain 29.5, throughput/budgets remain
29.6/29.26. Do not reopen completed numerical kernels or grow new stable rows.
