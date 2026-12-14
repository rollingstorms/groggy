# Finite current-array exit inventory — 29.3

Runtime **51e84d7f**; no implementation or API change in this inventory. The
[count/shape slice](array-count-shape-contracts-2026-12-14.md) passes 1,891 native /
5,364 packaged Python / 343 examples and the 21-job / 19-wheel matrix. Those
results qualify its stated contracts, not every possible arithmetic domain.

This map gives the existing 29.3 parent a finite exit. It does not add stable rows,
new numerical features, NumPy syntax parity or broader broadcasting. Owner-approved
current property widths and supported shapes remain authoritative. Matrix methods,
decomposition gradients, production budgets and universal acceleration retain
29.4/29.5/29.6/29.26 and their existing scopes.

## Current families and evidence

| Family | Provided path and contract | Existing evidence / remaining reconciliation |
| --- | --- | --- |
| Typed array arithmetic | `numeric_arithmetic.rs` owns checked add/subtract/multiply, scalar/reversed scalar arithmetic, true division, typed dot, norm, casts and attribute transfer. Python NumArray marshals five dtypes to these paths. Arrays require matching dtype/length for arithmetic; scalar broadcasts are explicit; division returns f64 and zero divisors reject. Checked integer arithmetic returns errors; float/Boolean semantics remain documented. | `numarray_arithmetic.rs`, `test_numarray_arithmetic.py`, `numarray_bridge_boundaries.rs`, `test_numarray_bridge_boundaries.py`; [contract](../../docs/api/numarray-arithmetic.md). Account separately for trait-bound native legacy `add -> Option` and `multiply`, without pretending they are new Python methods. |
| Comparisons and membership | Native scalar conversion/comparison retains integer information and IEEE unordered NaN comparisons. Attribute predicates distinguish numeric and logical domains; numeric query lowering shares the scalar implementation. | `property_numeric_predicates.rs`, `test_property_numeric_predicates.py`, `lazy_scalar_arrays.rs`, typed arithmetic tests; [predicate contract](../../docs/api/property-numeric-predicates.md). |
| Typed reductions | Generic NumArray statistical methods use the NumericType adapter; direct typed helpers and historical SIMD/auto/selection entry points share kernels. Sum/mean/extrema/sample dispersion/median use the established f64/Option/IEEE outputs. Percentile/Pearson also have native methods. | `numarray_reductions.rs`, `numarray_percentiles.rs`, `numarray_correlation.rs`, `test_numarray_reductions.py`; [contract](../../docs/api/numarray-reductions.md). Native percentile/Pearson/numeric-summary availability does not imply corresponding Python methods. SIMD names are reference compatibility APIs, not measured acceleration claims. |
| Logical value-column reductions | Both BaseArray adapters delegate sum/mean and supported extrema/statistics to shared logical-column kernels. Null skipping, unsupported/nonfinite errors, checked i64 sums and f64 statistics differ deliberately from typed IEEE reductions. | `array_reductions.rs`, `test_array_reductions.py`, `array_foundation_compatibility.rs`; [contract](../../docs/api/array-reductions.md). The older native numeric `describe()` is the concrete exception below. |
| Count/identity metadata | Shared non-null count serves scalar/meta, BaseArray and table collections; absent meta attributes produce no output. Typed NumArray unique-count shares native unique equivalence. Logical property uniqueness instead uses AttrValue equality/hash, with documented null inclusion differences. | `meta_reaggregation.rs`, `test_count_null_contract.py`, `table_collection_reductions.rs`; [qualified corrections](array-count-shape-contracts-2026-12-14.md). Property-array FFI unique/metadata loops still need consolidation, preserving their existing output policy. |
| Boolean masks | Native checked and owned/borrowed `&`/`|` reject unequal lengths, unary `!` preserves shape, apply_mask requires an exact domain. Native true-count differs from typed element count and property non-null count. | `boolean_shape_contract.rs`, core BoolArray tests, [migration](../../docs/api/array-numeric-foundation.md#checked-boolean-mask-shapes). Python NumArray's Boolean semiring is not a claim that every native mask operator is exposed as Python syntax. |
| Selection, IDs and ownership | Shared slice normalization covers negative/default/extreme steps; fancy indices require exact positions, masks require exact lengths, unsigned IDs must fit signed storage. Owned numeric/column outputs and legacy metadata adapters preserve copy-on-write boundaries. | `array_slice_boundaries.rs`, `test_array_slice_boundaries.py`, bridge and foundation suites; [slicing](../../docs/api/array-slicing.md), [foundation](../../docs/api/array-numeric-foundation.md). Graph-handle liveness/legacy reader ownership remains in its graph rows. |
| Ragged/projected groups | ArrayArray typed/ragged numeric methods retain group order/keys, declared empty/IEEE behavior and typed integer hints. Explicit numeric projection includes Boolean zero/one, skips nonnumeric properties and may round large integers to f64. Group table materialization now stores f64. | `arrayarray_reductions.rs`, `test_arrayarray_reductions.py`; [contract](../../docs/api/arrayarray-reductions.md). Native element count and projected numeric count have different input sets; no blanket count unification is inferred. |
| Attribute statistics/windows | Canonical attribute helpers own quantile, paired correlation/covariance, rolling/expanding/cumulative statistics, shift and fractional change. Their precise null/ddof/error/output policies remain operation-specific. | `attribute_statistics_checked.rs`, `attribute_windows_checked.rs` and matching Python suites; `attribute-statistics-contract-2026-10-22.md`, `attribute-window-contract-2026-10-22.md`. These completed slices should be reused, not reimplemented. |
| Table numeric consumers | Table aggregation/pivot/sort/describe and grouped collection reducers use shared numeric adapters while preserving key identity, output rows and no-cell rules. Metadata-only and numeric summaries are distinct APIs. | `table_numeric_checked.rs`, `table_collection_reductions.rs` and matching Python suites; [numeric dispatch](../../docs/api/table-numeric-dispatch.md), [collection contract](../../docs/api/table-collection-reductions.md). Table writeback/join identity stays in its existing ownership rows. |

Source owners above are under `src/storage/array/`, `src/storage/numeric/`,
`src/storage/table/`, `src/subgraphs/hierarchical.rs`; Python adapters are in
`python-groggy/src/ffi/storage/array.rs` and `num_array.rs`. Test paths are under
`tests/`. This is a family/delegation map, not an exhaustive per-method certification.

## Concrete remaining blocker: legacy native numeric summary

`storage::array::base::BaseArray::describe()` has its own projection and naive
floating sum in `src/storage/array/base.rs`. On the qualified native library:

- Input: `[SmallInt(2), Int(i64::MAX), Int(1), Int(-i64::MAX), Null]`.
- Shared `sum()` is `Int(3)` and logical non-null count is **4**.
- Legacy numeric summary reports **count=3, sum=0, mean=0**; expected numeric
  summary is **count=4, sum=3, mean=0.75**.

The compact integer is omitted and cancellation is lost after premature f64
conversion. This is an existing 29.3 numerical-consistency defect, not a new feature
or a regression introduced by today's count fix. It is not repaired here.
[Reproducer/output/library hash](../benchmarks/array-operator-inventory-diagnostics-2026-12-14.json).

Fix this numeric-summary path using authoritative typed/accurate kernels while
preserving its numeric projection, output shape and explicit empty/IEEE/error
policy. Include compact integers and cancellation tests. Do not replace Python
BaseArray.describe with that API: Python's existing summary is metadata
(`count/non_null/null/unique/dtype`), not this numeric statistics dictionary.

## Separate AR5 bridge consolidation

Python BaseArray `unique` still implements a property HashSet loop in FFI even
though native `unique_values` already owns that policy. Its metadata `describe`
also recomputes non-null counts there. Delegate these paths to native authority,
preserving first occurrences, property equality/hash, unique-null inclusion,
metadata field names and the distinction from typed numeric unique. Keep FFI to
marshalling/errors and account for owned-worker/GIL boundaries in their existing
rows. This is existing AR5 consolidation, not a new data model. Correct existing bridge
outputs do not independently block 29.3 after its numerical/domain exit is met.

## Bounded validation and exit

After the legacy numeric-summary repair, reconcile every provided arithmetic,
comparison, reduction, conversion and selection spelling with the mapped native
path and its existing domain regressions. Use the current accepted type and shape
scope; do not require broader broadcasting or add unpromised Python methods just
to make surfaces look identical. Record any actual uncovered promised combination
under this parent, then close 29.3 when the finite map and final-source gates pass.
Matrix/decomposition/performance and broad service obligations stay separate.

Native NumericType includes i128 even though Python exposes no int128 dtype.
Additional standalone diagnostics preserve sum=1 for `[MAX,1,-MAX]`, variance=0.5
for `[MIN,MIN+1]` and variance=1 for `[MAX-2,MAX-1,MAX]`. These bounded checks are
in the diagnostic receipt; they are not added to the 1,891 suite count or a claim
of arbitrary precision/general i128 certification.

Two stale documentation descriptions were corrected while building this map:
ragged table materialization is f64, and generic typed statistics use NumericType
rather than historical floating-only bounds. No runtime or owner decision changed.
