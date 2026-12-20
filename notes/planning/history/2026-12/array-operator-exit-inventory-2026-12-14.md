# Finite current-array exit inventory — 29.3

Current runtime **8efe96f4**. The [summary closeout](array-summary-exit-2026-12-14.md)
repairs the final concrete numerical blocker below and reconciles the provided
spellings. Its local gates pass **1,897 native / 5,373 packaged Python / 343 maintained
examples**, plus the new foundation example executed separately. The earlier
[count/shape qualification](array-count-shape-contracts-2026-12-14.md) remains
historical evidence for its own source. Neither gate certifies every possible
arithmetic domain.

This map gives the existing 29.3 parent a finite exit. It does not add stable rows,
new numerical features, NumPy syntax parity or broader broadcasting. Owner-approved
current property widths and supported shapes remain authoritative. Matrix methods,
decomposition gradients, production budgets and universal acceleration retain
29.4/29.5/29.6/29.26 and their existing scopes.

## Current families and evidence

| Family | Provided path and contract | Existing evidence / remaining reconciliation |
| --- | --- | --- |
| Typed array arithmetic | `numeric_arithmetic.rs` owns checked add/subtract/multiply, scalar/reversed scalar arithmetic, true division, typed dot, norm, casts and attribute transfer. Python NumArray marshals five dtypes to these paths. Arrays require matching dtype/length for arithmetic; scalar broadcasts are explicit; division returns f64 and zero divisors reject. Checked integer arithmetic returns errors; float/Boolean semantics remain documented. | `numarray_arithmetic.rs`, `test_numarray_arithmetic.py`, `numarray_bridge_boundaries.rs`, `test_numarray_bridge_boundaries.py`; [contract](../../../../docs/api/numarray-arithmetic.md). Account separately for trait-bound native legacy `add -> Option` and `multiply`, without pretending they are new Python methods. |
| Comparisons and membership | Native scalar conversion/comparison retains integer information and IEEE unordered NaN comparisons. Attribute predicates distinguish numeric and logical domains; numeric query lowering shares the scalar implementation. | `property_numeric_predicates.rs`, `test_property_numeric_predicates.py`, `lazy_scalar_arrays.rs`, typed arithmetic tests; [predicate contract](../../../../docs/api/property-numeric-predicates.md). |
| Typed reductions | Generic NumArray statistical methods use the NumericType adapter; direct typed helpers and historical SIMD/auto/selection entry points share kernels. Sum/mean/extrema/sample dispersion/median use the established f64/Option/IEEE outputs. Percentile/Pearson also have native methods. | `numarray_reductions.rs`, `numarray_percentiles.rs`, `numarray_correlation.rs`, `test_numarray_reductions.py`; [contract](../../../../docs/api/numarray-reductions.md). Native percentile/Pearson/numeric-summary availability does not imply corresponding Python methods. SIMD names are reference compatibility APIs, not measured acceleration claims. |
| Logical value-column reductions | Both BaseArray adapters delegate sum/mean and supported extrema/statistics to shared logical-column kernels. Null skipping, unsupported/nonfinite errors, checked i64 sums and f64 statistics differ deliberately from typed IEEE reductions. | `array_reductions.rs`, `test_array_reductions.py`, `array_foundation_compatibility.rs`; [contract](../../../../docs/api/array-reductions.md). The older native numeric `describe()` now shares accurate accumulation; its numeric projection/IEEE result remains distinct from checked logical reductions. |
| Count/identity metadata | Shared non-null count serves scalar/meta, BaseArray and table collections; absent meta attributes produce no output. Typed NumArray unique-count shares native unique equivalence. Logical property uniqueness instead uses AttrValue equality/hash, with documented null inclusion differences. | `meta_reaggregation.rs`, `test_count_null_contract.py`, `table_collection_reductions.rs`; [qualified corrections](array-count-shape-contracts-2026-12-14.md). Property-array FFI unique/metadata now delegate to detached native reads, preserving their existing output policy. |
| Boolean masks | Native checked and owned/borrowed `&`/`|` reject unequal lengths, unary `!` preserves shape, apply_mask requires an exact domain. Native true-count differs from typed element count and property non-null count. | `boolean_shape_contract.rs`, core BoolArray tests, [migration](../../../../docs/api/array-numeric-foundation.md#checked-boolean-mask-shapes). Python NumArray's Boolean semiring is not a claim that every native mask operator is exposed as Python syntax. |
| Selection, IDs and ownership | Shared slice normalization covers negative/default/extreme steps; fancy indices require exact positions, masks require exact lengths, unsigned IDs must fit signed storage. Owned numeric/column outputs and legacy metadata adapters preserve copy-on-write boundaries. | `array_slice_boundaries.rs`, `test_array_slice_boundaries.py`, bridge and foundation suites; [slicing](../../../../docs/api/array-slicing.md), [foundation](../../../../docs/api/array-numeric-foundation.md). Graph-handle liveness/legacy reader ownership remains in its graph rows. |
| Ragged/projected groups | ArrayArray typed/ragged numeric methods retain group order/keys, declared empty/IEEE behavior and typed integer hints. Explicit numeric projection includes Boolean zero/one, skips nonnumeric properties and may round large integers to f64. Group table materialization now stores f64. | `arrayarray_reductions.rs`, `test_arrayarray_reductions.py`; [contract](../../../../docs/api/arrayarray-reductions.md). Native element count and projected numeric count have different input sets; no blanket count unification is inferred. |
| Attribute statistics/windows | Canonical attribute helpers own quantile, paired correlation/covariance, rolling/expanding/cumulative statistics, shift and fractional change. Their precise null/ddof/error/output policies remain operation-specific. | `attribute_statistics_checked.rs`, `attribute_windows_checked.rs` and matching Python suites; `attribute-statistics-contract-2026-10-22.md`, `attribute-window-contract-2026-10-22.md`. These completed slices should be reused, not reimplemented. |
| Table numeric consumers | Table aggregation/pivot/sort/describe and grouped collection reducers use shared numeric adapters while preserving key identity, output rows and no-cell rules. Metadata-only and numeric summaries are distinct APIs. | `table_numeric_checked.rs`, `table_collection_reductions.rs` and matching Python suites; [numeric dispatch](../../../../docs/api/table-numeric-dispatch.md), [collection contract](../../../../docs/api/table-collection-reductions.md). Table writeback/join identity stays in its existing ownership rows. |

Source owners above are under `src/storage/array/`, `src/storage/numeric/`,
`src/storage/table/`, `src/subgraphs/hierarchical.rs`; Python adapters are in
`python-groggy/src/ffi/storage/array.rs` and `num_array.rs`. Test paths are under
`tests/`. This is a family/delegation map, not an exhaustive per-method certification.

## Repaired blocker: legacy native numeric summary

`storage::array::base::BaseArray::describe()` has its own projection and naive
floating sum in `src/storage/array/base.rs`. On the qualified native library:

- Input: `[SmallInt(2), Int(i64::MAX), Int(1), Int(-i64::MAX), Null]`.
- Shared `sum()` is `Int(3)` and logical non-null count is **4**.
- Legacy numeric summary reports **count=3, sum=0, mean=0**; expected numeric
  summary is **count=4, sum=3, mean=0.75**.

The compact integer is omitted and cancellation is lost after premature f64
conversion. This is an existing 29.3 numerical-consistency defect, not a new feature
or a regression introduced by today's count fix. It is repaired by **79e5256a** at the current runtime.
[Reproducer/output/library hash](../../../benchmarks/history/2026-12/array-operator-inventory-diagnostics-2026-12-14.json).

The shared numeric-summary path includes compact integers, retains integer residuals,
and divides before final rounding. It skips null/nonnumeric properties, returns an
empty map for no numeric values, propagates numeric NaNs to all statistics and
retains IEEE infinities. Its five f64 outputs remain distinct from checked logical
sum/mean errors. `legacy_numeric_summary.rs` covers cancellation, overflowing sums
with finite means, signed-zero ties, projection and immutable inputs. Python
BaseArray.describe remains metadata; it was not changed to numeric statistics.

## Separate AR5 bridge consolidation

**faad0417** moves Python BaseArray `unique` and metadata `describe` to native
`distinct_values` / `metadata_summary`. Their preparation runs outside the GIL on
owned immutable values; conversion runs with the GIL. Legacy native unique also
shares this distinct-value authority. First occurrences, property equality/hash,
unique-null inclusion and metadata field names are preserved. This completes
these concrete AR5 duplications; other FFI helpers and broad AR5 remain open.

## Bounded validation and exit

The source-pinned [declaration manifest](../../../benchmarks/history/2026-12/array-operator-exit-surface-2026-12-14.json)
records 17 numerical/array source owners, compatibility imports, hashes, and
**76 BaseArray / 41 NumArray Python method declarations**. Each Python declaration
belongs to exactly one recorded semantic group; this is an alias reconciliation,
not 117 new tests or a claim that Python exposes every native routine.

| Provided spelling group | Shared path and finite evidence |
| --- | --- |
| NumArray `+/-/*`, reversed scalar forms, `/`, reversed `/`, `dot`, `norm` | `numeric_arithmetic` and `numeric::scalar`; five Python dtypes, scalar/array mismatch, range, overflow, exact integers, nonfinite and empty cases are in arithmetic/bridge suites. Explicit forward scalar zero now rejects even with empty input (`ed5fad22`); reverse division by an empty array remains empty. |
| Native `add`, `multiply` | `add -> Option` wraps checked addition, preserving `None` on invalid shape/overflow and its `Add` trait bound. `multiply(f64)` retains its `Mul<f64, Output=T>` bound and elementwise IEEE floating behavior; neither is an extra Python method. Existing NumArray unit/arithmetic suites cover these paths. |
| Typed `sum/mean/min/max/std/var/median`, native `std_dev/variance/percentile/correlate/describe`, `*_simd`, `*_auto`, `median_optimized` | NumericType adapters and canonical `numeric::reductions`; aliases preserve the established Option/f64/IEEE/sample conventions. Reduction suites include empty, special values and lengths around SIMD/auto cutoffs. SIMD names do not establish acceleration. Native typed percentile accepts a fraction 0–1. |
| Logical `sum/mean/median/std/var/min/max/count`, native legacy adapters | Canonical value-column reductions/counts; logical mixed/null/unsupported/range behavior is operation-specific and tested independently from typed IEEE behavior. Native legacy describe uses the corrected summary above. |
| Both Python classes' six comparison dunders; native scalar/query comparison | Canonical scalar predicates preserve exact integer comparisons and unordered NaNs. Property predicates and numeric query lowering retain their documented Boolean/logical domains; no coerced common-f64 blanket comparison. |
| `to_type`, attribute inference/compatibility, `to_num_array`, native attributes/inputs/ID transfer | Shared conversion policies and checked ID bounds; bridge/boundary suites cover nonintegral/nonfinite/range/null cases. Python ordinary floats remain f64. New property widths and Python int128 are not added. |
| `__getitem__`, `head/tail`, native slices/take/masks, `reshape` | Common slice/index normalization, exact masks and position checks. NumArray reshape transfers explicitly into the existing matrix path; its matrix algebra remains 29.4. Native ArrayOps/container iteration is ordinary collection behavior, not another numerical kernel. |
| `unique/nunique`, property metadata `describe`, null inspection/fill/drop, value counts | Property AttrValue equality differs deliberately from typed numeric equality. New property-summary suites cover empty/all-null/null-inclusion/first-occurrence and no graph publication. Existing null/identity suites cover remaining helpers; their broader FFI consolidation is AR5. |
| `quantile(s)`, `percentile/get_percentile/percentiles`, `corr/cov`, rolling/expanding/cumulative/shift/fractional change | Checked attribute statistics/windows own these methods. Property percentiles use 0–100 and delegate after conversion to quantile 0–1; Python `percentile` and `get_percentile` are aliases. Existing checked native/Python suites remain their domain evidence. |
| ArrayArray group methods and table numeric consumers | The ten-family map above covers group projection, order, key identity, count distinctions and table numeric dispatch. Table writeback and graph identity are separate obligations. |

The manifest also lists collection mutation, callbacks, string/HTML presentation,
`__getattr__` forwarding and table construction in an explicit interop group.
They are not additional numeric operators or claims of universal callback/graph
ownership safety. Specialized node/edge/meta arrays and eager/lazy graph iterators
remain reader/liveness/DSL obligations; no graph-aware behavior is certified by
closing this numerical row. ArrayOps' len/get/iter/lazy_iter/to_vec are collection
adapters. QueryEvaluator numeric comparisons already share scalar predicates;
full graph/query-language semantics retain their own rows.

This reconciles the finite provided numerical spellings with existing domain
regressions and the final-source gates. It adds no unpromised Python methods or
broadcasting parity. **29.3's finite current-operator exit is met**; matrix,
decomposition, performance and graph/FFI obligations remain in their existing rows.
The exact summary's measured slowdown is explicit under 29.6/29.26, not silently
turned into a new correctness blocker or an unrecorded feature deferral.

Native NumericType includes i128 even though Python exposes no int128 dtype.
Additional standalone diagnostics preserve sum=1 for `[MAX,1,-MAX]`, variance=0.5
for `[MIN,MIN+1]` and variance=1 for `[MAX-2,MAX-1,MAX]`. These bounded checks are
in the diagnostic receipt; they are not added to the 1,891 suite count or a claim
of arbitrary precision/general i128 certification.

Two stale documentation descriptions were corrected while building this map:
ragged table materialization is f64, and generic typed statistics use NumericType
rather than historical floating-only bounds. No runtime or owner decision changed.
