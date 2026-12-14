# Canonical arrays and shared numeric primitives

`storage::array::BaseArray<T>` owns the shared column representation. The older
`storage::array::base::BaseArray` remains a compatibility metadata adapter with
its existing constructors, declared dtype and optional name. It stores a
canonical BaseArray<AttrValue>, rather than a separate Vec implementation.

`from_column`, `as_column` and `into_column` bridge the legacy adapter without
copying values. Clones may share immutable values; explicit `set`/`data_mut` use
copy-on-write so existing owned snapshots retain their contents. NumArray and
BoolArray keep their typed roles. This does not make graph-connected tables or
Subgraph values state-pinned; those ownership contracts remain AR4/26 work.

Compatible selection/reduction/ID operations delegate to canonical/shared native
implementations. Selection rejects every invalid position instead of silently
shortening output; boolean masks must match length. Canonical slice(start,length)
clamps safely without overflow; the legacy slice(start,end) keeps its end-index
convention through a thin adapter. Legacy text/bool min/max and metadata semantics
remain explicit compatibility behavior.

ID construction has checked try_from_node_ids/try_from_edge_ids variants and
rejects values outside signed attribute storage range. Infallible legacy wrappers
retain signatures but fail explicitly instead of wrapping IDs. Reading IDs rejects
negative/noninteger values; filtered reads omit invalid rows consistently.

`storage::numeric` owns scalar types, conversion policies, comparisons, norms,
typed reductions and accurate/checked accumulation. These primitives depend on
neither array nor matrix ownership. Matrix adapters preserve MatrixError while
using the shared kernels. Array/matrix numerical policy and output types remain
unchanged by relocation.

Existing `matrix::numeric_type`, `advanced_matrix::numeric_type`,
`array::numeric_arithmetic` scalar exports and `array::numeric_reductions` paths
remain compatibility imports of the same implementation/types. Native compatibility
fixtures and the numerical Python/regression/release corpus cover the migration.

## Checked Boolean mask shapes

Native `BoolArray.checked_and` and `checked_or` share one borrowed-input
truth-table kernel. Both require equal lengths, including zero/zero, and reject
mismatches before constructing an output mask. Inputs remain unchanged.

Owned and borrowed Rust `&` / `|` operators now return `GraphResult<BoolArray>`;
handle the result with `?` or an explicit match. For example,
`let mask = (&left & &right)?;`. Earlier versions silently returned an empty mask
on mismatches, hiding an invalid domain. This is an intentional native API
correction for 0.6.0, matching checked matrix operator outputs. Unary `!` still
returns a Boolean mask of the same length. Applying a mask also requires an exact
length match; there is no implicit scalar broadcasting for these mask operations.

`BoolArray.count()` counts true entries. Property `BaseArray.count()` counts
non-null values, while typed `NumArray.count()` counts its present elements.
Python's typed Boolean NumArray retains its documented numeric semiring and
count-length semantics. These methods retain their distinct input contracts.


## Numeric summaries and property metadata

The older native `storage::array::base::BaseArray.describe()` remains a numeric
summary with f64 `count/sum/mean/min/max` fields. It skips nonnumeric properties
(including Boolean values), includes compact integers, and returns an empty map
when there are no numeric observations. Shared exact accumulation retains integer
residuals and divides before final rounding for the mean, so a finite mean can
survive an overflowing sum. Numeric NaNs now propagate to sum/mean/extrema instead
of producing false extrema sentinels; infinities retain IEEE behavior. This
infallible summary is distinct from checked logical sum/mean errors, and its
f64 output can represent sums outside the i64 property range.

Python `BaseArray.describe()` remains metadata-only. Its `count/non_null/null/unique`
fields come from native `metadata_summary()`; `unique` includes Null while
`nunique()` excludes it. Logical property equality/hash and first occurrences are
preserved, rather than imposing typed numeric unique equivalence. The existing
`dtype()` accessor supplies the metadata dtype field. Property summary and unique
preparation run outside the GIL over immutable owned values; conversion to Python
occurs after reacquiring it. Existing native property-array unique APIs share the
same core implementation.

```python
from groggy import BaseArray

array = BaseArray([1, None, 1])
assert array.describe() == {"count": 3, "non_null": 2, "null": 1,
                            "unique": 2, "dtype": array.dtype()}
assert array.unique().to_list() == [1, None]
assert array.nunique() == 1
```
