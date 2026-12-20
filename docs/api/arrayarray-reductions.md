# ArrayArray numeric reductions

Item 29.13 routes native `ArrayArray<f64>` sum/mean/min/max/sample std through
the shared Rust numerical kernels. Ragged arrays retain their order and lengths;
input data and keys stay unchanged. Empty inner arrays still produce zero for
these legacy Vec<f64> APIs. Finite singleton std is zero; NaNs propagate to every
reduction, and nonfinite std is NaN, including singletons. Floating cancellation,
overflow-safe means and independently scaled std follow the NumArray kernels.

## Numeric projection and Python

`ArrayArray<AttrValue>.numeric_arrays()` owns the existing numeric projection:
Int/SmallInt/Float/Bool values become f64; null/text/collection values are skipped.
Boolean values are zero/one. Preserve both group keys and their actual column name.
The Python bridge delegates conversion and multi-aggregation dispatch to Rust.
After item 29.18, statistical methods bypass the lossy projection and retain typed
integer hints through sum/mean and centered std; explicit to_type remains a float
projection.
Existing `count()` on the Python bridge counts projected numeric elements, while
native `ArrayArray<T>.count()` counts all elements. Neither meaning changes here.
Large integers still lose precision in explicit numeric_arrays/to_type conversion.
Typed integer-only statistical groups now retain i128 subtotals/differences until
f64 output. Mixed integer/float groups still have ordinary f64 working limits;
f64 results still cannot represent every i64 result.

The Python constructor remains empty-only; grouped table or subgraph attribute
extraction supplies populated containers. This repair does not introduce a new
constructor, null policy or strict schema.

## Tables and precision

Native reductions and single/multi-aggregation table results retain **f64**.
The shared materializer stores `Float64` properties, including finite values
outside f32 range and representable IEEE NaNs/infinities. It no longer narrows
these outputs to f32. Counts materialized by this ragged adapter retain their
existing floating result convention; native count vectors remain usize.
Legacy stored f32 inputs cannot regain lost precision. See
[f64 numerical results](float64-numerical-results.md) and
[table collections](table-collection-reductions.md) for their separate domains.

Single and multi-aggregation outputs preserve named keys, reject output names that
would overwrite keys, and reject duplicate or unknown multi-aggregation requests.
Multiple functions use one Rust dispatch path; Python only marshals names and errors.
Supported names remain mean/sum/min/max/std/count. Source containers stay unchanged.

Evidence: `tests/arrayarray_reductions.rs` covers cancellation, large means, tiny std,
ragged/empty/NaN input, numeric projection, key identity, f64 output range and output
collisions. `tests/test_arrayarray_reductions.py` covers grouped extraction, named keys,
single/multi aggregation, retained f64 output precision and flattening. Broader exact mixed-type
arithmetic, GIL release, throughput and query semantics remain separate work.

## Typed grouped integer statistics (29.18)

Single and multi-aggregation use one native typed reduction path, retaining original
i64 values until shared kernels finish. The regression cases include [MAX,1,-MAX]
summing to 1 and [MAX-2,MAX-1,MAX] having sample std 1. Numeric count uses the same
legacy inclusion rule without constructing a float column. Shared generic table
materialization preserves named keys and f64 results. Empty=0, bool-as-number,
skipping, IEEE behavior, count return types and output ownership stay unchanged.
This does not introduce arbitrary-precision mixed arithmetic; current floating
table results follow the implemented f64 storage contract.
