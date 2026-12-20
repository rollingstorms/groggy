# Matrix statistics and entrywise norms

`GraphMatrix.norm()` is the Frobenius norm. `norm_l1()` sums absolute
entries; `norm_inf()` returns the largest absolute entry. These last two are
entrywise norms, not induced matrix norms. Empty matrices return zero. All
three propagate NaN, validate storage/layout metadata and return native
`GraphResult<f64>` (Python floats or exceptions). A scaled accurate sum of normalized squares
avoids intermediate squaring overflow/underflow; L1 uses the shared accurate sum kernel.

Global means and axis statistics use checked logical layouts. CSR operations
reduce stored entries and account for implicit zeros analytically. Column
reductions build a CSR transpose once; they do not materialize the matrix.
Floating statistics remain approximate; a sparse group combination may round
differently from the equivalent dense computation.

Axis identifiers retain Groggy's existing convention: `Rows` / Python `0`
reduces each row, `Columns` / Python `1` reduces each column. Axis outputs
retain native T. Integer means divide exact integer quotients/remainders before
final truncation toward zero, including i128 extremes. Other integer statistics
truncate the computed f64 output and reject unrepresentable values. f64 values
at positive 2^63/2^127 no longer saturate to i64/i128 MAX during conversion.

Axis std/variance use the sample denominator N-1; column_variances and lower
`MatrixStats.std` use the population denominator N. Empty core means/axis
statistics return zero. The lower global MatrixStats mean/std preserve NaN for
empty input. Finite singleton dispersion is zero; nonfinite observations yield
NaN dispersion. Lower statistics retain integer differences until scaling,
and never store squared residuals in the input dtype.

Evidence: `tests/matrix_statistics_checked.rs` and
`tests/test_matrix_statistics_checked.py` cover independent dense references,
large sparse shapes, extreme ranges, integer offsets, invalid layouts,
nonfinite data and empty reductions. This establishes numerical/storage
behavior; release performance remains a separate gate.

## Identity, construction and earlier regression coverage

`GraphMatrix.eye(n)` and checked `identity(n)` produce diagonal identities.
Zero-sized identities and rectangular empty matrices retain their shapes.
The nested-list factory accepts **columns**, so `from_data([[1., 4.],
[2., 6.], [3., 8.]])` has shape `(2, 3)`, row standard deviations `[1., 2.]`
and row variances `[1., 4.]`.

Aligned empty buffers expose zero elements with valid aligned allocations.
Checked shape/byte multiplication rejects overflow and buffers constructed from
data require the requested element count. f32 conversion preserves NaN/infinity
and rejects finite f64 inputs outside the f32 range.

Earlier coverage remains in `tests/matrix_statistics.rs` and
`tests/test_matrix_statistics.py`. The development timing fixture
`benches/matrix_statistics_profile.py` and
[initial benchmark notes](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/benchmarks/history/2026-10/matrix-statistics-2026-10-20.md)
report process RSS/debug measurements, not release allocation guarantees.
Legacy infallible constructor fallback policies and broader autodiff/performance
gates remain separate work.
