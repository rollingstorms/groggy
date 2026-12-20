# Current array-operator exit — 2026-12-14 / 29.3

**29.3's finite current-array contract is complete.** This closes one existing
major row, with no new rows or deferrals. Master inventory becomes **226 checked /
42 open / 268 stable**, with **31 release-scope / 11 deferred**. Broader
broadcasting and additional property widths retain the owner's recorded deferral;
matrix operations, decompositions and numerical throughput retain
29.4/29.5/29.6/29.26. Broad AR5 and graph reader/ownership/DSL rows stay open.

The [finite provided-method map](array-operator-exit-inventory-2026-12-14.md) records
the current operators, reductions, aliases, shapes, conversions, projection and
null/nonfinite domains against existing native/Python regressions. Its
[source-pinned manifest](../../../benchmarks/history/2026-12/array-operator-exit-surface-2026-12-14.json)
classifies every one of the 76 BaseArray and 41 NumArray Python declarations,
without claiming they are all numerical methods or new tests. Numerical
compatibility imports and native-only routines remain explicit. No NumPy syntax
parity, arbitrary-precision certification or universal performance promise is
inferred.

## Implemented changes

- **79e5256a**: legacy native numeric `BaseArray.describe()` delegates to shared
  accurate accumulation instead of projecting a temporary f64 vector and summing
  naively. Compact integers participate; integer residuals survive cancellation.
  `[SmallInt(2), Int(MAX), Int(1), Int(-MAX), Null]` now gives numeric count 4,
  sum 3, mean 0.75 rather than count 3/sum 0. Mean divides before final rounding,
  permitting a finite mean even when the sum overflows f64. Numeric NaNs propagate
  to all numeric statistics; infinities retain IEEE behavior and exact mixed
  extrema preserve the first signed-zero tie. The five f64 fields, nonnumeric
  skipping and empty-map identity remain. Checked logical sum errors remain a
  separate API.
- **faad0417**: property uniqueness and metadata summaries move from FFI loops to
  canonical native `distinct_values`/`metadata_summary`. Legacy native unique
  shares that authority. First occurrences, AttrValue equality/hash, unique Null
  inclusion and Python metadata field names remain. These immutable owned reads
  release the GIL; Python object conversion happens after reacquiring it. This
  completes these concrete AR5 duplications, not the entire FFI parent.
- **ed5fad22**: explicit forward scalar division by +0/-0 rejects even for an
  empty typed array. Scalar-over-empty remains empty; no empty vector/vector
  divisor observation is invented. All five Python dtypes are covered.
- **2bb75f5d**: extend the existing count benchmark with matched former/current
  numeric-summary controls. **8efe96f4** records API contracts and the corrected
  Python test's existing `dtype()` method accessor. No production feature was
  added to implement the test correction.

The earlier count/Boolean-shape/typed-unique corrections remain qualified in the
[count/shape slice](array-count-shape-contracts-2026-12-14.md). Prior accepted graph
counts/history are not rewritten. Summaries and unique outputs do not publish a
new graph state.

## Exact source and validation

Final runtime **8efe96f48cc7d9fc1180610db9e88cee16632b0a** passes:

- **1,897 native passes / 53 ignored**, including ten doctests across 276 suite
  result groups; serial killed-checkpoint recovery passes separately.
- Strict all-target Clippy and root Rust formatting; scoped Python Black/isort and
  Python 3.8 syntax checks pass. The editable release extension and fresh wheel
  were built with maturin using in-tree artifacts, with three preexisting FFI
  warnings and no new dependency installation.
- Fresh unpacked wheel: **5,373 Python passes / one skip / 52 expected validation
  warnings**, **343 maintained documentation examples**. The new foundation
  example passes separately, not inflated into the maintained runner's count.
  Focused array/null/arithmetic/property-summary suite: **108 passes**.
- All **507 production source files / 63 packaged Python sources** match the
  pinned runtime and wheel. Cargo input hashes and gate log hashes are retained.

[Local receipt](../../../benchmarks/history/2026-12/array-summary-local-qualification-2026-12-14.json) ·
[wheel receipt](../../../benchmarks/history/2026-12/array-summary-wheel-qualification-2026-12-14.json).
The [exact-source platform run](https://github.com/rollingstorms/groggy/actions/runs/49344562873)
passes **all 21 required jobs / 19 wheel combinations**, native gates and source
rebuilding; publication was skipped. Its [validated CI receipt](../../../benchmarks/history/2026-12/array-summary-ci-qualification-2026-12-14.json)
compares the pinned source/configuration and downloaded qualification reports.
The actual downloaded source archive also matches all **507 production files**
by exact root-prefixed paths. CI resolves ignored dependency locks independently;
identical dependency resolution is not claimed. Linux 3.12 runs the maintained
full Python/docs suite; other wheel combinations run ownership/application checks,
and the extracted source distribution is rebuilt and smoke-qualified. These
results qualify 8efe96f4, not the newer matrix-pool production changes.

## Matched time/allocation observations

[Raw observations](../../../../benches/results/native-array-summary-2026-12-14.json)
retain runtime, compiler, source/binary hashes, UTC interval and machine load.
`cargo bench --offline --locked --bench non_null_count` runs 30 existing count
cases (210 observations) and 16 summary controls (112 observations), after local
builds/tests finish. Fixtures are created outside measurement. Both algorithms
assert identical summaries on these bounded ordinary integer/half-integral-float
fixtures; corrective cancellation/compact/NaN cases are separate regressions.

| 1m numeric values | Former median | Shared median | Former requested allocation | Shared requested allocation |
| --- | --- | --- | --- | --- |
| Int | 4.317 ms | 16.707 ms | 26 calls / 16,777,614 bytes | 6 calls / 290 bytes |
| f64 half-integral | 4.755 ms | 10.890 ms | 26 calls / 16,777,614 bytes | 6 calls / 290 bytes |

The returned map still allocates. Count reductions remain allocation-free in
these controls. Requested cumulative bytes are not RSS or peak memory. The exact
summary is **roughly 2–5× slower** across nonempty controls, despite avoiding the
projected input allocation; high external machine load is recorded. This is an
honest accuracy/memory/time trade-off in the existing legacy summary, not a
universal library slowdown or speedup claim. Numerical throughput work remains
29.6/29.26 and should retain exact cancellation/mean semantics when optimizing.
There is no headline result in the main README.

## Next priority

Take **29.4 matrix operations** to a similarly finite provided-method exit,
reusing completed CSR, solve/factor, indexing/layout and backend-ownership
regressions. Preserve the exact accepted sparse and error domains. Keep 29.5's
remaining promised decomposition domains and 29.6/29.26's measured throughput
separate; do not reopen every completed numerical slice or grow new stable rows.
