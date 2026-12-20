# Array count and Boolean shape contracts — 2026-12-14

Existing **29.3** correctness work; no new master row or deferred scope. The queued
Count/Null defect (Remember todo 133) is fixed. Two adjacent, reproduced violations
of existing count/shape contracts are also repaired. Broader numerical parents
retain their original requirements; these repairs alone do not certify every
operator/domain or a production throughput budget.

## Three completed fixes

| Commit | Existing defect | Corrected behavior |
| --- | --- | --- |
| `e9e9da96` | Scalar/meta `AggregationFunction::Count` included explicit Null and returned Null for empty input despite its non-null contract. | Shared allocation-free borrowed-input count kernel serves logical arrays, table collections and scalar aggregation. Empty/all-null input yields zero; any present non-null value counts without numeric coercion. Integer result narrowing is checked. |
| `49f48a3a` | Native Boolean `&` / `\|` silently returned an empty mask for unequal lengths. | Checked methods and owned/borrowed operators share one truth-table kernel, reject mismatches before constructing a result, and preserve inputs. Matching empty masks remain valid. |
| `51e84d7f` | Python typed `nunique()` counted object representations, disagreeing with native `unique()` for signed zeros. | Thin FFI delegates to the existing native unique result and returns its length. Signed zeros, NaNs, wide integers and dtypes share exactly the same equality policy. |

The old-build reproduction at `0a0ca70f` produces count **2** from
`[Null, 3, absent]` and **2** from two explicit Nulls; array/table counts are **1**
and **0**. The corrected meta operation produces those same value counts.
[Isolated before/after artifact proof](../../../benchmarks/history/2026-12/array-count-comparison-2026-12-14.json)
asserts both extension paths/hashes rather than relying on a source declaration.
An observed all-null source property writes integer zero. An entirely absent
property still produces no output or publication. Source values are read from the
retained immutable revision; later live edits do not replace that pin. Both native
meta wrappers use the same updater and publish/stage all outputs once.

Existing counts serve different inputs: composition's selected-node count counts
nodes even if they lack properties, edge aggregation counts its input rows, native
BoolArray counts true entries, and typed NumArray counts its present elements.
These contracts are preserved rather than conflated. See
[meta re-aggregation](../../../../docs/api/meta-reaggregation.md) and
[array value counts](../../../../docs/api/array-reductions.md).

The shape correction intentionally changes native owned/borrowed Boolean
operators to `GraphResult<BoolArray>`, matching the checked matrix-operator pattern.
Callers handle `(&left & &right)?` or the corresponding disjunction. Unary `!`
retains its infallible same-length output. No new scalar-mask broadcasting policy
is introduced. [API migration](../../../../docs/api/array-numeric-foundation.md#checked-boolean-mask-shapes).

Typed signed-zero reproduction is **nunique=2 / len(unique)=1** for both float32
and float64. Final `nunique` returns **1**; the native unique implementation itself
was already correct. Counts also agree for NaNs, empty arrays, int32/int64 and bool.
No Python hashing/coercion algorithm remains in this bridge. Distinct counting
still materializes native unique values and retains that method's GIL behavior;
it is not the allocation-free non-null count kernel and has no constant-memory
or throughput guarantee in this slice.
[Equality contract](../../../../docs/api/numarray-arithmetic.md).

## History and recovery boundary

These are computation corrections. They do not rewrite previously accepted
property values or historical states. Explicit re-aggregation publishes one new
delta on ordinary graphs and stages one update in manual mode. Existing immutable
reads retain the earlier stored count. Tests preserve representative earlier
counters through full graph import, durable baseline replacement, backup/reopen
and historical state reads while the current state contains the corrected result.
This adds no new durable meta-node invocation API.

Meta re-aggregation still prepares owned source observations and a bulk update;
those allocations are outside the borrowed-kernel measurement. No whole-call
allocation or recovery-memory budget is implied.

Native regressions cover direct scalar counts, both array adapters, table counts,
non-numeric/false/zero/empty-vector observations, NaN/infinity presence, both meta
wrappers, absent properties, manual/automatic publication, immutable pins and
archive/journal outcomes. Boolean cases cover exhaustive two-value truth tables,
owned/borrowed/checked calls, asymmetric mismatches, empty domains, mask application
and source preservation. Python regressions exercise public counters, both table
group wrappers, pinned meta values and preserved prior counters after recovery.

Two API pages still describing the earlier f32 default were corrected against the
already implemented f64 kernels/defaults. Legacy f32 inputs remain readable and
cannot regain lost precision. No numeric type or broadcast scope was expanded.

## Final qualification

Final source **51e84d7f9fa43263882a2ac83977dd56c6af96d4** passes **1,891 native tests**
including ten doctests / 53 ignored / 275 suite groups, strict all-target Clippy,
formatting and an additional serial checkpoint process-death recovery gate.
A fresh `maturin develop --release` and unpacked wheel pass **5,364 Python tests /
one skipped / 52 expected validation warnings / 343 executable documentation
examples**; 37 focused checks, Python 3.8 syntax and scoped Black/isort pass.
The three pre-existing FFI warnings remain. All **507 production / 63 packaged
Python files** match the pinned revision, fingerprint
`fe83c018a4cf7f5aab2cedf8d575ab56de5b22fa108f2d425822d8f2f429f7f3`.
[Local receipt](../../../benchmarks/history/2026-12/array-count-shape-local-qualification-2026-12-14.json),
[wheel receipt](../../../benchmarks/history/2026-12/array-count-shape-wheel-qualification-2026-12-14.json).
The capability matrix is regenerated and validates 50 families / 105 exports /
268 stable checklist rows against that source.

The final native gate started after the Boolean repair. Its native files and
Cargo inputs remain byte-identical in the final FFI-only unique-count commit;
the final extension/wheel were rebuilt after that adapter change. The earlier
local suite was cancelled as superseded. Intermediate platform runs 49283142763
and 49283692955 were also cancelled and are not credited as final qualification.

## Count cost boundary

[Registered native control](../../../../benches/non_null_count.rs) and
[raw observations](../../../../benches/results/non-null-count-2026-12-14.json) cover
**30 cases / 210 observations** across 0/1/1k/100k/1m slots, all-null,
one-in-three-null and fully present text columns. Each public native count has a
warmup and seven observations, with fixture construction excluded. Every measured
count matches its independent fixture expectation and records **zero System
allocation calls / requested bytes** inside the reduction. These are not heap/RSS
or whole meta/table preparation metrics.

For the one-in-three-null fixture, median array/scalar-aggregation times are
**0.292/0.292 microseconds at 1k**, **98.667/99.209 microseconds at 100k**, and
**1.216/1.431 milliseconds at 1m**. Local builds/tests had finished; external
machine activity continued (load average about 55). Raw samples, process/compiler,
source, harness and binary hashes are retained. These are loaded observations,
not latency budgets or a before/after speedup claim. Correct value counting is
O(n); the former incorrect scalar count used O(1) list length. The existing meta
preparation already traverses/owns observations, and has its own allocation costs.
Distinct-count materialization is not measured by this count kernel. Main README
performance headlines remain unchanged.

## Platform qualification

Fresh run [49284190214](https://github.com/rollingstorms/groggy/actions/runs/49284190214)
targets the exact final runtime source and passes **21 required jobs / 19 wheels**,
native gates and source rebuilding; publication is skipped. The
[downloaded/validated receipt](../../../benchmarks/history/2026-12/array-count-shape-ci-qualification-2026-12-14.json)
checks CI jobs/logs and artifact receipts against local qualification. The actual
downloaded source archive byte-matches all 507 production files. Linux CPython
3.12 runs the full maintained Python/docs suite; other wheel jobs run
ownership/application checks, and source rebuilding runs smoke. This is separate
from the count timing/allocation observations; it is not a performance budget.


## Remaining-hour handoff

The [finite 29.3 operator exit map](array-operator-exit-inventory-2026-12-14.md)
records ten current families, source owners, domain distinctions and existing
evidence. It reproduces the older native numeric describe's compact-integer /
cancellation defect and identifies remaining property-summary/unique FFI loops.
These are concrete remainders under existing rows; no new stable row was added.
The additional probes are separate from the qualified suite counts. Runtime
production files remain identical to the fully qualified 51e84d7f revision.
