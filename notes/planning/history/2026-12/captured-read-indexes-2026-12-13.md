# Captured read indexes and analytics corpus

Status: **32.3 bounded analytics corpus complete**, qualified at **4c2a7de5** locally and across the release matrix. Master **225 checked / 43 open; 32 release-scope / 11 deferred**.
Existing item **32.3**, following the [bounded regression investigation](../../algorithm-regression-investigation-2026-12-13.md).
No new master rows, deferrals or performance budgets.

## Implemented authority

`src/state/read_state.rs` owns two independent `OnceLock` indexes inside its shared
immutable read payload. Capture still constructs membership and validates every
edge endpoint immediately. Properties, endpoints and existence reads use the
captured snapshot directly. The first active-node neighbor read builds sorted,
aligned neighbor/edge rows; the first incident read builds sorted edge-ID rows.
Parallel occurrences and loops retain their existing definitions. Missing IDs
return no row without initializing either index. Warm occupied-row reads retain
one index lookup without an extra membership lookup.

Clones share the payload and its derived indexes. Concurrent first reads initialize
each index once. Index construction uses only immutable captured data, so a first
traversal after owner mutation, removal, purge or drop has no live-owner dependency.
The weak current capture cache, source identity, checked writes and serialization
remain governed by their existing authorities. Internal index preparation records
no graph changes or checkpoints.

The Python immutable-view neighbor, incident and three degree adapters release
the GIL around native reads, matching the existing adjacency-list adapter. First
use can now perform whole-index work; result marshalling and errors remain in FFI.
No business logic moves out of Rust and Python signatures remain the same.

## Finite measurement boundary

`benches/captured_read_kernels.rs` measures requested allocation calls, volume,
additional live peak and instrumented wall time. Its deterministic two-component
undirected ring/chord fixture has 1k/10k/100k nodes and 2N edge instances, with no
user properties. Five repetitions alternate phase order. It covers capture alone,
capture plus neighbor/incident/both traversals, first index use after capture,
repeated traversal, and complete consuming native PageRank/components calls with
outputs and a frozen continuation. Kernels include fresh capture and Context;
fixture creation, validation assertions, destruction and Python/FFI are outside
measurement. Graph state and pending work remain unchanged. Native consuming
calls and profiled Python calls have different boundaries; do not compare their
absolute durations as the same operation.

Before and after binaries run in both orders without local build/test competition;
external user/system CPU activity continues and load is recorded. These requested
Rust allocation measurements are not RSS or allocator overhead. A first traversal
pays for the index it requests; capture-only savings do not imply that this work
vanishes when traversals need it. Combined capture/traversal and repeated-read
controls make that trade-off visible.

The maintained public-call harness separately checks PageRank scores against its
absolute/relative tolerance and components against exact partitions. Isolated
before/after wheel imports preserve the existing fixture, warmup and sample policy.
The existing 55-case numerical corpus is reused and rerun; no numerical library
rewrite or expanded broadcasting/width contract is introduced by this slice.

## Qualification and exit

New native tests cover independent index initialization, sorted occurrences,
missing IDs, sinks/isolates, concurrency, shared clone lifetimes, weak reclamation
and first use after owner removal/drop. Existing malformed-snapshot tests still
reject at construction. New Python cases cover retained first reads and concurrent
neighbor/incident/degree calls on both graph directions.

Close the defined analytics baseline only after the captured-index parity,
first-use/repeated-read controls, complete native kernel allocations and existing
vector/dense/sparse corpus receipts pass alongside full local/artifact/platform
gates. Budget selection remains **32.1**; ingest/history recovery scaling and
billion-scale aspirations remain **32.2**. Additional optimizations do not make
this finite baseline an ever-expanding checklist row.


## Measured results

[Raw reports, source/binary hashes and pooled summaries](../../../benchmarks/history/2026-12/captured-read-indexes-comparison-2026-12-13.json)
retain both binary orders and all samples. The 10k/20k native fixture requests:

| Native operation | Before bytes | After bytes | Before peak | After peak |
| --- | ---: | ---: | ---: | ---: |
| Capture only | 11,793,460 | 7,139,052 | 8,840,440 | 5,386,024 |
| Capture + both traversals | 11,793,460 | 11,793,476 | 8,840,440 | 8,060,084 |
| Consuming PageRank + frozen continuation | 25,174,878 | 15,866,062 | 10,085,924 | 6,631,512 |
| Consuming components + frozen continuation | 25,186,944 | 15,878,128 | 10,006,101 | 6,551,689 |

These are pooled medians of ten requested-allocation observations, not process
RSS. Complete consuming native calls may capture both input and returned state;
they do not retain the Python caller's frozen input in the same way as the public
harness. Compare only matched before/after boundaries. Full traversal allocates
the requested indexes; the extra 16 bytes are synchronization storage. Its lower
peak reflects constructing the independent indexes at different times.

Timing makes the cost shift explicit. At 10k/20k, combined capture plus both
traversals measured **10.956 → 9.638 ms**. First neighbor use after an already
prepared capture measured **0.303 → 3.140 ms**, and incident use **0.184 → 2.002 ms**:
index work moves to its first consumer. Repeated bare traversal still allocates
**zero** bytes/calls, but synchronization costs are visible: **0.373 → 0.488 ms**
for 10k rows and **6.843 → 8.444 ms** for 100k rows, each visiting both index families
and aligned neighbor edges. That is about 12–16 additional ns per row in this
microbenchmark. It is a measured warm-read trade-off, not a universal speedup.
Neighbor-only and incident-only combined controls improved at every tested size.
Capture plus both traversals improved at 10k/100k; the 1k combined-both case
measured 6.3% longer. These loaded-machine observations are retained as trade-offs.

Public calls include Python validation, native execution, output conversion and
score/partition materialization. Pooled median milliseconds (ten samples per cell):

| Nodes / edges | Algorithm | Rebuilt historical | Before | After | Less call time |
| --- | --- | ---: | ---: | ---: | ---: |
| 1k / 2k | PageRank | 0.938 | 1.815 | 1.131 | 37.7% |
| 1k / 2k | Components | 0.531 | 1.329 | 0.805 | 39.5% |
| 10k / 20k | PageRank | 10.176 | 18.632 | 12.838 | 31.1% |
| 10k / 20k | Components | 5.330 | 14.892 | 8.001 | 46.3% |
| 100k / 200k | PageRank | 132.112 | 311.295 | 197.721 | 36.5% |
| 100k / 200k | Components | 80.578 | 252.223 | 146.865 | 41.8% |

Historical source wraps a live selection; current sources capture immutable state.
All **72 reference-result comparisons** pass on unchanged fixtures: exact component
partitions and the maintained PageRank absolute/relative score tolerance. The
**360 separate profile controls** retain overlapping counters; they are not added
as exclusive costs. Historical calls remain faster in these fixtures. Neither
these values nor the older session's values establish quiet-machine budgets or
universal rankings. No local builds/tests ran during measurement; unrelated CPU
and system work continued, with load and thread environment recorded.

The existing **55 numerical cases** were rerun with seven observations after one
warmup: **385 finite checksums**, all matching the prior November corpus within
`1e-12` relative / `1e-9` absolute tolerance with identical case names/shapes.
This covers dense sizes through 512-square, vectors through one million elements,
CSR bandwidth/fill/mixed operations and 100k-square sparse-native solve/Cholesky/
graph operators, plus existing logical-array/table cases. All timing/allocation
samples remain in the [current corpus receipt](../../../../benches/results/captured-read-numerical-2026-12-13.json).
Prior checksum agreement is correctness evidence, not a November timing comparison.

## Final local qualification

Source **4c2a7de5** passes **1,875 native tests** including ten doctests / **53 ignored**,
strict all-target Clippy, root formatting and fresh serial process-kill recovery.
Fresh unpacked wheel: **5,342 maintained Python tests / one skip / 52 established
warnings / 341 executable examples**; **21 focused Python cases** also pass.
Python 3.8 syntax and scoped Black/isort pass. The three pre-existing FFI warnings
remain. All **506 production / 63 packaged Python** sources match the qualified
revision; production fingerprint:
`26623697a4fc630d39d30658c3eb3373b6adb5b280df473287bc02e76a227698`.
[Local receipt](../../../benchmarks/history/2026-12/captured-read-indexes-local-qualification-2026-12-13.json),
[wheel receipt](../../../benchmarks/history/2026-12/captured-read-indexes-wheel-qualification-2026-12-13.json).

Fresh [platform run 49193177831](https://github.com/rollingstorms/groggy/actions/runs/49193177831)
targets this exact source and passes all **21 required jobs / 19 wheels**, source
rebuilding and native gates; publication is skipped. The
[downloaded/validated receipt](../../../benchmarks/history/2026-12/captured-read-indexes-ci-qualification-2026-12-13.json)
compares all 506 production sources with local qualification, also byte-verified
in the downloaded source archive. Linux CPython 3.12 runs the full maintained
Python/docs gate; other wheels run ownership/application checks and source rebuilding
runs smoke. The earlier 65a59cf0 run was superseded when the first-use GIL boundary
was added and is not credited. These platform checks are distinct from throughput
measurements.

## Master-row closeout

The existing **32.3** timing/allocation baseline is complete within this documented
corpus: 55 numerical cases, nine captured-read/native-kernel phase families at
three graph sizes, matched before/after allocations and timing, public reference
comparisons, a demonstrated optimization and explicit first-use/warm-read trade-offs.
This satisfies the finite exit recorded in the preceding investigation; it does
not remove the original larger-scale goals or claim all workloads meet a budget.
No new rows or deferrals are introduced. Further profiling can use this repeatable
baseline without keeping the measurement milestone open indefinitely.

**32.1** remains open for representative application payloads/distributions and
chosen budgets; **32.2** remains open for ingest/history/recovery growth and larger
scale targets. Residual cold property materialization and warm synchronization are
visible optimization opportunities, not hidden zero-cost promises. Next priority:
existing **10.4** optional durable request-ID receipts (owner A16.2 approval), with
same-payload result replay, conflicting reuse rejection and atomic recovery.
