# Current journal workflow baselines — 2026-12-18

Existing **10.4 / 32.1 / 32.2 / AR6** follow-up now has a refreshed local baseline
for the supported durable program, explicit checkpoint and optional request
receipt paths. These are reruns of existing maintained fixtures on the source
qualified at **b6742b0f**, following the [frozen-source work](frozen-source-typed-values-2026-12-18.md).
No library, API, manifest, feature policy, release gate or master row changes.
The core source remains identical to its 21-job / 19-wheel qualification.

[Native raw observations](../../../../benches/results/journal-workflow-baselines-2026-12-18.json),
[public request raw observations](../../../../benches/results/durable-request-receipts-2026-12-18.json),
[source and artifact receipt](../../../benchmarks/history/2026-12/journal-workflow-baselines-2026-12-18.json).
All native workloads pass in six fresh processes, three per workload, with
alternating workload order. The public fixture passes twelve batch cases plus
thirty keyed retries. No local build/test overlaps measurements. Host load,
compiler, source/executable hashes and original fixture boundaries remain in the
reports. There is no before/after optimization or general latency/RAM claim.

## Supported durable program

The existing [native fixture](../../../../benches/durable_pipeline.rs) creates a node
and edge, initializes/attaches a scalar property, captures pending topology,
computes a BFS table and emits the table within one atomic program. It measures
memory execution separately from durable prepare, accept and reopen. Fixture,
journal initialization and outer Pipeline construction are outside timers;
per-call lowering/preparation inside run/prepare remains included. Durable
acceptance includes proposal/snapshot work, encoding, append and fsync.

| Base nodes | Memory atomic ms | Durable prepare ms | Durable accept ms | Reopen ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.097 | 0.074 | 4.467 | 0.258 |
| 1,000 | 3.297 | 2.574 | 7.449 | 6.184 |
| 10,000 | 38.647 | 36.004 | 35.565 | 63.958 |

Each table value is the median of three process medians. Each process has seven
observations per size, with a fresh graph/journal per observation; these 21
within-process observations per size are not 21 independent processes. Setup and
assertions are excluded from phase timers. Memory returns its ordinary Subgraph
continuation; durable returns an accepted immutable view. Their costs are not an
interchangeable-operation speedup. Existing assertions check one accepted state,
node count and matching reopened/accepted node IDs. This performance fixture does
not independently check every score/distance value; full value/atomicity behavior
has separate current application and regression qualification.

## Replay and explicit materialized baseline

The existing [checkpoint fixture](../../../../benches/storage_checkpoint.rs) writes
1,000 or 10,000 one-node scalar updates on a discard branch, pins the midpoint on
a shared branch, returns to the seed branch and explicitly prunes the discard
branch. It measures replay opening, checkpoint replacement/verification/sync and
subsequent baseline opening, verifying retained-version/raw-value counts and the
seed snapshot value. Three fresh processes supply each median.

| Original updates | Retained versions | Raw values retained | Replay open ms | Checkpoint ms | Baseline open ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 501 | 1,001 | 12.888 | 14.909 | 3.245 |
| 10,000 | 5,001 | 10,001 | 86.273 | 63.924 | 23.806 |

Opening reads recently written files with warm OS caches; this is not cold boot
or a power-loss latency test. The rewritten baseline changes the physical replay
representation, preserving logical history and raw data. Keeping raw values
beyond currently reachable versions is intentional here; no implicit reclamation
or automatic checkpoint schedule/budget is chosen. The 10,000-update median
journal sizes are about 3.925 MB before and 2.360 MB after the checkpoint. Existing
crash/failure/lock correctness remains in its separately qualified suites.

## Optional request receipts

The unchanged [public fixture](../../../../benches/durable_request_receipts.py) uses
the current in-tree CPython 3.9 extension. For 1k/10k undirected rings with one
integer property per node, three repeats alternate keyed/plain first-call order.
GraphBatch construction is outside the timer; public call preparation, encoding,
sync, acceptance and result conversion remain included. Each owner/journal is
fresh, but all twelve cases share one Python process.

| Nodes / equal edges | Plain first call ms | Keyed first call ms | Keyed retry median ms | Extra first-frame bytes |
| --- | ---: | ---: | ---: | ---: |
| 1,000 | 11.941 | 11.824 | 2.229 | 17 |
| 10,000 | 77.304 | 80.106 | 37.139 | 17 |

These are medians over three cases per first-call mode/size; retry medians pool
five calls from each of three keyed owners. The five-character key `batch` adds
17 first-frame bytes in these fixtures; other keys/shapes can differ. A physical
checkpoint also retains the full exact caller payload/result receipt until
explicit forgetting. Median checkpoint sizes at 1k are 251,895 bytes plain /
307,462 keyed; at 10k they are 2,555,895 / 3,124,464 bytes. Samples retain the
post-forget checkpoint sizes as well.

Identical retries return the original result without file growth or publication.
They still reencode typed caller identity and copy original result IDs; this is
not a constant-time whole-call promise. These runs do not isolate a stable first-
call receipt overhead from file-system/host variation. This performance fixture
checks retries before checkpoint and records checkpoint/forget sizes; cross-reopen
receipt correctness belongs to its existing dedicated conformance suites.

## Frozen-source journal events

The new [maintained public fixture](../../../../benches/retained_source_journal.py)
also passes three fresh processes through the changed frozen-source journal path.
Each builds a 1,000-node/equal-edge directed ring with 256-dimensional vectors and
1,024-byte text, then creates 17 frozen revisions and four evidence references
per revision. Sparse revisions change one source node's generation. Binary vector
fractions require f64 precision; coercing larger node values to f32 loses checked
information. The source/input/capture and original durable owners are dropped
before timed recovery.

[Run 1](../../../../benches/results/retained-source-journal-2026-12-18-run1.json),
[run 2](../../../../benches/results/retained-source-journal-2026-12-18-run2.json),
[run 3](../../../../benches/results/retained-source-journal-2026-12-18-run3.json)
retain every call duration and loaded extension/script/source provenance. Each
recovery verifies 68 destination meta-nodes, all 17 group/reference inventories,
source identity, all 17,000 frozen source node rows, all vector/text/generation
values and every source edge endpoint. A one-node/two-revision smoke run passes
as well. Source state snapshots are retained, not the foreign owner's complete
branch/history manifest.

| Median of three fresh process medians | Value |
| --- | ---: |
| First reference to each new source, ms | 43.024 |
| Subsequent references to that source, ms | 24.263 |
| Warm journal reopen, ms | 328.969 |
| Journal bytes | 59,038,118 |

Per-call medians first summarize 17 new-source calls or 51 subsequent calls in
each process, then summarize the three processes. All calls include public source
normalization/hash/collision checks, encoding, append/fsync and acceptance; input
construction, explicit source edits/capture and post-recovery verification are
outside the call timers. Reusing a retained content ID still performs the ordinary
entry point's source preparation. This is not a constant-time reference-call,
old/new speedup, cold-disk, memory/RSS or sustained mixed-workload claim. This adds
coverage/baseline evidence only; production source and release gates are unchanged.

## Scope and next boundary

Native process RSS spans all sizes/phases and allocator retention; it is not
per-case or per-phase requested memory. The public fixture claims no RSS result.
All data is synthetic. Scalar fixtures and the bounded 1k-node vector/text source
case do not certify sustained mixed ingest, larger/nested source fanout, concurrent
service load, cold disks, arbitrary power-loss/platform behavior or billion-scale certification. Those remain in
existing 10.4 / 32.1 / 32.2 / AR6. No new performance threshold, checkpoint policy
or release blocker is introduced. Stable inventory stays **228 checked / 40 open /
268 rows**, allocation **22 / 6 / 1 / 11**. The candidate remains unpublished.
