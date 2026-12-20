# Durable child-frame geometry reuse — 2026-12-02

Finite performance/ownership component of existing 09.4b.2, 30.1, 32.3 and AR7.8.
No new stable row is added and broader production performance remains open.

## Problem and change

The shared pending-topology cache formerly required a connected `Subgraph` root.
Detached durable programs deliberately carry no such owner. Every child-frame
capture therefore reconstructed the full root topology and revalidated all staged
property targets. Singleton foreach work repeatedly scanned the same graph.

The cache now belongs to one exact immutable read capture, its node/edge root
memberships, and the topology revision. Weak keys preserve allocation identity
without retaining source values, frozen group catalogs or graph/history payloads.
A different capture, either membership, or topology revision rebuilds and validates
all staged targets. An exact hit validates newly dirty targets. Dirty target
bookkeeping applies to both connected and detached batches; it cannot depend on
whether an owner exists. The separate validated-topology marker is removed: only
successfully validated geometry enters the cache.

This is an operation-local implementation cache. It changes neither the explicit
secondary-index lifecycle nor the transient pipeline naming/history policy. It
adds no worker access to an owner and no storage format or public API change.
Individual property captures remain immutable; siblings share geometry only.

## Bounded matched observations

`benches/durable_sampler_frames.rs` measures native detached execution with the
same isolated-node singleton-foreach fixture and requested-allocation counters.
Five samples follow two warmups, using a fresh equal source each time. Setup,
plan capture, journal initialization, acceptance and correctness checks are outside
the measurement. Results and final published properties are checked after timing.

At 5,000 nodes:

| Work | Before | After | Total requested bytes before → after |
| --- | ---: | ---: | ---: |
| Readonly child computation | 2,526.32 ms | 21.86 ms | 1,507,947,905 → 31,520,277 |
| Per-child property attachment | 3,339.84 ms | 21.30 ms | 1,513,683,718 → 37,256,166 |

Peak additional requested live bytes stayed near 8.1 MB / 9.1 MB; the large drop
is repeated allocation volume, not an equivalent RSS reduction. Counters exclude
allocator overhead/RSS and affect timing. Local machine load is not isolated.
These fixtures do not establish service latency, broad graph scale, dense-edge
behavior or production budgets. The [raw performance receipt](../../../benchmarks/history/2026-12/durable-sampler-frames-performance-2026-12-02.json)
includes all samples, a final-source run under build load, and sequential public
controls using unpacked qualified wheels. The final native after run and public
controls ran after our builds ended; the original native before run was not fully
load-isolated. Allocation volume is the stronger structural observation.

Packaged public durable calls at 5,000 nodes measured 2,321.74 → 19.90 ms readonly
and 2,637.15 → 47.57 ms with writes, including acceptance/journal sync. Connected
5,000-node controls measured 11.91 → 11.40 ms readonly and 21.84 → 21.45 ms with
writes. The smaller 1,000-node write control measured 4.39 → 4.83 ms; this is not
a claim that every path speeds up or that performance is unchanged universally.

## Correctness and qualification

Four new native tests cover exact-source reuse with fresh immutable properties,
node-root changes and full old-target revalidation, different captures and weak
source lifetime, topology revision invalidation and retained prior geometry.
The invalid-target regression requires dirty tracking in detached batches too.
All 26 pending-batch/capture tests pass. Existing native/Python rollback, history,
source/selection and journal failure tests exercise the shared path.

Source `f3f338b5fbb7060f838551b97d2b221375263cce` passes **1,740 native tests**
(53 ignored), **4,041 packaged Python tests** (one skipped, 23 established warnings),
**310 executable examples**, strict all-target Clippy, formatting, Python 3.8 syntax
and exact comparisons of all 500 production files / 62 packaged Python/stub files.
One serial SIGKILL checkpoint-recovery test passes separately. See the
[local receipt](../../../benchmarks/history/2026-12/durable-topology-cache-local-qualification-2026-12-02.json)
and [wheel receipt](../../../benchmarks/history/2026-12/durable-topology-identity-wheel-qualification-2026-12-02.json).
[Manual platform run 47028648450](https://github.com/rollingstorms/groggy/actions/runs/47028648450)
passed all 21 qualification jobs, 19 wheels and the source rebuild at this exact
source; [verified CI receipt](../../../benchmarks/history/2026-12/durable-topology-cache-ci-qualification-2026-12-02.json).
The maintained Python/docs suites ran on Linux 3.12; other wheels ran
application/ownership checks and the source rebuild ran isolated smoke checks.
Publication was skipped.
The earlier successful standalone sampler matrix qualifies `50d70cc6`, not this
newer cache source. The owner-approved child-topology policy is recorded in the standalone
sampler closeout and workbook appendix; this optimization does not enable that
still-guarded feature. Fixed inventory remains 218 checked / 50 open, including
41 expanded-release rows and nine deferred.

## Edge-bearing controls

[Additional matched public controls](../../../benchmarks/history/2026-12/durable-sampler-edge-controls-2026-12-02.json)
retain the same qualified before/after runtimes (`50d70cc6` / `f3f338b5`). They add
paths at 1,000/5,000 nodes and dense lower-to-higher graphs at 128/256 nodes, both
directed and undirected, memory and durable, readonly and property attachment.
All 64 cases (320 timed samples plus warmups) verify every immutable child value,
all owner values and unchanged edge counts. Graph/journal setup is excluded.

For the undirected 5,000-node / 4,999-edge path, readonly durable medians are
**8,264.74 → 41.85 ms**; writes **8,530.28 → 64.90 ms**. The 256-node / 32,640-edge
undirected dense fixture measures **3,313.72 → 126.75 ms** readonly and
**3,282.12 → 191.23 ms** with writes. Connected-memory controls remain mixed;
for example, the directed 1,000-node path write call is **5.20 → 6.04 ms**.
No samples are discarded. These bounded sampler observations do not qualify dense
algorithms, changing child topology, allocator/RSS, large production graphs or a
universal performance guarantee. Both directions store each pair once; the
"directed clique" control is a dense DAG, not a bidirected graph.
