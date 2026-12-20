# Edge endpoint-payload lookups — 2026-12-03

Measured follow-up within existing 32.3 / 09.4b.2 / 30.1 / AR7.8. No stable checklist
row is added or broad production budget closed. Inventory remains **218 checked /
50 open / 268 total**, including 41 release rows and nine deferred. Unreleased.

## Representation and contract

At **3ca53eae**, effective topology preparation, recorded-history cache rebuilding
and snapshot publication use separate maps for birth endpoints and revised
endpoints, both keyed by compact EdgeId. This retains the two independent event
payloads required by new-edge revisions, without using the larger ChangeKey enum
as an endpoint lookup key. Ordinary birth-only work allocates no revision entries.

No published event, clock, type, output, rejection rule, storage field or public
signature changes. Creation/removal/revision still go through canonical preparation,
working-frame authority, one acceptance and immutable source pins. This is a private
representation follow-up to [retained provisional revisions](provisional-edge-revisions-2026-12-03.md).

## Local qualification

Exact source **3ca53eae341cfd799de2e2232ac69e7b8feef905** passes **1,748 Rust tests**
(53 ignored), **4,145 packaged Python tests** (one skipped / 23 established warnings),
**311 executable examples**, strict all-target Clippy, formatting, changed Python
3.8 syntax, all **501 production-source** archive comparisons and all **62 packaged
Python/stub** byte comparisons. Serial SIGKILL checkpoint recovery passes separately.
[Local receipt](../../../benchmarks/history/2026-12/endpoint-payload-local-qualification-2026-12-03.json)
and [wheel receipt](../../../benchmarks/history/2026-12/endpoint-payload-wheel-qualification-2026-12-03.json).

[Platform run 47156936089](https://github.com/rollingstorms/groggy/actions/runs/47156936089)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this exact source;
[verified CI receipt](../../../benchmarks/history/2026-12/endpoint-payload-ci-qualification-2026-12-03.json).
Maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran smoke checks. Publication was skipped. No release
or package publication.

## Repeated matched controls

[Raw results](../../../benchmarks/history/2026-12/endpoint-payload-performance-2026-12-03.json) pin all
three qualified wheels (16fa23c0 / a38e8848 / 3ca53eae), import paths, helper, samples
and correctness checks. Exact measured helper source is embedded in the receipts;
its later import-order formatting has a separate hash and no attributed timings.
Six sequential runs contain 20 cases / 100 timed samples,
after two warmups per case. Fresh directed three-node owners start with no allocated
edges, so the known new edge IDs are 0..count. All fixtures retain exact f64 weights.

Public apply_batch timing includes marshalling, validation and acceptance/sync.
Python batch construction, graph/journal setup, every ID/property/birth/final-state
check and journal reopening are excluded. No local build/test jobs overlap these
measurements; the machine is not otherwise load-isolated. No samples are discarded.

| Call | 16fa23c0 baseline | a38e8848 feature | 3ca53eae lookups |
| --- | ---: | ---: | ---: |
| Memory, create 1,000 | 3.447 ms | 4.047 ms | 3.426 ms |
| Durable, create 1,000 | 8.317 ms | 8.368 ms | 8.533 ms |
| Memory, create 10,000 | 38.897 ms | 37.704 ms | 37.179 ms |
| Durable, create 10,000 | 49.667 ms | 52.441 ms | 50.906 ms |
| Memory, create/revise 10,000 | Unsupported | 62.195 ms | 62.991 ms |
| Durable, create/revise 10,000 | Unsupported | 79.511 ms | 73.971 ms |

Unchanged creation is comparable in these repeated bounded observations.
[Initial controls](../../../benchmarks/history/2026-12/provisional-rewire-initial-performance-2026-12-03.json)
varied, including 35.648 → 39.876 ms for 10,000-edge memory creation. The repeats
show why that first difference is not a universal slowdown or speedup claim.

At 10,000 edges, the appended durable operation occupies **1,049,516 bytes** for
creation alone in all three versions, and **1,798,696 bytes** for birth plus revision
in both feature versions. These deltas exclude journal setup but include operation
and metadata. Retaining the additional endpoint events/time keys has a real cost;
the optimization preserves it rather than dropping history.

No allocator/RSS, dense/long-history/service-latency/billion-node, general complexity
or universal performance/no-regression guarantee follows. Wider workload and budget
qualification remains in 32.1–32.3. Ordinary mutation/source/cache semantics are unchanged.
