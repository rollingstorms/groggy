# Append-only pending geometry — 2026-12-03

Completed measured follow-up within existing 32.3 / 09.4b.2 / 30.1 / AR7.8. No
stable row is added or broad production-performance requirement closed.

## Change and safety boundary

At source **d90d4b9e**, an exact-source geometry cache can extend new node/edge
ranges when the pending operation has only appended entities. Source capture and
both root membership identities must match. Any removal, endpoint revision, source
or root change retains the existing rebuild and full target revalidation path.

Dirty targets validate against the proposed extension before the cache changes.
Only then does `Arc::make_mut` extend geometry: a uniquely held geometry updates
in place, while an earlier retained geometry forces a copy and remains immutable.
The extension never caches property values or changes a previously captured view.
It introduces no history, storage-format change, owner borrow on a worker or
public API change. Allocation bounds and endpoint authority remain canonical.

Two new native tests verify unique-cache extension versus retained-reader copying,
new endpoint geometry, fallback after rewiring, and invalid dirty-target rejection
without advancing/mutating the cache. Existing source/root, removal, weak lifetime,
immutable capture and all working-child failure/recovery tests remain green.

## Final local qualification

**1,745 Rust tests** (53 ignored), **4,105 packaged Python tests** (one skipped,
23 established warnings), **311 executable examples**, strict all-target Clippy,
formatting, Python 3.8 syntax, all **501 production-source** archive comparisons
and all **62 packaged Python/stub** byte comparisons. Serial SIGKILL checkpoint
recovery passes separately. [Local receipt](../../../benchmarks/history/2026-12/append-geometry-local-qualification-2026-12-03.json)
and [wheel receipt](../../../benchmarks/history/2026-12/append-geometry-wheel-qualification-2026-12-03.json).

The working-child implementation at `382b7b74` separately passed all 21 platform
qualification jobs, 19 wheels and source rebuilding; [verified CI receipt](../../../benchmarks/history/2026-12/working-child-topology-ci-qualification-2026-12-03.json).
Full maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran smoke checks. Publication was skipped.
[Run 47099599593](https://github.com/rollingstorms/groggy/actions/runs/47099599593)
separately passed all 21 qualification jobs, 19 wheels and source rebuilding at
`d90d4b9e`; [verified CI receipt](../../../benchmarks/history/2026-12/append-geometry-ci-qualification-2026-12-03.json).
The same maintained Linux 3.12 / other-wheel application-and-ownership / source-smoke
qualification boundaries apply. Publication was skipped.

## Matched observations

[Raw results](../../../benchmarks/history/2026-12/append-geometry-performance-2026-12-03.json) pin both
qualified unpacked wheels (`382b7b74` / `d90d4b9e`), the helper, all samples and
correctness checks: eight sequential runs, 32 cases, 160 timed samples, after two
warmups per case. No local qualification jobs overlapped measurement; the machine
is not otherwise load-isolated. Timing includes public handles, execution,
marshalling and acceptance/sync, but excludes graph/journal setup and verification.

One new node in each of 1,000 children (2,000 final nodes):

| Call | Before | After |
| --- | ---: | ---: |
| Memory, creation only | 87.971 ms | 8.781 ms |
| Memory, creation and property attachment | 97.123 ms | 11.852 ms |
| Durable, creation only | 94.561 ms | 14.901 ms |
| Durable, creation and property attachment | 104.054 ms | 18.397 ms |

Creation-only memory time at 100 → 1,000 inputs now measures **0.902 → 8.781 ms**,
versus **1.777 → 87.971 ms** before. This improves the previously recorded
superlinear pure-append fixture; it is not a general complexity or scale promise.

Unchanged-topology 5,000-node controls remain comparable in these observations:
memory readonly **13.177 → 12.905 ms**, attachment **24.509 → 24.648 ms**;
durable readonly **24.873 → 25.465 ms**, attachment **48.277 → 47.430 ms**.
All old child read pins and all final owner values/counts validate after timing.
No samples are discarded; no allocator/RSS, service latency, dense/destructive
workload, billion-node or universal speed/no-regression guarantee is claimed.

Removals/rewires and other geometry domains, canonical provisional destruction,
unported/frontends and broader certification remain in their existing checklist
rows. Fixed inventory remains **218 checked / 50 open / 268 total**, including
41 expanded-release rows and nine deferred. Unreleased.

## Additional scale observation

The same final wheel also completes [10,000-child controls](../../../benchmarks/history/2026-12/append-geometry-scale-2026-12-03.json)
(20,000 final isolated nodes), five samples after two warmups: memory creation-only
**98.306 ms**, creation plus property attachment **133.659 ms**; durable **130.740 /
177.235 ms** respectively. Every pin and final value/count is checked. There is no
before comparison at this size, allocator/RSS observation, dense/destructive case
or production-scale guarantee. This extends the bounded fixture, not the scope of
the release qualification or any stable checklist closure.
