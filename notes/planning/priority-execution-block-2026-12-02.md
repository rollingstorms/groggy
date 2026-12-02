# Priority execution block — 2026-12-02

Three implementation slices are complete toward expanded 0.6.0. One existing
policy row is now closed from the owner's recorded answer and verified behavior.
The release remains unfinished and unpublished.

| Completed scope | Code / record |
| --- | --- |
| All seven retained-history producer steps share captured accepted records on memory/durable workers, including nested loops/foreach, Context heads and snapshot/index provenance. Pending membership stays separate from historical values. | `a65ccc96`; [history closeout](portable-retained-history-2026-12-02.md) |
| All 38 declared serialized instruction forms use checked lowering. Explicit edge-variable imports/exports preserve sparse edge IDs, exact typed copies and node/edge separation. Edge registers cannot enter node-shaped JIT pointers. | `064c2eaf`; [edge registers](checked-edge-registers-2026-12-02.md) |
| Retire the redundant batch arithmetic/graph interpreter and private owner cache. Keep the public executor facade; share native kernels and preserve pointer compatibility. Main facade shrinks from 1,660 to 189 lines. | `324590fc`; [consolidation](batch-executor-consolidation-2026-12-02.md) |
| Close 30.2: transient runs/intermediates by default, explicit result/provenance persistence. Naming/cache policy and an optional run-recording API remain under 30.1. | Owner A14.2; [policy closeout](pipeline-history-policy-closeout-2026-12-02.md) |

## Qualification

Final production source **324590fc436768d61a666efc4d42c3f93bacd6ad** passes:

- **1,727 native tests**, 53 ignored, including ten passing doctests. One ignored
  empty placeholder from the removed interpreter was retired; working tests remain.
- **4,000 packaged Python tests**, one skipped and 23 established warnings.
- **308 executable documentation examples**.
- Strict all-target Clippy, formatting/whitespace, Python 3.8 syntax, all 500
  production-source pins and 62 packaged Python/stub byte comparisons.

[Local qualification](../benchmarks/checked-edge-registers-local-qualification-2026-12-02.json)
and [wheel qualification](../benchmarks/checked-edge-registers-wheel-qualification-2026-12-02.json).
[Cross-platform artifact run 46983823638](https://github.com/rollingstorms/groggy/actions/runs/46983823638)
targets this exact code source; final matrix evidence is recorded separately when
complete. Manual qualification never publishes. No release tag or package was made.

The [history-capture baseline](../benchmarks/retained-temporal-performance-2026-12-02.json)
applies to earlier source `a65ccc96`: one node with 1/100/1k/10k accepted versions,
nine samples after three warmups. At 10k versions, history preparation is 29.46 μs
and snapshot-plus-count-index execution is 4.21 ms. No historical speedup,
allocation/RSS, production latency or broad-scale guarantee follows from this
baseline. No new speed claim is made for register support or code retirement.

## Fixed checklist and next priorities

**218 checked / 50 open / 268 total**, with **41 expanded-release rows and nine
deferred**. Only policy row 30.2 changes status. The three implementation slices
finish concrete components of overlapping parents; no stable row is added.

1. Remaining public facade/IR and alternate execution metadata/lowering, including
   standalone sampler entry points and preserved native typed result contracts.
2. Remaining fixed-child/provisional topology through canonical staging/publication,
   with explicit selection/allocation rules and full failure/recovery behavior.
3. Expanded-release domain/reference/scale certification, provenance and the
   concurrency/service requirements already listed in the checklist.

A14.1 naming/cache and A15 production workload/budget choices remain owner questions.
Ordinary compute is transient under settled A14.2; that decision is no longer an
open question. Custom/streaming effects keep their explicit unsupported boundaries.
