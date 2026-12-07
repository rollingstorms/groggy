# Builder graph values and convergence — 2026-12-07

## Completed priority components

- [x] [Immutable mask-selected graph values](builder-mask-graphs-2026-12-07.md):
  invocation-scoped ordinary capture, explicit pending capture, checked mask
  selection and explicit graph emission. Commit 8b060c20.
- [x] [Actual ordinary-loop convergence](builder-convergence-2026-12-07.md):
  finite typed numeric before/after checks, exact identity and tolerance boundaries,
  nested memory/durable execution and hard limits. Commit 9d1ec90f.
- [x] Independent exact Fraction references and draft recording/error guards,
  including invalid enormous tolerances. Commit 65a93dbf.
- [x] Reuse validated immutable watched pins between iterations, preserving
  copy-on-write isolation and all checks. Commit 60a546b1.
- [x] Terminal observable-loop optimization regressions retain criteria through
  the actual numeric IR optimization route; final convergence suite has 79 cases.
- [x] Full native suite: **1,804 passed / 0 failed / 53 established ignored**,
  259 suite results including ten passing doctests; strict all-target Clippy,
  root formatting and separate serial checkpoint-process recovery pass.
- [x] Exact final-wheel maintained suite: **4,882 passed / 1 skipped / 23
  established warnings**, plus **325 executable documentation examples**.
- [x] All **504 production source / 63 packaged Python/stub files** match the
  pinned source; eleven changed Python/test/helper files parse as Python 3.8.
- [x] Capability publication verifies **50 families / 105 exports / 268 rows**.
- [ ] Opposite-order pinned-wheel timing controls and bounded interpretation.
- [ ] Final platform matrix and verified CI receipt; publication remains skipped.

Final production source: **60a546b1**. Native/FFI gates cover the final Rust
bytes; Python recording guards were added before final-wheel packaging. The
[local receipt](../benchmarks/builder-pin-final-local-qualification-2026-12-07.json)
and [wheel receipt](../benchmarks/builder-pin-final-wheel-qualification-2026-12-07.json)
retain exact sources, input/log/artifact hashes and tested boundaries. Historical
matrices qualify their own sources. No tag, main merge or release publication.

## Are we close to another master checkmark?

The nine-entry frontend inventory is now **6 completed / 3 remaining**, up from
4 completed before this slice. No new master item was added. The broad pipeline
row **30.1** stays open because it also includes unfinished routes and policy:

| Remaining component | Concrete next work |
| --- | --- |
| Grouped builder values | A usable grouped handle and actual native aggregations with explicit typed keys, null rules and result domain. The existing table group/aggregation implementation already works. |
| Global update strategy | Connect the selection to actual supported execution behavior or explicitly reject unsupported behavior; the current method still records no effect. Existing ordered/synchronous message modes remain functional. |
| Compilation decorator | It remains an explicit pass-through. A real compilation contract and implementation are needed before crediting compilation. Existing checked register execution already works. |
| Wider execution contracts | Unported alternate/custom/streaming effects and explicit register-plan convergence. Raw supplied register plans with convergence reject; the public convergence context uses the ordinary native body. |
| Cache/run policy | Persistent intermediate caching and an optional explicit run-recording API retain the existing parent scope. Neither is introduced implicitly by graph emission or convergence. |

The fixed master inventory remains **218 checked / 50 open / 268 total**,
including 41 release rows and nine deferred. A completed facade component is not
a claim that all native graph functionality was previously absent, nor sufficient
to check a broader parent containing these remaining requirements. Continue toward
a complete typed grouped workflow next; do not restart a general topology audit.

## Performance and platform handoff

Timing controls and platform results are recorded below when verified. Local
correctness gates alone establish neither production latency/memory budgets nor
a universal regression bound. A15 workload targets remain open.


Initial source 65a93dbf separately passed 1,803 native / 4,880 Python / 325
examples; its original local/wheel receipts are retained. Its platform run is
[47812554016](https://github.com/rollingstorms/groggy/actions/runs/47812554016).
This is historical evidence for that source, not the final pin follow-up.
Final-source platform qualification is dispatched after this record is pushed.
