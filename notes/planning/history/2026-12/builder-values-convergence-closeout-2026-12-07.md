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
- [x] Opposite-order pinned-wheel timing controls and bounded interpretation.
- [x] Final platform matrix: **21 required jobs / 19 wheels / 504 production
  sources**, verified receipt; publication skipped.

Final production source: **60a546b1**. Native/FFI gates cover the final Rust
bytes; Python recording guards were added before final-wheel packaging. The
[local receipt](../../../benchmarks/history/2026-12/builder-pin-final-local-qualification-2026-12-07.json)
and [wheel receipt](../../../benchmarks/history/2026-12/builder-pin-final-wheel-qualification-2026-12-07.json)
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

Timing controls and verified platform results are recorded below. Local
correctness gates alone establish neither production latency/memory budgets nor
a universal regression bound. A15 workload targets remain open.


Initial source 65a93dbf separately passed 1,803 native / 4,880 Python / 325
examples; its original local/wheel receipts are retained. Its platform run
[47812554016](https://github.com/rollingstorms/groggy/actions/runs/47812554016)
passed all 21 required jobs / 19 wheels / 504 production-source comparisons;
[verified receipt](../../../benchmarks/history/2026-12/builder-mask-convergence-ci-qualification-2026-12-07.json),
publication skipped. This is historical evidence for that source, not the final pin follow-up.
Final-source platform qualification passed separately as recorded below.


### Matched final timing controls

[Final paired controls](../../../benchmarks/history/2026-12/builder-convergence-final-performance-2026-12-07.json)
retain old 3baaa08e, initial 65a93dbf and final 60a546b1 wheel identities, helper
hashes and all raw samples. Both orders use the same native ordinary body, with
optional fixed register compilation removed explicitly:

| Nodes | Order | Fixed 4 ms | Converged 4 ms | Fixed 20 ms |
| --- | --- | --- | --- | --- |
| 100 | forward | 0.171 | 0.288 | 0.401 |
| 1,000 | forward | 1.116 | 2.232 | 3.430 |
| 10,000 | forward | 10.756 | 22.694 | 36.650 |
| 100 | reverse | 0.170 | 0.276 | 0.399 |
| 1,000 | reverse | 1.066 | 2.259 | 3.448 |
| 10,000 | reverse | 10.766 | 22.774 | 36.923 |

- Final/old **fixed-four-iteration** ratios span **0.960–1.013x** on these fixtures.
- Final/initial **convergence** ratios span **0.956–1.022x**: removing the duplicate
  scan establishes no consistent elapsed-time gain in these controls.
- Actual convergence costs **1.62–2.12x** four fixed iterations. Stopping at four
  takes **0.617–0.719x** twenty fixed iterations on this halving workload; fewer
  iterations do not establish a universal acceleration.

There are 294 measured samples / 882 timed calls, plus two warmups per case.
The timer includes initialization, loop, transient attachments and Python profile
conversion; fixture/plan setup and correctness/head assertions are outside it.
Local builds/tests were stopped; the host was otherwise unisolated. Allocation,
RSS, production workloads and confidence intervals are not measured. Initial
controls remain separately retained; no universal regression bound is claimed.

Final-source platform run:
[47814514949](https://github.com/rollingstorms/groggy/actions/runs/47814514949),
workflow head 890106f4, production-equivalent to 60a546b1. All **21 required jobs /
19 wheels / 504 production-source comparisons** pass, including the extracted
source rebuild. The [verified final CI receipt](../../../benchmarks/history/2026-12/builder-pin-final-ci-qualification-2026-12-07.json)
retains wheel hashes, source/config comparisons and checked logs. Linux Python
3.12 ran the full maintained suite/examples; other wheels ran their defined
ownership/application checks, and the source rebuild ran its smoke gate.
Publication was skipped; no release, tag or main merge was created.


### Supplemental message-sweep integration

Two additional [in-tree source-equivalent cases](../../../benchmarks/history/2026-12/builder-convergence-message-supplement-2026-12-07.json)
verify actual synchronous and ordered message blocks update the watched binding
and stop after four halvings. These were added after final-wheel qualification
and workflow head 890106f4: the 4,882 packaged tests and that platform run are not
credited with these later cases. Production bytes remain identical to 60a546b1;
the convergence file now contains 81 cases (79 in the qualified artifact suite,
two supplemental). No additional runtime feature or checklist row is claimed.
