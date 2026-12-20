# Shared ordered IR binding dependencies — 2026-12-08

Target: concrete binding dependency gap under **30.1 / AR7.7**.
Status: **bounded component complete**, qualified source `b45d512e`.
This component adds no master row and does not close the broader execution parents.

## Failures reproduced

Three failing-before tests demonstrate that an in-place update resolves its own
input through the final name definition, producing a false self-cycle; scheduling
ignores earlier readers before a name is overwritten; and eliminating a dead
older definition removes the lookup index of its live replacement.

## One dependency authority

`IRGraph._binding_maps` derives one uncached snapshot from recorded statement order:

- Value reads consume the immediately preceding definition, before the current
  node assigns its output. Repeated input names yield one value dependency.
- External inputs stay external even if a later statement reuses the name.
- Value-use edges drive DCE, liveness, fusion-chain inspection and critical paths.
- Scheduling adds read-before-overwrite and write-after-write edges. Pure dead
  overwritten assignments therefore remain removable, while parallel plans cannot
  reorder a writer ahead of readers of the old binding.

Graph dependency queries, topological inspection, batch-plan generation, parallel
planning, optimizer reachability and dataflow consumers share the authority. Bulk
passes construct a snapshot once instead of rebuilding one for each node. A direct
single-node query derives a current snapshot; mutable public IR nodes do not create
an implicitly stale cache. Binding construction costs O(statements + inputs +
emitted dependency edges), excluding existing plan construction/liveness costs.

DCE rebuilds node/name/use indexes from surviving statements, preserving the
existing node-list identity and stage-ID allocation history. No arbitrary numeric
constant evaluation, native graph algorithm or FFI business logic moves into Python;
this is builder frontend metadata.

## Verification scope

`tests/test_ir_ordered_bindings.py` covers live initializers, specific consumers,
rebindings, scheduled hazards, coherent indexes after DCE and dataflow critical
paths. An independent sequential-versus-grouped execution oracle checks **625
four-statement rebinding programs**, including external inputs and repeated writes.
Together with existing alias, loop metadata, convergence and repeatability tests,
**161 focused cases pass**.

The native register interpreter, graph mutation coordinator, effect validation,
retained state and worker ownership remain unchanged. This is not full nested
control-flow/reaching-definition analysis, a new parallel scheduler, certification
of opaque/custom effects or completion of every scalar/fusion inference routine.
Those retain their original parent scope. No original API is removed.

Intermediate platform run 48222710326 was cancelled as superseded by this Python
source repair. Its partial results are not credited as final qualification.

## Final qualification and costs

Source **b45d512e**: fresh unpacked wheel **5,197 Python / one skipped / 52
established warnings**, **335 documentation examples**, **161 focused tests**.
Python 3.8 grammar, scoped Black/isort and whitespace checks pass. All **505
production files / 63 packaged Python/stub files** match the commit/artifact.
All **442 Rust sources and six recorded build inputs** are identical to qualified
`7040abc0`; its **1,845 native / 53 ignored / ten doctests**, strict Clippy,
formatting and serial crash-recovery evidence remain applicable without rerunning
unchanged native code. Two established unrelated FFI warnings remain.

[Local receipt](../../../benchmarks/history/2026-12/ir-bindings-local-qualification-2026-12-08.json),
[wheel receipt](../../../benchmarks/history/2026-12/ir-bindings-wheel-qualification-2026-12-08.json).
Production fingerprint:
`37c41c45dc502fb21fe6a84f6dbb0ac664377448ff28d9a40cf418a71cc9459b`.

[Matched frontend controls](../../../benchmarks/history/2026-12/ir-bindings-performance-2026-12-08.json)
retain helper source, wheel digests, opposite orders and every sample over
100/500/1,000-stage valid unique-name chains (168 timed calls / 48 warmups).
Batch-plan median new/old ratios are **1.17–1.55x**; parallel-plan ratios
**1.12–1.50x**. At 1,000 stages, batch medians are 3.32→5.13 and 3.43→4.34 ms;
parallel medians 22.65→26.71 and 21.94→32.92 ms. Correct value/use/hazard snapshots
add real planning work and working metadata. The existing transitive group
representation remains unchanged; linear binding construction does not imply
linear whole-planner memory/runtime. Native graph computation is not timed by
these controls. No unchanged-cost or general speed claim follows.

Fresh final-source platform qualification remains a release gate. The superseded
intermediate run is not reused. No release is published. Master remains **221
checked / 47 open; 36 release-scope / 11 deferred**; these are existing-row repairs.

### Platform qualification completed

[Run 48224626976](https://github.com/rollingstorms/groggy/actions/runs/48224626976)
passes all **21 required jobs / 19 wheels**, source rebuild and **505 production
source comparisons**, targeting `557885c9` with production bytes equivalent to
`b45d512e`. Publication was skipped. The validated
[CI receipt](../../../benchmarks/history/2026-12/ir-bindings-ci-qualification-2026-12-08.json) records
per-wheel coverage: Linux CPython 3.12 runs the full maintained Python/docs suite;
other wheels run ownership/application smoke checks. This does not qualify later
Rust/FFI changes merely because they follow on the same branch.
