# Shared ordered IR binding dependencies — 2026-12-08

Target: concrete binding dependency gap under **30.1 / AR7.7**.
Status: implementation and focused tests pass; final artifact qualification pending.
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
