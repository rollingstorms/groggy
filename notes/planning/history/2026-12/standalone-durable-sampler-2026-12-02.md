# Standalone durable sampler dispatch — 2026-12-02

Component of existing 09.4b.2, 30.1 and AR7.8. The previous atomic sampler work
shared connected execution; this slice adds the missing standalone durable route.
No new stable checklist row is added and the broader parent rows remain open.

## Implementation

- `StepSamplePipeline.prepare_durable` requires explicit atomic mode, preflights
  sealed native kernels and captures source coordinates/allocation/history using
  the same `DurablePipelinePlan` capture routine as ordinary pipelines.
- The shared detached executor now has a private result-finalization hook. Samplers
  validate the final `GraphViewArray` before extracting effects. There is no second
  sampler step interpreter or writable owner on the worker.
- A prepared sampler holds immutable sample pins and one ordinary prepared durable
  proposal. Acceptance rechecks source/allocation/schema/cancellation and uses the
  existing journal coordinator. No sampler-specific journal format is introduced.
- Direct Rust run methods restore prior Context outputs on execution or acceptance
  failure. Explicit preparation/acceptance keeps the existing pending-output
  contract; dropping the proposal publishes nothing.
- `BuiltSampler.run_durable(store, selected=None, *, return_profile=False,
  schema=None)` returns a list of immutable GraphViews. Native execution releases
  the GIL; acceptance stays on the store creator thread. Handles are dropped in
  `finally`, including failed preparation, execution and schema/publication.
- Sample capture moments are preserved: foreach pass-through keeps each child pin;
  fresh emission captures then-current pending values. Results are not silently
  rebound to accepted-head views. Pending samples have no write-state coordinate.

## Verification

Native sampler tests cover one acceptance for root creation/properties, exact
sample pins, readonly and empty inputs, missing/wrong output and late body errors,
worker execution, dropped/cancelled/stale proposals, foreign sources, per-call
schema rejection, unchanged allocation, effective-time reconstruction, backup and
reopen. Journal unit tests inject before-header, after-header, after-payload,
after-sync and rollback failures. Indeterminate append poisons the owner, restores
prior outputs and requires reopen; recovery finds the fully synced accepted frame.

Python tests exercise directed/undirected graphs, nested loops/foreach and capture
moments against the connected implementation, selected inputs, legacy/IR builders
with optimization enabled/disabled, root creation/edges, schema rejection, whole
operation rollback, closed owners and GIL release. The public documentation has
an executable standalone durable sampler workflow.

Source `50d70cc6ed64c1f68878ad5ddcc0962548bed5ad` passes **1,736 native tests**
(53 ignored), **4,041 packaged Python tests** (one skipped, 23 established warnings),
**310 executable examples**, strict all-target Clippy, formatting and Python 3.8
syntax. All 500 production files match the source commit; all 62 packaged
Python/stub files match the wheel. One serial SIGKILL checkpoint-recovery test
passed separately from the 1,736 count. See the
[local receipt](../../../benchmarks/history/2026-12/standalone-durable-sampler-local-qualification-2026-12-02.json)
and [wheel receipt](../../../benchmarks/history/2026-12/standalone-durable-sampler-wheel-qualification-2026-12-02.json).
[Manual CI run 47025654629](https://github.com/rollingstorms/groggy/actions/runs/47025654629)
passed all 21 qualification jobs, 19 wheels and the source rebuild at this exact
source. The [verified CI receipt](../../../benchmarks/history/2026-12/standalone-durable-sampler-ci-qualification-2026-12-02.json)
checks 500 production sources. Maintained Python/docs suites ran on Linux 3.12;
other wheels ran application/ownership checks and the source rebuild ran isolated
smoke checks. Publication was skipped. This qualifies `50d70cc6`; later cache
optimization is qualified separately.

## Remaining boundaries

Explicit atomic mode is required for durable execution. Connected non-atomic
compatibility keeps its established incremental behavior. Fixed-child topology,
custom/streaming kernels and broader frontend/IR metadata retain their existing
unsupported boundaries. No service scheduling or concurrent access to the durable
owner is authorized. No performance speedup, production workload budget or complete
parent-row certification is claimed. Fixed inventory remains 218 checked / 50 open:
41 expanded-release rows and nine deferred.

## Owner decision for the next topology slice

On 2026-12-02 the owner accepted these child execution rules explicitly:

- A working child contains its original surviving members plus entities created
  by that child. Creations belonging to siblings remain outside the child.
- Previously returned views preserve their immutable capture state.
- If an earlier child removes something a later child requires, reject the whole
  atomic operation. Do not silently skip the invalid child or partially publish.

This settles the selection policy for the existing fixed-child/provisional
requirement in 09.4b.2 / 30.1 / AR7.8. Recording this answer does not implement
child topology or remove its current explicit execution guard.

The [concrete executor/staging plan](child-topology-execution-plan-2026-12-02.md)
maps the accepted rules to the current guard, frame capture, provisional endpoint
and foreach output boundaries. It records exit fixtures without claiming support.
