# One checked batch executor — 2026-12-02

Finite consolidation component of AR7, AR7.8, AR7.11 and 30.1 toward 0.6.0.
After all 38 declared instruction forms acquired native checked lowering, the
second numerical/graph interpreter had no remaining instruction family to serve.

- [x] Require every declared serialized instruction to lower through shared
  native kernels. Malformed plans reject; no alternate body/interpreter fallback.
- [x] Keep `BatchExecutor::new`, `execute`, `execute_with_context`,
  `allocate_slots_for_jit` and `get_slot_pointers` as compatibility APIs.
- [x] Remove the duplicate arithmetic/graph interpreter and its private unused
  owner-bound neighbor cache. The batch facade shrinks from 1,660 to 189 lines.
- [x] Simplify loop dispatch to checked plans or prepared ordinary step bodies;
  preserve custom ordinary-body guards and keep JIT execution disabled.
- [x] Preserve typed outputs independently of f64 pointer projection, including
  exact integer bits, edge-domain refusal and explicit nonnumeric rejection.

The new `try_get_slot_pointers` rejects edge/nonnumeric registers without consuming
those typed results. The legacy pointer API keeps its documented numeric projection
and zero fallback for unrepresentable values; edge registers return no pointers.
The f64 projection retains its existing integer-precision and pointer-lifetime
limits. It is not a graph operation or an enabled execution backend.

No algorithm moves into FFI or Python. Shared native arithmetic, selected adjacency,
read frames, property staging, cancellation and canonical acceptance remain the
execution authority. No pipeline naming/cache/history policy is invented. This
removes redundant implementation; it does not establish a speedup or a production
performance budget.

## Qualification

The existing checked instruction suites, native edge-binding tests and actual
worker/memory/recovery matrix remain the behavior reference. A new direct pointer
check verifies real node-shaped buffer values and explicit refusal of a raw boolean
property projection. Comparison masks keep their existing numeric representation.
One ignored empty placeholder test for the removed interpreter is retired; no
working test is dropped. Final source `324590fc` passes **1,727 native / 4,000 packaged Python tests /
308 executable examples**, strict all-target Clippy, formatting and all 500
production/62 packaged Python-source comparisons. [Local receipt](../../../benchmarks/history/2026-12/checked-edge-registers-local-qualification-2026-12-02.json)
and [wheel receipt](../../../benchmarks/history/2026-12/checked-edge-registers-wheel-qualification-2026-12-02.json).
Final platform CI is recorded separately.

## Remaining existing requirements

The current register instruction inventory is complete. Broader public facade/IR
and alternate-plan metadata, standalone sampler entry points, custom/streaming
execution, fixed-child/provisional topology, external/domain certification and
A14/A15 decisions remain in their existing parent rows. Following separate policy closeout 30.2, current inventory is
218 checked / 50 open, with 41 expanded-release rows and nine deferred. Completing
these finite components does not close unrelated requirements of a broad parent.
