# Ordered typed loop bindings — 2026-12-03

Finite frontend/IR component of 09.4b.2, 30.1 and AR7.8 toward expanded 0.6.0.
The fixed checklist remains 218 checked / 50 open / 268 total.

## Completed component

- [x] Capture aliases at their original statement positions. Reading a saved
  binding after redefining its source must retain the original value.
- [x] Preserve immutable native values across register/caller bindings, including
  exact integers, scalar/node/edge domains, columns and opaque read objects.
- [x] Compile supported edge computations and legacy binary spellings through
  the same checked kernels, with native errors for invalid operand domains.
- [x] Recognize executed named stores as compiled-loop exports, keeping private
  registers and zero-iteration stores out of frontend output metadata.
- [x] Reset reusable compiler state between independent bodies and share the
  supported-family inventory with LoopIRNode.

## Reproduced failure and implementation

Before this change, loading x=9007199254740993, aliasing x to saved, redefining x
and aliasing saved to answer publishes answer=0.0. The compiler omitted aliases
from the instruction stream and emitted stores only at the end, after source
redefinition/register reuse. It also unconditionally imported/exported node maps.

New serialized `load_value` and `store_value` bindings share immutable StepValue
references without numeric casts, projection, broadcast or attachment. Missing
names fail. Native consumers retain their existing domain checks. Explicit
node/edge load/store instructions retain their selection/broadcast contracts.
The instruction inventory is now 40. Exhaustive downstream Rust enum matches
must add the two variants; there is no storage format or graph mutation API change.

The compatibility executor retains typed opaque outputs while refusing their
node-shaped pointer projection. Numeric columns project in selected node order;
edge registers never enter a node-length buffer. JIT remains disabled.

The Python validator now recognizes actual compiled named stores after a positive
iteration count. Both IR and legacy builder modes compile supported binary forms.
This does not certify every public IR/parallel-plan feature or custom/streaming
execution. Existing A14 naming/cache and A15 workload decisions remain separate.

## Evidence

`tests/checked_value_bindings.rs` covers direct scalar/column/edge/graph-view
bindings, exact integers, rebinding independence, pointer refusal, invalid slots,
missing names and zero iterations. `tests/test_batch_binding_order.py` covers
ordered aliases, source redefinitions, sparse IDs, both graph kinds, memory and
durable workers, scalar shape, edge arithmetic/normalization/where/reduction,
reopening, atomic failure, compiler reuse, actual builder compilation and output
metadata. Existing register, fusion and compiler suites remain the reference.

Local qualification, exact source/artifact pins, platform run and bounded public
call controls will be recorded after final gates. Bindings share references but
perform name lookups; compiled aliases now also bind their target register
immediately. No general performance, allocator/RSS or production-scale claim.

## Loop metadata follow-up

- [x] Capture body, nested loop-variable pairs and supplied batch plans when a
  LoopIRNode is constructed. Inputs remain editable by the caller without
  changing that node's recorded program.
- [x] Include the supplied plan in inspection JSON as well as executable step
  exports. Both exports independently copy nested metadata. Absent, explicitly
  empty and invalid plans remain distinct; malformed supplied plans still reject
  through the native validator instead of being silently discarded.

`tests/test_loop_ir_metadata.py` verifies constructor and export independence,
JSON compatibility and exact empty/invalid-plan preservation. This is metadata
fidelity, not a new execution backend or a persisted pipeline-history policy.

The builder-to-IR adapter also used truthiness for controls: zero iterations became
one and an explicitly empty plan disappeared. It now preserves exact supplied
controls and non-None plans; no truncating integer conversion happens during IR
construction/export. Native validation rejects invalid controls/plans. Focused
regressions exercise the actual optimized builder, including rejection at zero
iterations. This completes the metadata component rather than adding a new row.
