# Builder mask union — 2026-12-06

Finite completion in existing 30.1 / AR7.8, with documentation under 34.2.
The master inventory remains **218 checked / 50 open / 268 total**.

## Results carried forward

The preceding [edge facade slice](public-builder-edge-facade-2026-12-05.md) is
committed/pushed through 6d902c57, production f1b1c132. Exact-wheel gates passed
4,543 maintained Python tests and 317 examples; native evidence includes 1,787
passing tests and strict Clippy. Platform run 47598265646 passed all 21 required
jobs / 19 wheels and source rebuilding. Its receipts retain exact source bounds;
they do not qualify subsequent production edits. No package was published.

## Completed component

- [x] Replace the stale unsupported OR placeholder with native `core.max` lowering.
- [x] Reject foreign builder handles before recording a stage; reject raw scalar
  operands through Python's ordinary unsupported-operator behavior.
- [x] Verify complete mask truth tables and composition with AND/NOT for selected
  node and edge instances, including parallel edges and a self edge.
- [x] Verify legacy/IR, optimization on/off, ordinary/atomic execution, immutable
  old views, wrong-kind atomic rollback and durable nested-loop recovery.

Focused suite: `tests/test_builder_mask_union.py`, **22 passed**. Native and FFI
sources are unchanged. This is planning delegation, with no per-row Python work.
The [executable API documentation](../../../../docs/api/builder-elementary-math.md#numeric-mask-union)
explains numeric 0/1 masks and non-binary, scalar and incompatible-kind behavior.
Full combined qualification belongs to the final source checkpoint of this slice.

## Remaining scope

Grouped values, graph facade methods, actual convergence, strategy execution,
custom/alternate plans and compilation remain under their existing parent rows.
No broader row is closed by this component and no speed claim is made.

## Explicit block boundary

The new standalone numeric/topology facades reject inside message-pass blocks
before recording stages or consuming variable names. Four direct guard cases
plus the existing durable-message/stage suite pass **56 tests** (13 validation
warnings in that focused group). This prevents step-only facades from silently
escaping the active execution context. It does not certify their per-node block
execution. The initial 7e3d8fb6 wheel separately passed 4,725 tests / 321 examples;
final qualification must use the later guarded production source.
