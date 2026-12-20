# Checked edge registers — 2026-12-02

Finite component of 09.4b.2, 30.1 and AR7.8 toward expanded 0.6.0. The last
previously unlowered opcode, `load_edge_attr`, now uses the same checked native
kernel as ordinary edge property loading. Two explicit variable-binding opcodes
complete edge result flow: `load_edge_prop` and `store_edge_prop`.

- [x] Preserve selected sparse edge IDs, typed values and pending edge creation,
  revisions and explicit property clocks on memory and durable workers.
- [x] Import/export numeric edge maps explicitly, with scalar-to-edge export,
  subset projection and shared immutable exact-membership bindings.
- [x] Keep node/edge domains distinct, even when numeric IDs coincide; never
  silently export edge rows through `store_node_prop`.
- [x] Reuse shared arithmetic, unary, comparison/where, reduction and normalization
  kernels, including exact integer copies and scalar-to-node reduction results.
- [x] Preserve independent aliases and carried register domains, zero-iteration
  behavior, empty edges, fixed foreach frames, failure rollback and recovery.
- [x] Reject node-shaped JIT pointer projection while any typed edge register
  remains; keep disabled JIT execution disabled and existing node pointer access.

All 38 serialized instruction forms now have checked lowering. A supported
opcode does not bypass its native operand/domain rules. `broadcast_scalar` remains
node-shaped; `store_edge_prop` can explicitly broadcast a scalar onto edge IDs.
Register initialization stays the established zero-valued node-map convention.
Neighbor-specific operations retain their node input requirements. Map bindings
remain transient until an explicit `core.attach_edge_attr` or node attachment.

This repairs historical edge loading that created an ambient variable named after
the attribute while leaving only a default scalar in the destination slot. Values
now enter the requested edge register, and named output is explicit. The new Rust
`BatchInstruction` variants require downstream exhaustive matches to add arms;
existing node instruction spellings and result contracts remain.

The public Rust `BatchExecutor` continues to delegate to the checked kernels.
`try_get_slot_pointers()` explicitly rejects edge registers; the legacy
`get_slot_pointers()` returns an empty list for that unsupported projection. It
never hands an edge-length buffer to a node-count consumer. Pointer lifetime and
integer-to-f64 projection limits of the compatibility facade remain unchanged.

## Evidence and remaining scope

`tests/checked_edge_registers.rs` compares pending sparse edge results against
known values, actual worker execution, memory and reopening on both graph kinds.
Direct executor checks cover output domains, the former ambient-variable side
effect and refusal of unsafe node-shaped projection. Domain/math errors preserve
journal bytes and allocation. Native binding tests verify exact sharing, subset
projection, independent rebinding and typed carried values.

`tests/test_checked_edge_registers.py` covers independent numerical expectations
for arithmetic, unary functions, compare/where, four reducers and four normalization
modes on both graph kinds and direct/imported edge registers. It also checks exact
integers above 2^53, fixed foreach, empty/zero loops, failure and continued ID
allocation. The previous unsupported-plan fixture now supplies a genuinely
malformed default rather than a supported edge load.

The executable contract is in [checked numeric plans](../../../../docs/api/checked-numeric-loop-plans.md).
Final source `324590fc` passes **1,727 native tests** (53 ignored), **4,000
packaged Python tests** (one skipped, 23 established warnings), **308 executable
examples**, strict all-target Clippy, formatting and all source/artifact checks.
[Local receipt](../../../benchmarks/history/2026-12/checked-edge-registers-local-qualification-2026-12-02.json)
and [wheel receipt](../../../benchmarks/history/2026-12/checked-edge-registers-wheel-qualification-2026-12-02.json).
The companion consolidation removed the redundant interpreter; register execution
retains one checked implementation. Final CI is recorded separately. No new speed
or allocation/RSS guarantee is claimed. The Python IR frontend still declines
ambiguous edge-use compilation; broader facade/IR and alternate execution metadata
remain in the existing parents. Following policy closeout 30.2, current counts are 218 checked / 50 open
(41 expanded-release rows and nine deferred); no stable row is added.
