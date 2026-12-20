# Compilation facade: deferred until machine-code JIT

This records the remaining existing 30.1 frontend component, not a new checklist
row. **Owner decision, 2026-12-07: keep `@compiled` deferred until machine-code
JIT.** The proposed native-register-first decorator contract was not selected.
`compiled` currently returns its function unchanged; no decorator behavior changes.
Existing native register execution and supported loop compilation remain available.

This settles the owner question, not the implementation. The nine-entry facade
inventory remains **8 completed / 1 deferred**. Broader row 30.1 stays open;
this decision does not defer its other requirements or change master row counts.

## Concrete preparation findings

- The native checked register executor already works and its 40-instruction
  vocabulary is qualified. This does not imply that arbitrary Python definitions
  or whole builder programs have a faithful compilation route.
- `compile_loop_to_batch_plan` compiles supported loop bodies. A standalone
  `@algorithm` probe returning `g.nodes(2.0) * 3.0` emits a prefixed init plus a
  terminal property attachment and currently returns no batch plan. It must not
  be presented as a successful compilation merely because building succeeds.
- The register `StoreNodeProp` instruction exports an intermediate binding, not
  a graph attribute. Automatic lowering now refuses attachments; ordinary native
  execution preserves them. See `builder-timed-setters-2026-12-07.md`.
- A compiled numerical region must explicitly export values consumed by later
  ordinary stages; temporary registers are private. Real property writes must
  stay on canonical staging or gain a separately designed native instruction.
  Reusing the existing similarly named binding store is incorrect.
- Literal/default lowering must preserve numeric domains and exact i64 values,
  or reject the program explicitly. Current float-only instruction fields are
  not authority to narrow arbitrary integer inputs. Prefix normalization alone
  is insufficient proof of parity.
- Explicit timestamps, captures, selection/topology changes, message visibility,
  nested controls, aliases, cancellation and final-output restoration require
  truthful boundaries. Unsupported effects cannot be dropped or silently
  reinterpreted as ordinary successful compilation.

## Future implementation boundary

Machine-code JIT remains future work. Before changing the decorator, define
supported computation regions, named exports and effect boundaries. Test actual
memory/durable results, exact integers/defaults, return values, property/time/history
effects, unsupported rejection and failure rollback. Existing native register
plans alone do not satisfy this decision or justify machine-code generation,
JIT speedup or caching claims.

Broader alternate/custom/streaming execution and persistent cache/run policy stay
in their existing parent rows. This preparation closes none of those requirements.
