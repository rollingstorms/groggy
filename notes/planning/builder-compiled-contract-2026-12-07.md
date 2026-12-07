# Compilation facade: pending contract and implementation boundaries

This records the remaining existing 30.1 frontend component, not a new checklist
row. `compiled` currently returns its function unchanged. The owner was asked
whether to implement explicit native register compilation first, with unsupported
programs rejected, or retain the decorator for future machine-code JIT. No answer
has arrived during this slice; no decorator behavior is changed.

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

## Proposed acceptance boundary, subject to the owner's answer

Prefer an explicit native register-compilation contract first. Reuse checked
execution and canonical outer publication. Define supported computation regions,
named exports and effect boundaries before changing the decorator. Test recorded
plans and actual memory/durable results, exact integers/defaults, return values,
property/time/history effects, unsupported rejection and failure rollback. Do not
claim machine-code generation, JIT speedup or caching from native register plans.

Broader alternate/custom/streaming execution and persistent cache/run policy stay
in their existing parent rows. This preparation closes none of those requirements.
