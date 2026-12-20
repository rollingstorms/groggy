# Bounded native builder convergence — 2026-12-07

## Completed ordinary-loop component under 30.1

- [x] Replace `until_converged`'s warned fixed-loop fallback with a real native
  before/after absolute maximum-change criterion. Iterate at least once, stop on
  tolerance or the explicit maximum, return final values without claiming success
  when the limit alone stops execution.
- [x] Support finite numeric scalars, node maps/ordered columns and edge maps;
  compare actual identity, reject changed domains/kinds, duplicates and invalid
  values. Empty maps converge after one body execution.
- [x] Preserve exact i64 differences; use shared exact numeric comparison and
  exact-product accumulation at mixed/floating tolerance boundaries. No graph
  clone or Python row computation; snapshots share existing immutable bindings.
- [x] Reuse the ordinary native loop executor, child preparation and shared atomic
  staging for memory/durable execution. Cancellation and validation remain in
  native code; atomic failures discard writes. Fixed-loop counters retain their
  existing aggregate update; convergence counts actual completed iterations.
- [x] Preserve criterion fields through loop aliasing, nested recording, IR
  rebuilding/inspection and public lowering. Reject foreign controls and message
  blocks before recording. Remove the unused private permissive deserializer;
  registered loops have one strict construction boundary.
- [x] Three native criterion tests and 77 Python integration/control/reference cases pass
  after a rebuilt extension. Twelve exact Fraction references independently verify
  integer/mixed/floating tolerance boundaries; draft-context errors discard their
  recorded body/bindings, and oversized tolerance integers reject. Coverage includes limits, sparse/parallel edges,
  scalar/map/column identities, exact integers, invalid initial/results, nested
  invocations, transient outputs, one atomic acceptance and durable recovery.

[API and executable example](../../../../docs/api/builder-convergence.md).
Criterion code: `src/algorithms/steps/convergence.rs`; existing executor:
`loop_step.rs`. Tests: module criterion/domain tests and
`tests/test_builder_convergence.py`.

## Explicit boundaries

The public context uses the ordinary native body and removes its optional
**automatically generated** register optimization. Explicit raw supplied batch
plans plus criteria reject rather than ignoring a criterion or substituting a
body. Register-plan convergence is not implemented. The tolerance is absolute,
not relative, and only the chosen value controls stopping. A hard limit does not
prove convergence; convergence does not prove that other side effects stabilized.
The unused prior deserializer had no callers and lived in a private module;
public registered fixed-loop APIs remain intact.

This completes the sixth of the nine inventoried facade gaps in its documented
ordinary-loop domain. Grouped values, effective global strategy and the
pass-through compilation decorator remain. Wider alternate-plan/custom/streaming
and cache/run-recording contracts retain existing parent scope. Master counts
remain 218 checked / 50 open; no new row or premature parent checkmark. Full
combined qualification and source-pinned performance evidence follow separately.

## Measured follow-up: reuse validated iteration pins

Initial [opposite-order controls](../../../benchmarks/history/2026-12/builder-convergence-initial-performance-2026-12-07.json)
compare pinned 3baaa08e and 65a93dbf wheels. Fixed-four-iteration new/old medians
span 0.998–1.072x; four convergence iterations cost 1.58–2.12x four fixed native
iterations, but take 0.61–0.69x twenty fixed iterations on the stated fixtures.
No allocation/RSS or universal bound is established. Raw samples and both orders
are retained. The check itself has real cost; fewer iterations are not a universal
speed guarantee.

The subsequent private `WatchedValue` type carries a validated immutable pin from
one comparison to the next iteration. Only the criterion constructs those pins;
initial values validate once, each new iteration result still validates, and
comparison/cancellation/domain checks remain intact. This removes the redundant
next-iteration scan of unchanged validated inputs without changing public API,
register-plan limits, publication or retained history. A new native copy-on-write
regression mutates watched map bindings and verifies earlier pins stay unchanged;
invalid subsequent values still reject. Final combined gates and controls are
recorded separately rather than reusing initial-source performance evidence.

## Supplied-plan continuation — 2026-12-08

The earlier rejection boundary above is superseded by the explicit register-plan
work in `register-plan-convergence-2026-12-08.md`. Ordinary context lowering stays
unchanged; supplied plans reuse the same criterion with one register file,
simultaneous inter-iteration carries and the native atomic coordinator. This is
not machine-code JIT and does not change the owner's deferred `compiled` contract.
