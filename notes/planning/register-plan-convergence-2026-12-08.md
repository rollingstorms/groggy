# Supplied native register-plan convergence — 2026-12-08

Target: the explicit register-plan convergence gap under **30.1 / 09.4b.2 / AR7.8**.
Status: implementation present; final gates in progress. This does not close those
broader parents or add a new master checklist row.

## Finite component and implementation

The preceding public native convergence context supported ordinary bodies but
rejected any explicitly supplied `batch_plan` with `watched` and `tolerance`.
Eight memory/durable node/edge cases reproduced that rejection before this repair.

- Keep one `LoweredBatchPlan` register execution loop. Fixed plans call the same
  implementation without a criterion; criterion plans reuse the existing exact,
  typed, cancellable `Convergence` validator and immutable watched pins.
- Initialize registers once per loop invocation. Compare the named exported outer
  value after each completed iteration. Preserve simultaneous carried-slot
  assignments only between iterations that will continue; do not run carries
  after early stopping or the hard limit.
- Return completed iteration counts for successful criterion runs; fixed-loop
  statistics retain their existing behavior. The hard limit returns final values
  without asserting convergence.
- Preserve supplied-plan precedence over ordinary-body metadata. Invalid plans
  still reject at native preflight; there is no body substitution. The watched
  named value must exist before the loop and must be explicitly exported by the
  program to observe changes; an unchanged watch may converge after one iteration.
- Keep the public `until_converged` context on its existing ordinary lowering.
  This continuation enables explicit plans; it does not introduce automatic
  register optimization or machine-code JIT. The `compiled` decorator stays deferred.
- All stopping arithmetic and register execution remain in Rust; no FFI business
  logic, new interpreter, per-node Python loop or repeated FFI iteration is added.

## Evidence being qualified

- Native carried-register regression proves iterations retain state and that the
  final register file is not advanced by a carry after stopping.
- `tests/test_register_plan_convergence.py`: node/edge plans, sparse IDs, parallel
  and loop edges, early stops/limits, memory/durable acceptance, reopen, transient
  outputs, invalid/missing/domain-changing watches and atomic prefix rollback,
  exact high integers and independent nested invocations.
- Existing ordinary convergence, strict malformed-plan, typed register and IR
  metadata suites remain compatibility gates.
- Reuse `benches/builder_convergence_controls.py` with `--register-plan` to compare
  fixed-loop behavior across wheels and measure the criterion cost separately.
  No memory, production throughput or universal speed claim is inferred.

## Remaining parent work

This finishes a named plan-control gap only after qualification. Broader public
IR/alternate-plan contracts and unported invocations, custom/streaming effects,
optional persistent caching and explicit run recording remain under existing
execution rows. Mutation migration outside these certified programs retains its
original scope. No additional open owner policy is answered here.
