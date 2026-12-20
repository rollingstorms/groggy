# Supplied native register-plan convergence — 2026-12-08

Target: the explicit register-plan convergence gap under **30.1 / 09.4b.2 / AR7.8**.
Status: **finite component complete**, qualified implementation `7040abc0`. This does not close those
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

## Qualified evidence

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

## Final source qualification

Source `7040abc0` passes **1,845 native tests / 53 ignored**, ten passing doctests,
strict all-target Clippy, root formatting and separate serial process-kill recovery.
The fresh release extension and unpacked wheel pass **289 focused Python tests**,
**5,190 maintained Python / one skipped / 52 established warnings**, and **335
executable documentation examples**. Changed Python files accept Python 3.8 syntax;
scoped Black/isort pass. Two established unrelated FFI warnings remain.

All **505 production sources / 63 packaged Python/stub files** match the pinned
archive/artifact; production fingerprint
`919adb54ef83681ebcc302609bbc2454b93eea908f05945eaca93d3d015fab20`.
[Local receipt](../../../benchmarks/history/2026-12/register-convergence-local-qualification-2026-12-08.json)
and [wheel receipt](../../../benchmarks/history/2026-12/register-convergence-wheel-qualification-2026-12-08.json).
Fresh final-source platform qualification remains a release gate; no publication.

[Matched controls](../../../benchmarks/history/2026-12/register-convergence-performance-2026-12-08.json)
reuse the existing helper with explicit programs. Two opposite orders over
100/1,000/10,000 nodes retain 504 timed calls and 144 warmup calls. Fixed-four new/old
median ratios span **0.73–1.08x**. Four convergence iterations cost **1.73–2.37x**
four fixed iterations, while costing **0.41–0.67x** twenty fixed iterations on
these fixtures. Criterion validation has real cost. Results validate every call;
initialization/attachments/profile conversion are timed, setup/assertions are not.
The host was otherwise unisolated; no universal speedup or allocation/RSS bound.

## Named follow-up within existing 30.1

A source-level planning probe reproduced two issues in the public IR planner:
reusing one `ParallelAnalyzer` duplicates dependency levels/groups (two become
four), and an in-place binding update produces a false cycle in the separate
batch-plan dependency analysis. Ordinary certified native execution is not shown
to fail by these probes. The repeated-analysis issue is a bounded next repair;
binding resolution needs the authoritative def/use contract shared across planner
consumers. Keep both under existing 30.1/AR7.7, without adding checklist rows or
crediting planner estimates as actual native parallel execution.

Master remains **221 checked / 47 open**, including **36 release-scope rows / 11
deferred**. 08.3, 07.3 and 07.4 are closed. Wider execution parents remain open.

### Binding-dependency continuation

The named false-cycle/old-binding follow-up above is now repaired within its
bounded dependency consumers at `b45d512e`; see
[shared ordered dependencies](ir-binding-dependencies-2026-12-08.md). Broader
control-flow, scalar/fusion inference and custom-effect work remains in existing
parents; no general frontend completion is inferred.
