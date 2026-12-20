# Grouped values and effective update strategy

## Completed components

- [x] Immutable grouped label handle and native sum/mean/min/max/count transforms.
- [x] Sparse node identity alignment, typed finite/null keys, canonical table
  numeric/null behavior and composable node-map results.
- [x] Memory/durable, normal/atomic and transient/persistent execution; ordinary
  loops, immutable aliases, rollback and recording guards.
- [x] Effective per-builder synchronous/ordered message-visibility selector.
  Explicit block modes override; old unselected behavior stays ordered. Both
  native modes evaluate serially. This is not a global scheduler.
- [x] Source-pinned full native and exact packaged Python/documentation gates.
- [x] Grouped/strategy source 9973bcfc platform matrix; the later combined source requires its own run.

Implementation commits: **39313b6a** (grouped values), **9973bcfc** (strategy).
[Grouped contract](builder-grouped-values-2026-12-07.md),
[strategy contract](builder-update-strategy-2026-12-07.md).

## Qualification boundary

Production source **9973bcfc** passes **1,807 native tests** (ten doctests
included), 53 established ignored cases, strict all-target Clippy, root formatting
and separate serial killed-checkpoint recovery. The exact release wheel passes
**4,947 maintained Python cases / 327 documentation examples**, one skip and
52 visible validation warnings. Of those warnings, 29 additional instances are
existing intentional message-block variable-redefinition diagnostics exercised
by the strategy tests; none are suppressed. All **505 production sources /
63 packaged Python/stub files** match pinned bytes. Eight changed Python
source/test/gate files accept Python 3.8 grammar. Two established untouched
FFI compile warnings remain. No pre-commit executable/configuration is present.

[Local receipt](../../../benchmarks/history/2026-12/builder-groups-strategy-local-qualification-2026-12-07.json),
[wheel receipt](../../../benchmarks/history/2026-12/builder-groups-strategy-wheel-qualification-2026-12-07.json).
The prior 60a546b1 platform matrix is historical, not proof for this new source.
No tag, release publication or main merge is performed.

## Fixed inventory and next work

The existing nine-entry frontend inventory is now **8 completed / 1 deferred**;
`compiled` still passes through without JIT. The owner chose to defer it until
machine-code JIT, declining the proposed native-register-first implementation.
Broader row **30.1** also retains alternate/custom/streaming effects, explicit
register-plan convergence, persistent cache policy and optional explicit run
recording. It stays open. This slice adds no master rows.

Master inventory remains **218 checked / 50 open / 268 total**: 41 release rows
and nine deferred. Component completion is recorded here and in the facade
inventory, without implying that all overlapping parent requirements are done.

## Grouped public-call baseline

[Raw paired-order baseline](../../../benchmarks/history/2026-12/builder-group-transform-baseline-2026-12-07.json)
retains the exact 9973bcfc wheel and helper hashes, 126 measured samples/calls and
36 warmup calls. Each timed call performs all five aggregates, explicit transient
attachments and Python profile conversion. Fixture/plan construction, independent
arithmetic references and output/head assertions are outside the timer. Builds
and tests were stopped; the local host was otherwise unisolated.

| Nodes | Groups | Forward median ms | Reverse median ms |
| --- | --- | --- | --- |
| 1,000 | 1 | 2.563 | 2.430 |
| 1,000 | 100 | 2.842 | 2.303 |
| 1,000 | 1,000 | 3.142 | 3.734 |
| 10,000 | 1 | 23.254 | 24.255 |
| 10,000 | 100 | 23.464 | 24.309 |
| 10,000 | 10,000 | 35.534 | 35.257 |
| 100,000 | 1 | 353.057 | 351.151 |
| 100,000 | 100 | 381.667 | 363.087 |
| 100,000 | 100,000 | 484.264 | 497.449 |

These are same-source baselines; the old facade had no working operation to
compare. There is no speedup, allocation/RSS, production latency or universal
scaling claim. Partitions are recomputed per aggregate. A15 production budgets
and broad numerical throughput requirements remain in their existing rows.

## Combined follow-up source

The subsequent [timed setter/effect guard](builder-timed-setters-2026-12-07.md) and
[literal/default plus loop-export fixes](builder-literal-fidelity-2026-12-07.md)
produce final combined source **4111291d**. Its exact wheel passes **5,078 Python /
329 examples** with all 505 production sources and 63 packaged-file comparisons.
Rust/FFI bytes match the qualified 1,807-test gates; reuse is explicit in its
[local receipt](../../../benchmarks/history/2026-12/builder-literal-exports-local-qualification-2026-12-07.json).
The grouped timing baseline above still qualifies source 9973bcfc, not a new
performance measurement for these follow-ups. Final platform qualification is
pending. Facade and master counts remain unchanged.

### Grouped/strategy platform qualification completed

[Run 47894916711](https://github.com/rollingstorms/groggy/actions/runs/47894916711)
passes all **21 required jobs / 19 wheels / 505 production-source comparisons**.
[Verified CI receipt](../../../benchmarks/history/2026-12/builder-groups-strategy-ci-qualification-2026-12-07.json).
Workflow head f85577ee has production bytes identical to source 9973bcfc. Native
gates and source rebuilding passed; publish was skipped. The full maintained
Python/docs suite runs on Linux CPython 3.12; other wheels run scoped ownership
and application checks. This result does not qualify the later combined source.
Intermediate timed-setter run 47896904367 was cancelled after being superseded
by final combined-source qualification, avoiding further intermediate builds.

## Implementation boundary review

The runtime change spans ten implementation files: one 160-line native grouping
step, a small shared table transform, and the existing builder recording/lowering
modules. This is a local responsibility review, not an independent audit or full
certification of every library method.

- Label capture uses the existing immutable alias mechanism. The native grouping
  step validates actual node domains against read authority, then delegates key
  equality and reductions to BaseTable. Results use the established node-map
  consumer contract. No writable graph clone or separate grouping engine.
- Strategy is local recording state copied into each message execution block.
  Existing ordered/synchronous kernels own execution; there is no runtime global
  mode, scheduler or new concurrency guarantee.
- Effective-time setters marshal controls to canonical native staging. Explicit
  timestamps retain persistent-atomic requirements; no second publication path.
- Automatic lowering declines unrepresentable value domains and graph effects.
  Ordinary loop definition tracking reflects real outputs and initialized carries;
  explicit register stores retain their existing binding semantics. All native
  instruction formats remain unchanged.
- Group partitions are recomputed per aggregate. No index, persistent cache,
  checkpoint or run history is introduced implicitly. Broader caching/execution,
  production performance and service requirements keep their existing rows.

Final platform verification for the complete source is recorded below. The owner
settled the decorator question by deferring it until machine-code JIT; see
`builder-compiled-contract-2026-12-07.md`.

## Final combined platform qualification

- [x] Final combined source **4111291d**: all **21 required jobs / 19 wheels /
  505 production-source comparisons** pass in
  [run 47899391401](https://github.com/rollingstorms/groggy/actions/runs/47899391401).
  Fresh native gates and source rebuilding passed; publication skipped.
  [Verified receipt](../../../benchmarks/history/2026-12/builder-literal-exports-ci-qualification-2026-12-07.json).

Workflow head 5c2d4501 has identical production bytes. Full maintained Python/docs
coverage is on Linux CPython 3.12; other wheels have scoped ownership/application
checks. Later benchmark/review prose commits do not change the qualified runtime.
The fixed inventory remains 8 completed / 1 deferred facade, 218 checked / 50 open
master rows. The JIT deferral is settled; broader parent scope remains open. Unreleased.
