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
- [ ] Platform matrix for this production source; earlier runs cover other bytes.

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

[Local receipt](../benchmarks/builder-groups-strategy-local-qualification-2026-12-07.json),
[wheel receipt](../benchmarks/builder-groups-strategy-wheel-qualification-2026-12-07.json).
The prior 60a546b1 platform matrix is historical, not proof for this new source.
No tag, release publication or main merge is performed.

## Fixed inventory and next work

The existing nine-entry frontend inventory is now **8 completed / 1 remaining**;
`compiled` still passes through without JIT. Its proposed first step is explicit
compilation into the existing native register vocabulary, rejecting unsupported
programs; that contract has been asked of the owner before implementation.
Broader row **30.1** also retains alternate/custom/streaming effects, explicit
register-plan convergence, persistent cache policy and optional explicit run
recording. It stays open. This slice adds no master rows.

Master inventory remains **218 checked / 50 open / 268 total**: 41 release rows
and nine deferred. Component completion is recorded here and in the facade
inventory, without implying that all overlapping parent requirements are done.

A grouped public-call timing baseline is being measured separately; no speedup,
allocation/RSS, production latency or universal scaling guarantee is established
by these correctness gates. Partitions are recomputed per aggregate.
