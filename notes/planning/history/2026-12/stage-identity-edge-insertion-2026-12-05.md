# Pipeline stage identity and shared edge insertion — 2026-12-05

Two bounded components of existing 30.1 / 09.4b.2 / AR3 / AR5 / AR7.8 / AR7.11,
with cost controls under 32.2 and documentation under 34.2. No new master rows:
**218 checked / 50 open / 268 total**. Naming policy A14.1 is answered; the wider
pipeline, publication and performance parents retain their remaining scope.

## Completed implementation

- [x] Replace list-position stage allocation with a shared plan-local allocator.
- [x] Preserve IDs through IR rebuilds, normal/atomic builds, samplers and lowering.
- [x] Reserve imported and nested IDs before filling missing IDs; reject duplicates
  and malformed explicit IDs before replacing the builder's IR.
- [x] Retain captured message-block body IDs and flat-inspection metadata.
- [x] Add optional readable `label_stage(value, name)` metadata. Labels do not
  rename outputs, change native value types or participate in pure-operation CSE.
- [x] Keep labels/IDs outside loop variable collection and rebinding.
- [x] Make the documented IR clone own copied node payloads and allocator history.
- [x] Share private bulk edge storage insertion between prepared batches and
  ordinary validated manual creation. Public callers retain whole-input checks;
  prepared batches do not dispatch public mutation or repeat endpoint filtering.
- [x] Verify new-node references, parallel/self edges, rejected prefixes, ID
  preservation, pending manual work, immutable captures and archive recovery.

Implementation commits: `34e53e5d`, `54c748c6`, `1d8df249`, `c8b9b434`.
The initial stage suite has 27 tests; the focused builder suite before the final
flat-inspection case passed 209 tests. Two new native edge regressions and the two
existing manual creation regressions pass. Final artifact qualification and timing
controls are recorded below when complete.

## Contract and limits

Stage IDs identify stages within a plan. They are not persistent cache keys,
content hashes, invocation IDs or a promise of identical identities in independently
rebuilt plans. Optimizers can remove stages; surviving stages retain their IDs.
A loop executes the same body-stage IDs repeatedly. Readable labels may repeat.
`use_ir=False` retains its existing legacy execution and explicitly rejects IR
labelling. Raw/custom frontend effects remain separately guarded.

The allocator retains issued IDs for the plan lifetime; that is O(allocated
stages) metadata. Metadata assignment scans the structured plan. Explicit
labelling may rebuild step-first facade IR and scans its recorded steps; it is
not a per-row graph operation. Runtime computation remains in Rust, with no new
FFI loop, cache or automatic graph-history entry.

The edge helper is internal to the Graph coordinator and ordinary adapter.
It requires completed validation and disabled ordinary automatic dispatch.
The raw public manual endpoint check and prepared-batch liveness/reference checks
remain in place. Storage/pool allocation, active edge tracking and canonical
change tracking are unchanged. Single-edge scalar creation, other mutation
families and remaining compound/custom routes are not retired by this extraction.

## Remaining work within existing rows

- Broader public/alternate-plan compatibility, unsupported custom/streaming
  effects, instruction-level provenance and any persistent caching policy (30.1).
- Remaining mutation coordinators and architecture extraction (09.4 / AR3 / AR5).
- Representative workload, allocation/memory and production targets (32 / A15).
- Expanded release documentation and complete parent certification (34.2).

Earlier qualification of `1765e7f8` remains historical evidence; it does not
qualify these changed Python/native sources by implication.

## Initial combined local qualification

Combined source **c8b9b434** passes **1,787 Rust tests**, including ten doctests,
with 53 established ignored cases across 254 suite result rows. Strict all-target
Clippy, root formatting and the separate serial checkpoint-process recovery test
pass. The exact wheel passes **4,432 Python tests**, one skip, 23 established
warnings and **316 documentation examples**. All **500 production sources /
62 packaged Python/stub files** match pinned bytes. Changed Python files and the
new helper accept Python 3.8 syntax; the new tests/helper pass black/isort.

[Local receipt](../../../benchmarks/history/2026-12/stage-edge-local-qualification-2026-12-05.json),
[wheel receipt](../../../benchmarks/history/2026-12/stage-edge-wheel-qualification-2026-12-05.json).
The earlier 209-test focused builder set predates the final flat-inspection case;
the packaged suite includes all **27** new stage regressions. No pre-commit
executable/configuration is present. Platform qualification remains separate.

## Matched cost controls

[Timing receipt and all raw samples](../../../benchmarks/history/2026-12/stage-edge-performance-2026-12-05.json)
pin the previous 1765e7f8 and preceding c8b9b434 artifacts and both benchmark helpers.
The controls retain **160 measured samples**: two warmups/five measurements per
case/artifact, in opposite artifact orders, with local builds/tests stopped.

Plan construction plus build(validate=False), without graph execution or labels:

| Additions / optimization | Forward before → after, ms | Reverse before → after, ms |
| --- | ---: | ---: |
| 100 / off | 1.006 → 1.178 | 1.075 → 1.241 |
| 100 / on | 4.930 → 5.434 | 5.393 → 4.713 |
| 1,000 / off | 10.495 → 12.058 | 11.467 → 12.201 |
| 1,000 / on | 53.822 → 49.427 | 47.589 → 52.424 |

Unoptimized construction/build costs rise about **6–17%** in these controls;
optimized results are mixed. Stage metadata has a measured cost. Numerical and
graph computation are excluded, so this does not measure their runtime throughput.

Public manual row creation, with two properties per row:

| Rows / kind | Forward before → after, ms | Reverse before → after, ms |
| --- | ---: | ---: |
| 1,000 / nodes | 1.270 → 1.233 | 1.385 → 1.411 |
| 1,000 / edges | 1.453 → 1.552 | 1.544 → 1.666 |
| 10,000 / nodes | 13.121 → 14.244 | 13.868 → 13.450 |
| 10,000 / edges | 15.419 → 16.020 | 16.793 → 15.041 |

Ratios span **0.90–1.09x** previous cost. Mixed edge timings do not demonstrate a
speedup from removing the repeated check. The machine is otherwise unisolated;
these controls establish neither general no-regression nor a production budget.
No peak allocation/RSS or publishing-mode performance claim is made.

## Final compatibility qualification

Final review found that `ExecutionBlockNode.expand_to_steps()` previously accepted
raw legacy body dictionaries without IDs. Preserve that compatibility instead of
raising a new KeyError; built IR plans still retain their generated IDs. The new
regression brings the stage suite to **28 tests**. Source **1287f12b** passes the
rebuilt exact wheel with **4,433 Python tests / 316 documentation examples**,
one skip and 23 established warnings, plus all **500 production source /
62 packaged-file** comparisons.

[Final local receipt](../../../benchmarks/history/2026-12/stage-edge-final-local-qualification-2026-12-05.json)
and [final wheel receipt](../../../benchmarks/history/2026-12/stage-edge-final-wheel-qualification-2026-12-05.json).
Native gate logs are reused from c8b9b434 with byte-identical proof for all
438 Rust sources and the changed included mutation documentation. Final platform
CI runs fresh native gates. Retained timing controls apply to c8b9b434 before
this raw-inspection guard; no new final-source timing claim is made.

The first platform run **47595245342** was cancelled after this compatibility
correction and is not qualification evidence. [Final platform run 47595634335](https://github.com/rollingstorms/groggy/actions/runs/47595634335)
passes all **21 required jobs / 19 wheels**, source rebuilding and all **500
production-source** comparisons at workflow head 25fa1a89, source-equivalent to
1287f12b. [Verified CI receipt](../../../benchmarks/history/2026-12/stage-edge-final-ci-qualification-2026-12-05.json).
Only Linux CPython 3.12 runs the full maintained Python/docs suite; other wheels
run ownership/application checks. Publication is skipped. This matrix does not
qualify the subsequent edge facade source. No package or release was published.

Additional focused verification on the later f1b1c132 source executes a labelled
majority-vote message block in ordinary and atomic modes. Both retain the native
result `[2, 2, 2]`; the label is inspection metadata, not an execution parameter.
This is a focused manual check, not an additional full-suite count.
