# Repeatable public IR planning — 2026-12-08

Target: bounded public/alternate frontend behavior under **30.1 / AR7.7**.
Status: **bounded component complete**, source `ae350a23`.
No broader execution parent closes and no new checklist row is introduced.

## Reproduced defect and repair

`ParallelAnalyzer.analyze()` builds dependency levels and groups. Reusing the same
analyzer appended levels from the current graph to those retained from the prior
analysis. A two-group program produced four groups on the second call; appending
a third stage produced five groups instead of three. The sequential fallback was
fresh, so the returned plan's two representations disagreed.

The level builder now derives a local list and replaces its previous derived
levels once the pass finishes. Each call reports the current graph once; previously
returned plans keep their own level/group lists. Existing dependency extraction,
scheduling estimates, variable lifetimes and native execution remain unchanged.
No planner cache or new invalidation policy is introduced.

Two failing-before public regressions now pass: repeated analysis has identical
groups/dependencies/serialization, and analysis after a graph append includes each
current stage once while preserving the older plan. `tests/test_ir_parallel_planning.py`
plus existing loop metadata and register-convergence tests pass **38 cases**.

This is planning metadata, not an implemented native parallel scheduler. Estimated
speedups remain estimates. The repair does not certify custom/streaming effects.

## Remaining binding-dependency issue

An independent probe constructs a normal initializer for `x` followed by an
in-place `x = x + x` IR node. `IRGraph.get_dependencies` resolves through the last
name definition, causing the batch planner to report a self-cycle. The parallel
analyzer has a separate input/producer model with a related read-before-write
problem. This remains open under the existing frontend/expression consolidation
rows; ordinary certified native execution is not shown to fail by this probe.

The follow-up should establish one ordered binding/def-use authority and migrate
batch/parallel planning, optimizer and analysis consumers, preserving previous-value
reads, overwritten bindings and anti/output dependencies. Avoid a local special
case that leaves planners with conflicting dependency models. The existing native
immutable alias and register contracts are acceptance references, not foundations
to rebuild. This finding adds no master row and is not silently marked complete.

## Final qualification

Fresh unpacked release wheel: **5,192 Python / one skipped / 52 established
warnings**, **335 documentation examples**; focused planner/loop/register suite
**38 passed**. Python 3.8 grammar and scoped test Black/isort pass.
All **505 production files / 63 packaged Python/stub files** match source `ae350a23`.
All **442 Rust sources and six recorded Cargo/package inputs** remain unchanged
from `7040abc0`, preserving its **1,845 native / 53 ignored / ten doctests**, strict
Clippy, root formatting and serial process-kill recovery evidence. Those native
gates were not rerun for this pure Python change. Two established FFI warnings remain.

[Local receipt](../../../benchmarks/history/2026-12/ir-reanalysis-local-qualification-2026-12-08.json) and
[wheel receipt](../../../benchmarks/history/2026-12/ir-reanalysis-wheel-qualification-2026-12-08.json).
Production fingerprint:
`4b72b73dd4b8a84cc09cb521030b7e1c0ebe0f1384452093d0b7352d981d6387`.
Fresh final-source platform qualification remains a release gate. No release or
native parallel execution/performance certification is claimed.

Master remains **221 checked / 47 open; 36 release-scope / 11 deferred**. This is
an existing 30.1 component repair, not a new master row or parent closeout.

### Binding-dependency continuation

The named false-cycle/old-binding follow-up above is now repaired within its
bounded dependency consumers at `b45d512e`; see
[shared ordered dependencies](ir-binding-dependencies-2026-12-08.md). Broader
control-flow, scalar/fusion inference and custom-effect work remains in existing
parents; no general frontend completion is inferred.
