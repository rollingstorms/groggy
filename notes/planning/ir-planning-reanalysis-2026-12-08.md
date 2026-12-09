# Repeatable public IR planning — 2026-12-08

Target: bounded public/alternate frontend behavior under **30.1 / AR7.7**.
Status: implementation and focused regressions pass; final artifact gate in progress.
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
