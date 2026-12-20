# Composite related-entity readers — 2026-12-15

Runtime **0fe26edace6ec681d810d69ff82f060304cb3a71** implements the next bounded
component of the [0.6.0 supported-read gate](../../release-split-2026-12-15.md).
It follows the [four selected adapters](related-entity-reads-2026-12-15.md).
The master inventory remains **228 checked / 40 open / 268 rows**, allocated
22 shared gates/follow-up, six primarily 0.6.1, one later feature and 11 previous
deferrals. This implementation does not close a broad original-vision parent.

## Fixed behavior

- A failed contained-group expansion propagates through entities::MetaNode's
  related_entities instead of returning a successful neighbor-only prefix.
- Errors obtaining contained related entities propagate through the same call.
- Both meta-node wrappers recognize Int and SmallInt legacy group references
  through the existing AttrValue integer accessor. Compact missing-group IDs
  produce expansion errors; they are not treated as absent references.
- Existing integer-to-ID compatibility, including large group IDs, is preserved.
  No new general value-coercion or property-validation policy is introduced.
- Hierarchical fallback collects fallible neighbor construction; it no longer
  silently discards errors. The temporary shared graph borrow ends before that
  construction. Its existing neighbor-wrapper type is preserved.

## Retained semantics and evidence

The seven-case [native fixture](../../../../tests/meta_related_reads.rs) has five
passing controls and two failures against the prior optimized library at 6bcf7de2.
Those failures are the neighbor-prefix success and compact missing-group ID.
The exact baseline fixture/library/log hashes are retained with qualification.
The earlier [standalone diagnostic](../../../experiments/meta-related-error-probe-2026-12-15.rs)
remains a historical counterexample at that runtime, not a passing gate.

The controls preserve each wrapper's existing composition: entities::MetaNode
returns live neighbors followed by pinned contents; hierarchical::MetaNode
returns pinned contents when a group exists and live neighbor wrappers otherwise.
Absence still permits fallback. Invalid references fail the complete call.
No ordering or duplicate-removal policy is added.

Contained nodes retain original properties after subnode edits and deactivation,
and returned captured nodes can be read while the owner is mutably borrowed.
A foreign retained source keeps its own identity after its original graph drops;
the containing meta-node's owner grants neither identity nor write authority.
Rejected foreign writes preserve that owner's state and values. Directed and
undirected edge-wrapper controls preserve source/target order, duplicate loop
endpoints, endpoint revisions and inactive-edge rejection across all three
existing live edge wrappers.

## Qualification

Full local gates pass **1,954 native / 53 ignored**, including 11 doctests across
285 result groups, strict all-target Clippy, root formatting and separate serial
killed-checkpoint recovery. The focused run passes 28 cases: seven new composite
and 21 existing entity/sampler/selected-adapter controls. Fresh unpacked wheel:
**5,463 Python / one skip / 52 expected validation warnings / 347 examples**.
All 510 production and 63 packaged Python files match pinned source/artifact
bytes; Python 3.8 syntax passes. Three existing FFI build warnings remain.
[Local receipt](../../../benchmarks/history/2026-12/composite-entity-reads-local-qualification-2026-12-15.json)
and [wheel receipt](../../../benchmarks/history/2026-12/composite-entity-reads-wheel-qualification-2026-12-15.json).

[Platform run 49615638421](https://github.com/rollingstorms/groggy/actions/runs/49615638421)
passes **21 required jobs / 19 wheels**, native gates and source rebuilding;
publication is skipped. The [CI receipt](../../../benchmarks/history/2026-12/composite-entity-reads-ci-qualification-2026-12-15.json)
independently matches all 510 production files in the downloaded source archive
at exact 0fe26eda. Only Linux CPython 3.12 runs the full Python/docs suite; other
wheels run smoke checks. Ignored Cargo locks resolve independently.

Focused reruns and serial recovery are additional controls, not additions to the
headline native count. No Python API, FFI source, persistent format or algorithm
implementation changed. This correctness repair adds no new performance claim.
The existing related-adapter benchmark remains a dated measurement at its own
qualified runtime and verification-harness hash.

## Remaining release work

This completes composite failure propagation within the existing twelve-
implementation related-reader inventory. It does not claim an exhaustive review
of every public graph/query/table/algorithm read or close the whole read gate.
Reconcile the remaining supported-read inventory against current contracts and
existing conformance suites, then proceed through the finite supported mutation/
execution, storage/workflow and final artifact gates in the release split.
Known supported-path defects remain blockers irrespective of a parent's 0.6.1
allocation. No new stable row, owner decision or feature deferral is introduced.


Subsequent checkpoint: [native conversion qualification](entity-conversion-reads-2026-12-16.md)
and the [finite read exit](../../release-read-inventory-2026-12-16.md) complete the next
bounded obligations at dc5447d5. This does not retroactively broaden what 0fe26eda
proved, or close the original-vision parents.
