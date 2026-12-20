# Selected provisional removal — 2026-12-03

A finite execution component within existing 09.4b.2 / 30.1 / AR7.8. No stable row
is added or broad executor requirement closed. Fixed inventory remains 218 checked /
50 open / 268 total, including 41 expanded-release rows and nine deferred.

## Implementation

The native removal kernel now accepts an entity allocated by the current pending
batch only when it is in the current working selection. Child frame capture grants
that selection from original surviving inputs and subtree creations, so an earlier
sibling's IDs remain unauthorized. Matching creation-output maps can identify the
new entities. Root removal also authorizes IDs within its checked batch allocation ranges;
accepted-root authority remains unchanged for explicit cascade clocks and rescue.

The canonical batch already resolves its allocated numeric IDs. Removal stages
those checked IDs unchanged, retaining the original additions, explicit removal
clocks, allocation count and all intermediate immutable output pins. Nothing is
optimized away or recycled. One acceptance records both lifecycle events; explicit
effective-time reconstruction can see a transient entity between creation/removal,
and reopening the durable journal preserves that result. Omitted clocks retain the
single publication-time default. No new FFI logic, storage format or public method. Destructive geometry still
rebuilds on read; this slice makes no speed or general scale claim.

## Shared temporal correction

Regression coverage exposed two pre-existing canonical gaps. A publication could
remove a newly allocated identity before its effective birth, and equal-time edge
removal replayed before its addition. Shared publication metadata now rejects the
first case before allocation and assigns transient edge removal a phase after
addition. Both effective topology validation and effective-time reconstruction
consume that phase, including direct batches, default clocks and durable replay.
Old precisely timed history with reversed transient lifetimes rejects on time-read
instead of silently resurrecting the identity. Existing-entity event ordering is
unchanged. Earlier source qualification does not cover this correction.

## Canonical limits preserved

Property assignments to entities removed in the same atomic batch remain invalid,
including attributes provided at creation. New edges whose endpoints are removed
in that batch also reject. Duplicate removals and removal before creation reject.
These conflicts discard the entire operation without IDs or journal changes;
we do not silently discard a value or invent a property-history representation.
Newly allocated edge endpoint revisions remain unsupported: the canonical revision
payload targets previously accepted edges. This separate lifetime/history domain,
remaining frontends/custom/streaming, provenance/concurrency and broad performance
certification stay in their existing open rows.

## Verification

Implementation commits: **750647c8** (shared temporal correction) and **16fa23c0**
(selected provisional removal, retaining accepted-root cascade-clock authority).

At exact source **16fa23c09efd125989ac3ae932f8cd24e9752c3a**, all local gates pass:
**1,746 Rust tests** (53 ignored), **4,123 packaged Python tests** (one skipped,
23 established warnings), **311 executable documentation examples**, strict
all-target Clippy, formatting, changed Python 3.8 syntax, all **501 production
source** archive comparisons and all **62 packaged Python/stub** byte comparisons.
The serial SIGKILL checkpoint-recovery check passes separately.
[Local receipt](../../../benchmarks/history/2026-12/provisional-removal-local-qualification-2026-12-03.json)
and [wheel receipt](../../../benchmarks/history/2026-12/provisional-removal-wheel-qualification-2026-12-03.json).

Focused Python checks pass 183 cases. Eighteen new cases cover directed/undirected
nodes/edges, retained pre-removal versus refreshed outputs, root default/explicit
clocks, sibling isolation, duplicate and conflicting operations, reversed lifetimes,
accepted-root cascade overrides, ID preservation and exact durable reopening.
A new native test covers direct canonical batches, mixed default/explicit clocks,
equal/extreme times, final/intermediate reconstruction and failed allocation.
Previous invalid-target tests now use an ID beyond the pending allocation range;
positive cases cover the newly supported in-range behavior.

[Platform run 47129234786](https://github.com/rollingstorms/groggy/actions/runs/47129234786)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this source;
[verified CI receipt](../../../benchmarks/history/2026-12/provisional-removal-ci-qualification-2026-12-03.json).
Full maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran smoke checks. Publication was skipped. No release.
