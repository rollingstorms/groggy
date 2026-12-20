# Retained provisional-edge revisions — 2026-12-03

Completed native topology adaptation within 09.4b.2 / 30.1 / AR7.8. Native root and
working-child programs now create, remove and revise accepted/new entities through
the canonical batch contract. Existing duplicate/removal/property conflict rules
remain intentional validation boundaries. This does not close the larger frontend,
custom/streaming, provenance, concurrency or certification requirements. Inventory:
**218 checked / 50 open / 268 total**, including 41 release rows and nine deferred.

## Change

At **a38e8848**, a new edge retains its original birth endpoints and a separate
first-before/final-after endpoint revision. The tracker no longer folds a revision
into its birth record. Recording/reconstruction, effective topology validation,
retained archive validation, integrity and the explicit temporal index all consume
both records. Effective-time reads see the birth until the revision's timestamp;
equal timestamps apply birth before revision. Recorded-state diffs still report
the net new edge at its final endpoints, not a revision of a previously absent edge.

Canonical GraphBatch endpoint rows keep their integer edge-ID API and now accept
IDs within that same batch's checked new-edge allocation range. Native builder
creation outputs expose those IDs. Python GraphBatch.set_edge_endpoints still
takes an integer target; it does not accept an AddedEdge handle. This slice adds no
second mutation API, FFI business logic or storage format. Typed handle ergonomics
and wider frontend lowering are not implied by this numeric target contract.

Working children can revise only selected accepted edges or their own visible new
edges. Sibling creations are not authorized by matching numeric IDs. Root accepted
edge authority still supports cascade rescue. Node endpoints retain their existing
accepted-ID / explicit batch-global Added-position rules. Pending reads apply the
same new-edge revision without changing a prior emitted read pin.

Canonical duplicate endpoint revisions, explicit edge removal plus revision,
removed resulting endpoints, and new edges whose original endpoints are removed
in that batch still reject. We retain all birth/change payloads and clocks; no
intermediate endpoint event is optimized away or invented.

## Verification

Source **a38e8848603daea6645ee014e9f66a39ab6392fb** passes **1,748 Rust tests** (53
ignored), **4,145 packaged Python tests** (one skipped / 23 established warnings),
**311 executable examples**, strict all-target Clippy, formatting, Python 3.8
syntax, all **501 production-source** archive comparisons and all **62 packaged
Python/stub** byte comparisons. Serial SIGKILL checkpoint recovery passes separately.
[Local receipt](../../../benchmarks/history/2026-12/provisional-rewire-local-qualification-2026-12-03.json)
and [wheel receipt](../../../benchmarks/history/2026-12/provisional-rewire-wheel-qualification-2026-12-03.json).

Twenty-two new Python cases cover root/child, directed/undirected, sparse accepted
IDs, loops and parallel instances, exact f64 properties, separate/equal timestamps,
birth/final immutable captures, sibling rejection, malformed/late-output failures,
whole-operation rollback and stable allocation. Checkpoint, compaction, purge,
archive restoration and journal reopening preserve the same birth/revision states.
Two new native tests cover canonical direct batches, raw retained records versus
net diffs, recorded indexes, invalid lifetimes/targets and allocation rollback.
Existing ordinary manual coalescing/reset and accepted-edge tests remain green.

[Platform run 47137766839](https://github.com/rollingstorms/groggy/actions/runs/47137766839)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this source;
[verified receipt](../../../benchmarks/history/2026-12/provisional-rewire-ci-qualification-2026-12-03.json).
Full maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and the source rebuild ran smoke checks. Publication was skipped. Unreleased.

## Measured follow-up

[Initial controls](../../../benchmarks/history/2026-12/provisional-rewire-initial-performance-2026-12-03.json)
compare qualified 16fa23c0 / a38e8848 wheels: 18 cases / 90 timed samples after two
warmups per case, fresh directed three-node owner per sample. Public apply_batch
includes marshalling/publication/sync; batch construction, setup, verification and
reopening are excluded. Every edge's IDs, birth/final endpoints and f64 values are
checked. No local build/test jobs overlapped measurement; the machine is otherwise
not isolated. No allocator/RSS or general scale guarantee follows.

At 10,000 new edges, unchanged creation measures **35.648 → 39.876 ms memory** and
**44.845 → 49.041 ms durable**. New birth-plus-revision calls measure **66.561 /
77.862 ms** respectively, with no before comparison because the old source rejects.
This motivated the separately [qualified endpoint-payload lookup follow-up](endpoint-payload-lookups-2026-12-03.md);
its repeated controls are comparable within their bounds. These earlier numbers
do not certify that later source or imply a universal slowdown.
