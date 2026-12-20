# Bounded algorithm liveness review — 2026-12-03

Continuation of existing 02.2 / 03.2 / 01.2 after the frontend alias repairs.
No new stable checklist row, test-count credit or broader liveness closeout.
Code source 462b3ae3; native sources are unchanged from qualified 0e3f2b63.

## Direct pool references inspected

Four production `pool()` uses remain in the algorithms tree; the other matches
are tests. This is a direct-call inventory, not proof about every indirect reader.

| Caller | Purpose / authority |
| --- | --- |
| `property_batch::allocation_base` | Allocation counts bind provisional-ID coordinates after write-coordinate validation; not active membership iteration. |
| `DurablePipelinePlan::capture` | Allocation baseline only; selected immutable input and owner coordinates validate separately. |
| `checked_dijkstra_weights` | Frozen input reads its captured values/endpoints. Live fallback validates selected nodes and active endpoints before accessing GraphSpace property references in the pool. |
| A* heuristic loading | Frozen input uses captured attributes/overlay; live fallback resolves properties through GraphSpace references. Start/goal access follows the selected property reader. |

The captured AlgorithmRead CSR is built from its supplied GraphView node/edge
selection and validates endpoint containment. Graph::edge_endpoints rejects edges
outside current GraphSpace. Historical GraphView endpoints/values remain those of
the captured source; current-owner membership is not substituted for them.
Existing frozen A*/Dijkstra and captured-algorithm conformance suites remain the
executed evidence. The 1,750-test native qualification is unchanged.

## Reproduced legacy utility differences

The public Rust convenience helpers in `algorithms::pathfinding::utils` retain
older behavior outside the certified classic wrappers:

1. Capture edge weight `1.0000000001`, update the owner to `9.0000000001`, and call
   `collect_edge_weights` with the frozen Subgraph. Its result reads the current
   owner's `9.0000000001`; the frozen GraphView correctly retains `1.0000000001`.
2. The same legacy weight helper omits an ordinary small integer weight: the
   captured value is `SmallInt(2)`, while its result contains no pair. Its numeric
   match only handles Int/Float/Float64 rather than the canonical numeric reader.
3. `bfs_layers` and `dijkstra` called with source 999 outside a two-node captured
   selection return `{999: 0}` / `{999: 0.0}`. Their infallible HashMap signatures
   cannot express the checked API's explicit invalid-source error, and their
   fallback ignores neighbor-read errors.

[Reproducible probe, source pins and exact output](../../../benchmarks/history/2026-12/legacy-path-liveness-review-2026-12-03.json).
Only Groggy APIs are used. The checked classic algorithm wrappers do not call
these legacy convenience functions. This probe therefore does not invalidate the
captured-kernel qualification or claim that all Python paths have this defect.

## Implemented follow-up

The three reproduced public Subgraph-helper defects are repaired in
`3bd84bf9`; dead private centrality traversal skeletons are retired in `e4bc6104`.
See the [closeout and compatibility contract](legacy-path-helper-closeout-2026-12-03.md).
The probes above remain historical before-fix evidence.

## Original next bounded work within the same open rows

Bring legacy weight collection onto captured source reads, and finish checked
source/error behavior for these compatibility helpers. Cover retained reads after
owner updates/removals and preserved numeric/parallel-edge contracts. Keep public
names and explicitly review the infallible-return compatibility boundary rather
than silently changing signatures or advertising blanket conformance. Broader
secondary-index/history/view and direction/weight-domain coverage remain under
02.2 / 03.2; this note adds concrete evidence to their existing remainder.
