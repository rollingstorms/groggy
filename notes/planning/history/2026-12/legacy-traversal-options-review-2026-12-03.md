# Next legacy traversal slice — 2026-12-03

Continuation of existing **01.2 / 02.2 / 03.2 / 09.4b.2 / 19.2 / 28.16**.
No new stable checklist row. Source **135d48c2**; no production changes in this
review. The newly repaired Subgraph helpers and canonical captured/classic kernels
are separate paths from the direct `Graph` / `TraversalEngine` compatibility API.

[Probe source, exact output and source/native pins](../../../benchmarks/history/2026-12/legacy-traversal-options-review-2026-12-03.json).
Only Groggy APIs are used. These probes add evidence, not maintained-test count.

## Implemented follow-up

All four reproduced cases are repaired in the [2026-12-04 closeout](direct-traversal-closeout-2026-12-04.md).
The probes below remain before-fix evidence. Component node predicates also use
one shared column pass; other option consumers retain explicit separate scope.

## Reproduced remainder (historical)

| Existing surface | Reproduction / cause |
| --- | --- |
| Rust `Graph.bfs` with `NodeFilter::NodeSet({0,1})` on a three-node star | Includes node 2. The old inline filter silently accepts unsupported variants, including NodeSet, DegreeRange and HasNeighbor. Only the NodeSet runtime case is credited here. |
| Rust `Graph.bfs` with an edge filter matching no edge | Includes both neighbors. `TraversalOptions.edge_filter` is declared but unused on this route. |
| Rust `Graph.dfs` with `max_nodes=2` on that star | Returns two nodes and both root edges; one edge has an endpoint outside returned nodes. Edges are collected when enqueuing rather than after accepting a node. |
| Python `Graph.bfs(inplace=True)` | Stores traversal ordinals 0, 1, 2 across the star, with adjacency-dependent neighbor order. Correct hop distances are 0, 1, 1. The FFI enumerates nodes instead of using the native result's levels. |

Static inventory also finds `TraversalOptions.target_node` declared but never read
by `traversal.rs`. This is not credited as a runtime reproduction. The Python BFS/
DFS bindings currently supply no node/edge filters or node-count limit; the first
three reproduced option gaps are native public compatibility cases. The fourth
is directly Python-visible. Default unfiltered traversal and captured helper
qualification should not be described as full option certification.

## Next implementation target

1. Route supported node/edge predicates through the shared native predicate
   semantics. Remove the silent accept-all fallback. Define eligibility/limits
   consistently with the captured selection contract; preserve ordinary unfiltered
   performance and explicit errors rather than silently ignoring options.
2. Keep result edges closed over accepted result nodes under filters and limits;
   verify zero/one-node budgets, source/target handling, depth and discovery order.
3. Move traversal result-to-attribute interpretation into Rust core and use actual
   BFS hop levels for Python inplace attachment. Keep the FFI as translation and
   publish one checked attribute update, with validation before graph mutation.
4. Add native/Python regressions and immutable-view/rejection compatibility
   coverage, then qualify the final source and document supported domains/costs.

Do not change stable inventory counts from this review. Broader whole-forest
history/raw CSR contracts remain explicit in the [completed helper closeout](legacy-path-helper-closeout-2026-12-03.md).
