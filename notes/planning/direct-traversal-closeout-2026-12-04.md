# Direct traversal compatibility — 2026-12-04

Completes the four reproduced cases within existing 01.2 / 02.2 / 03.2 / 09.4b.2 /
19.2 / 28.16. No new stable rows or broad parent closeout.

## Completed component checklist

- [x] Shared node/edge predicates for direct BFS/DFS.
- [x] Closed accepted discovery trees under node/depth limits and target stops.
- [x] Native scalar metadata validation and correct Python inplace BFS distances.
- [x] One column-oriented component-node predicate pass with explicit input validation.
- [x] Seven native regressions and six Python parameter cases.
- [ ] Final-source local qualification and measured timing receipt.
- [ ] Final-source platform qualification.

## Implemented at e8406397

- BFS and DFS share native discovery logic. Optional filters use the shared
  columnar predicate executor, including node sets, degree/neighbor and boolean
  predicates; unsupported predicates no longer silently match everything.
- Active source/target must satisfy the node predicate. Zero node budget returns
  an empty result after validation. Target stops when accepted; an unreachable
  eligible target leaves the complete reachable result. Depth limits constrain
  discovery depth. Neighbors sort by node ID, then edge ID.
- Returned edges form the accepted discovery tree. Queued-but-unaccepted nodes
  and their edges do not leak through node limits/early termination. Metadata
  reports accepted nodes only, with BFS hop levels or DFS discovery ordinals.
- Native `TraversalResult::attribute_values` validates required metadata and i64
  range before bulk attachment. Python BFS now attaches hop distances; DFS uses
  native discovery order. FFI only translates the result into the existing bulk
  setter. Old captured views retain their previous values.

Seven native tests include all 1,024 directed/undirected three-node graph shapes,
parallel edges, loops, sparse IDs, source/depth variations and captured-reference
parity. Six Python parameter cases cover both directions, both traversals,
nonmutation, invalid input and immutable previous values.

The component follow-up `28c97b15` applies node predicates once to the selected
active node column, avoiding repeated incidence construction for degree/neighbor
predicates. Explicit component-node lists reject inactive/duplicate IDs.

## Costs and limits

Unfiltered traversals retain the shared owner adjacency snapshot and avoid a full
property scan. Supplied filters validate selected active columns/edges once before
traversal; this can cost O(V+E), independently of the reachable prefix. Sorting
adjacency rows provides deterministic order. Frontier/result memory is O(V+E).
No acceleration or general no-regression claim is made. No new persistent cache.

This slice does not certify every `TraversalOptions` consumer. In particular,
connected-component edge-filter/limit semantics, pathfinding heuristic/max-length
options, lower-level raw-buffer/history APIs and broader domain/scale gates remain
in their existing parent scope. Python native ownership still requires the creator
thread for these live-owner calls; this is not a new GIL-release guarantee.

## Qualification

Final native source **28c97b15** passes **1,765 Rust tests**, 53 ignored, ten
passing doctests across 247 suite rows, strict all-target Clippy, formatting and
serial crash recovery. The rebuilt wheel passes **4,277 maintained Python tests**,
one skipped, 23 established warnings, and **313 executable examples**. All 500
production sources and 62 packaged Python/stub files match pinned source/artifact
bytes. New Python tests pass black/isort and Python 3.8 syntax checks.
[Local receipt](../benchmarks/direct-traversal-local-qualification-2026-12-04.json),
[wheel receipt](../benchmarks/direct-traversal-final-wheel-qualification-2026-12-04.json).
Final platform evidence and bounded direct-call timings follow separately.
The earlier path-helper source 135d48c2 passed all 21 platform qualification jobs,
19 wheels and 500 production-source comparisons; publication was skipped. Its
[verified CI receipt](../benchmarks/legacy-path-helper-ci-qualification-2026-12-04.json)
qualifies that earlier source, not this changed traversal implementation.
