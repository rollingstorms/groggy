# Direct traversal compatibility — 2026-12-04

Completes the four reproduced cases within existing 01.2 / 02.2 / 03.2 / 09.4b.2 /
19.2 / 28.16. No new stable rows or broad parent closeout.

## Completed component checklist

- [x] Shared node/edge predicates for direct BFS/DFS.
- [x] Closed accepted discovery trees under node/depth limits and target stops.
- [x] Native scalar metadata validation and correct Python inplace BFS distances.
- [x] One column-oriented component-node predicate pass with explicit input validation.
- [x] Seven native regressions and six Python parameter cases.
- [x] Final-source local qualification and measured timing receipt.
- [x] Final-source platform qualification.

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

## Allocation follow-up — 4b03b3b5

Matched public controls against qualified source 135d48c2 showed variable BFS
cost increases for the initial correct implementation. [Both serial sweeps and
all samples](../../../benchmarks/history/2026-12/direct-traversal-public-controls-2026-12-04.json) are
retained with opposite artifact ordering; no statistical/universal claim follows.
Review identified redundant BFS discovery tracking and a neighbor-vector allocation
for each nonempty row. The follow-up keeps one BFS set, borrows unfiltered trivial
rows, and copies only eligible pairs for filtered multi-neighbor rows before
sorting. It preserves all source/filter/budget/target/attachment semantics.

Final source **4b03b3b5** passes **1,765 Rust / 4,277 maintained Python / 313 examples**,
strict all-target Clippy, formatting, serial recovery and all **500 source / 62
packaged-file** comparisons. [Final local receipt](../../../benchmarks/history/2026-12/direct-traversal-borrowed-local-qualification-2026-12-04.json)
and [final wheel receipt](../../../benchmarks/history/2026-12/direct-traversal-borrowed-wheel-qualification-2026-12-04.json).
[Final-source platform run 47374861179](https://github.com/rollingstorms/groggy/actions/runs/47374861179)
passed all **21 required jobs / 19 wheels**, the extracted-source rebuild and
all **500 production-source** comparisons at identical production bytes (workflow
head `7c368e9c`). [Verified CI receipt](../../../benchmarks/history/2026-12/direct-traversal-borrowed-ci-qualification-2026-12-04.json).
Publication was skipped; only Linux CPython 3.12 runs the maintained full Python suite. [Final matched controls and every sample](../../../benchmarks/history/2026-12/direct-traversal-borrowed-performance-2026-12-04.json)
compare qualified baseline 135d48c2 with final 4b03b3b5. Two sweeps with opposite
artifact order give public-call median ratios **0.87–1.04x** across 1k/10k directed
chains/stars. Fresh manual owners, process warmups, graph setup/assertions excluded;
public dispatch/traversal/immutable result capture included. No universal speed or
no-regression guarantee. These public preparation boundaries differ from the
separate warm-owner Rust controls. The initial cost increases remain recorded in
the earlier controls; they are not relabeled as final-source timings.

## Initial correct-source qualification (28c97b15)

Initial correct source **28c97b15** passes **1,765 Rust tests**, 53 ignored, ten
passing doctests across 247 suite rows, strict all-target Clippy, formatting and
serial crash recovery. The rebuilt wheel passes **4,277 maintained Python tests**,
one skipped, 23 established warnings, and **313 executable examples**. All 500
production sources and 62 packaged Python/stub files match pinned source/artifact
bytes. New Python tests pass black/isort and Python 3.8 syntax checks.
[Local receipt](../../../benchmarks/history/2026-12/direct-traversal-local-qualification-2026-12-04.json),
[wheel receipt](../../../benchmarks/history/2026-12/direct-traversal-final-wheel-qualification-2026-12-04.json).
[Platform run 47371063923](https://github.com/rollingstorms/groggy/actions/runs/47371063923)
passed all **21 required jobs / 19 wheel combinations**, including the extracted-source
rebuild and all **500 production-source** comparisons at identical production bytes
(workflow head `e854d72f`). [Verified CI receipt](../../../benchmarks/history/2026-12/direct-traversal-ci-qualification-2026-12-04.json).
Only Linux CPython 3.12 runs the maintained full Python suite; other wheel jobs
exercise their application/ownership gates. Manual qualification never publishes a package.

### Initial correct-source bounded direct-call timings

[Benchmark source, executable pin and every sample](../../../benchmarks/history/2026-12/direct-traversal-performance-2026-12-04.json).
Directed chains, two warmups and five samples; median milliseconds:

| Nodes | Node filter | BFS | DFS |
| --- | --- | ---: | ---: |
| 1,000 | none | 0.207 | 0.164 |
| 1,000 | all-ID NodeSet | 0.269 | 0.231 |
| 10,000 | none | 2.460 | 2.029 |
| 10,000 | all-ID NodeSet | 3.508 | 3.161 |

Timings include copying supplied options/NodeSet; setup and assertions are
excluded. Owner capture is warm. The quiet primary run followed all known local
jobs; an initial possibly overlapping run is retained without timing credit.
This is not a before/after or general no-regression claim, and does not certify
high-degree shapes, cold capture, RSS or production-scale budgets.
The earlier path-helper source 135d48c2 passed all 21 platform qualification jobs,
19 wheels and 500 production-source comparisons; publication was skipped. Its
[verified CI receipt](../../../benchmarks/history/2026-12/legacy-path-helper-ci-qualification-2026-12-04.json)
qualifies that earlier source, not this changed traversal implementation.

## Original acceptance plan — completed by the next slice

[Component/path closeout](component-path-options-closeout-2026-12-04.md) completes
the four acceptance boundaries below, with scoped evidence and remaining limits.

Continue 02.2 / 03.2 / 28.16 and their existing conformance parents; no new
stable checklist rows are needed.

1. Exercise direct component results against the existing captured component
   authority (`AlgorithmRead::connected_components`), including reverse directed
   edges, isolates, sparse IDs, parallel edges and self-loops. Compare membership
   and retained edge instances independently of component order. Keep weak and
   strong semantics explicit; forward reachability alone is not a component
   equivalence relation.
2. Finish direct component `edge_filter` handling through the shared native
   predicate executor. Check a filtered bridge, all edges excluded, contradictory
   node/edge predicates and invalid typed predicates. Returned components must
   retain only accepted internal edge instances; owner state stays unchanged.
3. Cover every supplied component depth/node/target option. Implement its defined
   contract or reject it explicitly before traversal; do not silently ignore it
   or return a truncated partition labeled as complete.
4. Then cover direct `PathFindingOptions.max_path_length` and `heuristic`, including
   zero limits, start-equals-end, unreachable endpoints and invalid option input.
   Existing checked A* is a separate implemented API; its evidence does not imply
   that the direct Dijkstra wrapper honors a heuristic string.

These were the acceptance boundaries for the next slice. The linked closeout
records their implemented native contracts, focused tests and qualification;
broader algorithm/reader domains remain open. The shared native core, thin FFI
and bulk-publication boundaries are preserved.
