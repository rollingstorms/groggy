# Captured legacy path helpers — 2026-12-03

Finite implementation within existing **01.2 / 02.2 / 03.2 / 28.16 / AR7.11**.
No new stable checklist row or broader parent closeout.

## Completed component checklist

- [x] Pin Subgraph source/topology before traversal and weight reads.
- [x] Add fallible helpers and preserve existing compatibility signatures.
- [x] Decode compact integers through the shared numeric reader without cloning payloads.
- [x] Validate invalid sources, stale selections, callback weights and distance overflow.
- [x] Retire unused private centrality traversal skeletons.
- [x] Add exhaustive small-graph and retained-source regressions.
- [x] Record final-source native, packaged Python and executable-example qualification.
- [x] Record final-source platform qualification.
- [x] Record bounded public-helper preparation costs.

## Finished implementation

- `3bd84bf9`: `try_bfs_layers`, `try_dijkstra` and
  `try_collect_edge_weights` share captured GraphView/AlgorithmRead input and
  existing checked BFS/Dijkstra/weight kernels. Frozen inputs retain their source;
  stale live selections reject. No helper publishes a mutation.
- Callback Dijkstra validates every selected adjacency occurrence, including
  unreachable components, before traversal. Negative/nonfinite costs and accumulated
  distance overflow reject without partial output. The callback may mutate the
  owner without changing the operation's captured topology; its values remain
  caller-supplied, not implicitly frozen callback state. Callback side effects are
  caller-owned and are not rolled back by helper validation.
- Existing helper names and HashMap signatures remain. Traversal failures return
  empty maps; callers needing errors use the `try_` variants. The compatibility
  collector keeps stored orientation and absent/nonnumeric omission, now decodes
  compact integers and deterministically resolves parallel pairs to the greatest
  edge ID. The checked collector instead shares minimum-parallel, unit-missing,
  reverse-undirected and finite/nonnegative Dijkstra rules.
- `135d48c2`: borrow captured property values and use the shared numeric scalar
  decoder instead of cloning values merely to inspect their type.
- `e4bc6104`: retire the private unused `centrality::traversal_utils` module and its
  two dead traversal skeletons. Repository-wide symbol search found no callers or
  tests; the module was not public/re-exported. Working centrality implementations
  and public algorithm names remain. No replacement implementation is introduced.
- Production utility code shrinks by 82 lines; the separate dead module and its
  declarations/comment remove another 119 lines. The old private NodeIndexer now
  exists only in its existing low-level CSR unit tests.

## Regression evidence

`tests/legacy_path_helpers.rs` has eight tests, including every three-node directed
and undirected edge set (1,024 graph cases, three sources each) checked against an
independent Floyd–Warshall computation. It covers loops, parallel weights, zero
costs, disconnected components, sparse IDs, induced selections, captured f64 and
compact integer values, owner mutation/deactivation, invalid sources, stale nodes
and edges, endpoint-incomplete selections, empty input, invalid unreachable weights
and distance overflow. Existing low-level CSR, frozen A*/Dijkstra and captured
algorithm conformance suites also run. Only Groggy graph APIs are used.

Final source **135d48c2** passes **1,758 native tests**, 53 ignored, ten passing
doctests across 246 result rows; strict all-target Clippy, formatting and serial
SIGKILL checkpoint recovery. Its rebuilt wheel passes **4,271 maintained Python
tests**, one skipped, 23 established validation warnings, and **313 executable
examples**. All **500 production sources / 62 packaged Python/stub files** match
pinned source/artifact bytes. No Python production code changed.
[Local receipt](../../../benchmarks/history/2026-12/legacy-path-helper-local-qualification-2026-12-03.json),
[wheel receipt](../../../benchmarks/history/2026-12/legacy-path-helper-wheel-qualification-2026-12-03.json).
[Final platform run 47211021503](https://github.com/rollingstorms/groggy/actions/runs/47211021503)
passed all **21 qualification jobs / 19 wheels / 500 source comparisons** at
identical production bytes (workflow head `6ee3c295`). The [verified receipt](../../../benchmarks/history/2026-12/legacy-path-helper-ci-qualification-2026-12-04.json)
records full maintained Python/docs on Linux 3.12, application/ownership checks on
other wheels and a source rebuild. Publication was skipped.

## Bounded preparation costs

[Release benchmark and every sample](../../../benchmarks/history/2026-12/legacy-path-helper-performance-2026-12-03.json)
uses directed 1k/10k-node chains, two warmups and five samples, with setup and
correctness assertions outside timing. Median milliseconds:

| Nodes / input | BFS helper | Callback Dijkstra | Weight collection | Retained prepared BFS |
| --- | ---: | ---: | ---: | ---: |
| 1,000 live | 0.190 | 0.290 | 0.350 | 0.010 |
| 1,000 frozen | 0.118 | 0.235 | 0.261 | 0.010 |
| 10,000 live | 2.083 | 3.073 | 6.755 | 0.097 |
| 10,000 frozen | 1.386 | 2.410 | 6.149 | 0.087 |

This quantifies the convenience/preparation boundary within the final source.
Retained prepared BFS also avoids map-output conversion, so the difference does
not isolate CSR construction alone. The live owner capture is warm because a
frozen read remains retained. The quiet primary run followed all known local
jobs; an initial run that could overlap receipt/commit work is retained without
credit. The computer is otherwise unisolated. No before/after, cold-capture, RSS,
production-scale or broad regression guarantee is claimed. Repeated analysis can
explicitly retain AlgorithmRead; helpers do not add another persistent cache. Earlier builder platform qualification is
separate: run 47170476940 passed all 21 jobs / 19 wheels / 501 source files before
this native change; it does not qualify this new source.

## Bounded adjacent reader review

`GraphQueryIndex` retains a GraphView and borrowed frozen-value construction;
postings hold selected IDs. Its topology is built from selected captured edges.
`GroupMembershipIndex` retains exact root/nested frozen revisions and explicitly
rejects unresolved membership-only group references. Effective-time and recorded
history public graph entry points prepare explicit retained lineage and source
provenance; they do not reinterpret pool allocation as current membership.
Existing `captured_query_indexes`, `group_membership_index`, `effective_time_index`
and `endpoint_revisions` regressions cover branch switches, owner deletion/drop,
rebuilds and retained sources. This is a bounded review, not every indirect reader.

The low-level public `TemporalIndex::from_history` remains a whole-forest legacy
constructor without an explicit lineage pin. `from_history_at` and public Graph
entry points use explicit lineage. Do not treat whole-forest numeric-state queries
as branch-scoped view reconstruction. Existing source tests distinguish this
provenance boundary. Raw CSR buffer routines also retain caller-supplied index,
buffer and weight preconditions; they are outside the checked Subgraph helpers.

## Remaining priority

Continue existing liveness/adjacency domain certification across remaining legacy
and alternate public callers; native supported child topology is already complete.
Broader public/alternate-plan compatibility, custom/streaming effects and A14.1/A15
remain open. The fixed master stays **218 checked / 50 open / 268 total**, with
41 expanded-release rows and nine deferred. This component completes concrete
work inside existing parents without changing their acceptance criteria.
