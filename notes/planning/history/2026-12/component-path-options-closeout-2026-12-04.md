# Component and path option closeout — 2026-12-04

Continues existing 01.2 / 02.2 / 03.2 / 19.2 / 28.16 / AR1 / AR2 / AR7.11.
No new stable checklist rows or overlapping parent closeout. Final production
source: **33f87541**. The finite direct traversal-option slice is complete within
the contracts below; broader reader/algorithm certification remains open.

## Completed component checklist

- [x] Complete weak components, shared predicates and explicit option rejection.
- [x] Shared native component labels and compact/sparse indexing; duplicate private walk retired.
- [x] Read adapters omit unused profiling; classic metrics and cancellation remain intact.
- [x] Minimum-cost hop-bounded paths, finite distances and explicit heuristic rejection.
- [x] Inclusive edge-limited simple-path enumeration with heap frames.
- [x] Python path bounds and BFS/DFS budgets/targets; empty inplace output is a no-op.
- [x] Complete integer-ID array translation before bulk neighbor reads.
- [x] Combined local qualification and bounded timing controls.
- [x] Final-source platform qualification.

## Implementation and contracts

`66723d94` replaces the separate direct component walk with the existing native
weak-component labeling kernel. Direction no longer splits weak membership based
on iteration order. Node/edge predicates use the shared column executor; output
retains accepted internal edge instances, including parallels and loops. Explicit
node selections validate all active/unique IDs. Roots are minimum member IDs;
components sort by descending size, then root. Component depth/node/target options
reject, including on empty inputs, because a truncated walk is not a partition.
Strong component reads remain available through their existing explicit mode.

`0da45538` removes per-component profiling from read adapters without duplicating
the labeling algorithm. Classic algorithm execution retains its Context, metrics
and cancellation. The existing compact/sparse NodeIndexer is shared; sorted input
also permits duplicate checks without an extra hash set. Immutable, validated
endpoints are reused during result assembly. The old component scratch buffers,
including storage sized by maximum retained edge ID, are retired.

`222d468b` makes `max_path_length` an inclusive edge-count bound on minimum cost.
Exact-hop relaxation preserves costlier short prefixes that can still finish
within the budget. Bounds at least V-1 use ordinary Dijkstra. Zero allows only the
trivial path; unreachable/over-budget goals return None. Whole-active-graph weight
validation remains before trivial results. Supplied reserved heuristics reject;
checked A* is the separate implemented heuristic API. Explored nonfinite distance
sums reject in bounded and ordinary direct shortest-path computation.

`69ef3e79` fixes the same edge-count boundary for `all_paths`, including the
zero-edge path. One adjacency capture and heap DFS frames replace recursion.
Returned paths retain original edge-instance sequences and node simplicity;
unit edge count remains this unweighted API's total_weight.

`7199b5bd` exposes keyword-only Python `max_path_length`; `33f87541` exposes native
BFS/DFS `max_nodes` and `target`. Existing positional calls remain valid. One bulk
column attaches native BFS hop distances or DFS order. Empty inplace results
publish nothing; old captured values remain immutable. Explicit neighborhood
caps now reject rather than silently being ignored; the existing uncapped
neighborhood result remains available.

`1515440c` replaces repeated neighbor-array translation branches with one bulk
read boundary. Every BaseArray row must be an integer ID; int32/int64 NumArrays
use their integer storage directly. Invalid entries no longer disappear, and
negative IDs do not wrap to unsigned IDs. Native active-state validation handles
unknown/inactive IDs. This does not certify every legacy ID adapter.

Public contracts: [checked traversal](../../../../docs/api/pathfinding-validation.md).

## Evidence

The new native suites cover 512 directed/undirected multigraph fixtures for weak
components, reversed input ordering, retained edge IDs, filtered bridges and
nonzero dense/sparse ID spans. Independent simple-path enumeration checks bounded
minimum costs and exact all-path edge sequences on tiny graphs. A 10,000-node
chain checks the iterative depth boundary. A native unit test preserves profiled
metrics, quiet labels and explicit cancellation. Python cases cover bounds,
targets, zero-output publication, typed IDs, errors and immutable path values.

Final source passes **1,778 Rust tests**, 53 established ignored cases, ten
passing doctests across 250 suite result rows; strict all-target Clippy,
root formatting and serial crash recovery. The exact rebuilt wheel passes
**4,299 maintained Python tests**, one skip, 23 established warnings and
**313 executable examples**. All **500 production sources / 62 packaged Python
and stub files** match pinned bytes. Three new Python test files pass black,
isort and Python 3.8 syntax checks. No pre-commit tool/config is installed.

- [Local source and gate receipt](../../../benchmarks/history/2026-12/component-path-options-local-qualification-2026-12-04.json).
- [Wheel/artifact receipt](../../../benchmarks/history/2026-12/component-path-options-wheel-qualification-2026-12-04.json).
- [Every timing sample and input/executable pin](../../../benchmarks/history/2026-12/component-path-options-performance-2026-12-04.json).

[Platform run 47475873450](https://github.com/rollingstorms/groggy/actions/runs/47475873450)
passed **all 21 required jobs / 19 wheel combinations**, the extracted-source
rebuild and all **500 production-source** comparisons at workflow head `52a0b6dc`,
with identical production bytes to `33f87541`.
[Verified CI receipt](../../../benchmarks/history/2026-12/component-path-options-ci-qualification-2026-12-04.json).
Only Linux CPython 3.12 runs the maintained full Python suite and examples; the
other wheel jobs exercise their application/ownership gates. Publication was skipped. Earlier source 4b03b3b5 passed its own complete matrix;
that pass does not qualify this combined source.

## Timing follow-up and costs

The initial correct consolidation cost about 1.65–3.04x baseline in these bounded
controls. Those samples remain in the receipt. Profiling and index preparation
were corrected before closeout. Final native medians span **0.45–1.44x** baseline
across two sweeps with opposite artifact ordering. Ten-thousand-node milliseconds:

| Shape | Forward before → after | Reverse before → after |
| --- | ---: | ---: |
| Chain | 0.900 → 0.913 | 0.810 → 1.052 |
| Star | 0.814 → 0.899 | 0.710 → 1.023 |
| Pairs | 1.004 → 0.838 | 0.775 → 0.833 |
| Isolates | 0.740 → 0.486 | 0.744 → 0.500 |

Only default undirected calls valid on both implementations are compared. Manual
construction and assertions are excluded; complete native calls and owned output
are included. Two warmups and five samples per case, with every sample retained.
This is not a universal speed/no-regression, FFI, RSS or production-scale claim.
Validation, deterministic sorting and private weak CSR preparation have costs.
No new persistent cache is introduced. Native benchmark core bytes match the
combined source; the separately qualified FFI is outside that native timing.

Binding hop constraints can require O(L*E) work and O(L*V) predecessor storage;
all-path result counts can be exponential. Heap frames avoid native call-stack
failure, not output-size growth. TraversalConfig's reserved performance fields
are not an enforced parallelism or memory-budget guarantee. Live-owner calls
retain their creator-thread/GIL requirements.

## Open work in existing parents

At source 33f87541 the Python shortest_path inplace/attr_name arguments were no-ops; source 4d5bffe5 implements them. See [path output closeout](path-output-scalar-closeout-2026-12-05.md).
Owner decision (2026-12-05): inplace output is zero-based path order. Cumulative
weight should be available explicitly, separately from that default: start at
0.0 and accumulate the exact selected edge instances using the requested weight
attribute (missing weights retain the existing unit-weight rule). It describes
the same chosen path, using weights from the same captured state. The implemented keyword is inplace_output="cumulative_weight"; the
existing Rust Path exposes total_weight, while the Python Subgraph return drops
that metadata. The newer closeout qualifies this implementation separately.

Raw pool/history/CSR preconditions, wider reader/ID adapter domains, alternate
frontend/publication compatibility, A14.1/A15 and broader algorithm/scale gates
remain in their existing rows. Legacy traversal Rustdoc claims about parallel execution, memory budgets and
linear-time traversal are corrected in 4d5bffe5; broader release documentation
remains in row 34.2. Do not restart this finite option inventory unless
a new concrete case appears. The recorded path-output decision is implemented;
continue the existing publication/frontend and property/schema/provenance
priorities. Fixed inventory: **218 checked / 50 open / 268 total**, with **41**
expanded-release rows and **nine** deferred rows. This remains an unreleased branch.
