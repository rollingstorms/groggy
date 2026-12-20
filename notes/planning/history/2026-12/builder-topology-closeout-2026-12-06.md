# Builder topology and explicit results — 2026-12-06

This slice completes **four of the nine explicit facade guards/fallbacks**
inventoried after the edge facade work, plus a reproduced message-result bug.
Existing master scope remains **218 checked / 50 open / 268 total**: the broader
frontend/publication/alternate-plan rows still contain unfinished work.

## Completed components

- [x] Numeric `mask | mask`: native maximum, owned handles, selected node/edge
  scope, AND/NOT composition and wrong-kind atomic rollback. Commit 8caf22c2.
- [x] Neighbor-ID lists: canonical selected CSR, actual sparse IDs, direction,
  parallel/self occurrences and explicit unique mode. Commit 9d0d465d.
- [x] Component-label values: existing BFS/Tarjan, selected instances, isolates
  and labels ordered by smallest member ID. Commit ef6d5253.
- [x] Multi-source paths: numeric source masks, nearest reachable-source BFS or
  Dijkstra with edge maps, selected parallel weights, exact hop counts, f64
  weighted distances and explicit absent unreachable rows. Commit 7e3d8fb6.
- [x] Fix the reproduced optimized `core.load_edge_attr` lowering spelling.
- [x] Reject these standalone operations inside message-pass blocks before
  recording escaped stages. Commit 5b68a7d1.
- [x] Explicit message `apply(value)` markers: retain imported producers and IDs,
  honor last explicit result despite later expressions, preserve exact typed
  values, reject foreign handles/malformed arity. Commit cf674cde.
- [x] Exact final-wheel maintained suite: **4,764 passed**, one skip, 23 established
  warnings; **322 executable documentation examples**.
- [x] Final native/Clippy/serial combined receipt: **1,797 passed**, ten doctests,
  53 established ignored cases; **502 production / 62 packaged-file** comparisons.
- [x] Final platform matrix: **21 required jobs / 19 wheels / 502 production sources**; verified receipt, publication skipped.

## Implementation and review context

Final production source is **3baaa08e** (direct native result retention after
the initial cf674cde marker implementation). Rust owns topology, values, error handling,
output publication and algorithms; FFI is unchanged. Python records/translates
handles and explicit result markers. No Python per-row graph computation,
temporary writable graph, implicit index cache or run history is introduced.

- [Mask union](builder-mask-union-2026-12-06.md), 22 Python cases.
- [Neighbor IDs](builder-neighbor-ids-2026-12-06.md), three native / 57 Python cases.
- [Component labels](builder-component-labels-2026-12-06.md), two native / 56 Python.
- [Multi-source paths](builder-multi-source-paths-2026-12-06.md), three native /
  47 Python, plus six existing pathfinding unit tests.
- [Explicit message results](builder-message-apply-2026-12-06.md), two native /
  35 Python, plus five existing native block unit tests.
- Four standalone-in-block guard cases; imports, selected scopes, frozen old
  views, ordinary/atomic and transient/persistent behavior, loop aliases and
  one-acceptance durable recovery are exercised within those stated routes.

Initial 7e3d8fb6 artifact qualification separately passed 4,725 Python / 321
examples. Its wheel receipt is retained; it does not qualify later block changes.
The preceding f1b1c132 source passed its own 21-job/19-wheel platform run
47598265646; [that historical closeout](public-builder-edge-facade-2026-12-05.md)
retains the results requested at this slice's start.

## Remaining work in the existing frontend scope

Five entries in the nine-entry facade inventory remain: grouped typed values and
aggregations; mask-selected immutable subgraphs; actual convergence; effective
update strategies; and the explicitly pass-through compilation decorator. Broader
custom/streaming/alternate plans, persistent cache policy and optional run recording
also remain under the existing parents. The inventory is targeted, not a claim
that every other frontend method is certified. No master row closes merely from
these bounded components.

Next concrete frontend work is mask-selected immutable graph values or typed
grouping, using canonical captured inputs and native output domains. Actual
convergence needs a real native criterion/control path; fixed-iteration fallback
is not convergence. Owner workload/service budgets under A15 remain open.

Final exact-source [local receipt](../../../benchmarks/history/2026-12/builder-topology-retention-local-qualification-2026-12-06.json) and
[wheel receipt](../../../benchmarks/history/2026-12/builder-topology-retention-wheel-qualification-2026-12-06.json)
pass. All native gates are freshly rerun for the retention source; no gate reuse
is credited across the Rust body change. Python 3.8 syntax checks pass for all six
changed production files and seven new tests/helper files. Two established FFI
warnings remain; no pre-commit executable/configuration is present.

## Costs and limits

No performance claim follows from functional tests. New owned lists/maps,
selected topology preparation/sorting and explicit message-result markers have
real costs. Matched artifact controls for the established public message-block
path will retain both orders and their raw samples separately. They exclude
fixture/plan setup and do not establish allocation/RSS, service latency or large
graph budgets. Package version remains unreleased; no tag or main merge.

### Final matched message-block controls

[Initial marker controls](../../../benchmarks/history/2026-12/builder-message-performance-2026-12-06.json)
retain cf674cde's roughly 5–20% increases in several cases, with one mixed reverse
result. [Final direct-retention controls](../../../benchmarks/history/2026-12/builder-message-final-performance-2026-12-06.json)
compare pinned f1b1c132 and 3baaa08e wheels in both orders:

| Nodes/edges | Forward old → new ms/call | Reverse old → new ms/call |
| --- | --- | --- |
| 100 | 0.144 → 0.150 | 0.147 → 0.151 |
| 1,000 | 1.159 → 1.166 | 1.149 → 1.262 |
| 10,000 | 12.541 → 12.699 | 12.493 → 12.918 |

Final new/old ratios span **1.006–1.098x**: measured added cost remains, including
the 1,000-node reverse result. Most cases show smaller relative cost than the
initial marker implementation; absolute measurements across the separate rounds
are not a matched initial-versus-retention comparison. No universal regression
bound or production budget is established. Each round retains 84 measured samples
(420 timed calls), two warmups per case, artifact/helper hashes and correctness
checks outside timing. Builds/tests were stopped; the host was otherwise
unisolated. These timings include synchronous execution, transient attachment
and Python profile conversion; fixture and plan setup are excluded.

## Next frontend bridge: code context

These remaining wrappers do not imply their standalone engine features are absent.
Keep the next slice focused on one usable typed workflow, with the existing
source/selection/publication contracts preserved:

| Existing scope | Native capability already present | Concrete frontend work still needed |
| --- | --- | --- |
| Mask-selected subgraph | `typed_values.rs` supports immutable `graph.select_nodes` from explicit IDs; `GraphView.select_nodes` retains internal selected edges. `topology.rs` supports explicit staged capture. | Translate a checked mask against the correct pinned source and expose a graph-typed result that callers can consume/emit. Preserve ordinary snapshot behavior and the documented persistent-atomic domain of staged capture; a sampler array or temporary writable graph is not an equivalent output. |
| Grouped values | `BaseTable.group_by_agg` and stable table grouping/aggregation already exist. | Connect a typed group handle to native grouping, with explicit result domain and key/type/null rules. This slice does not choose one-row-per-group table output versus broadcasting results back to node IDs. |
| Generic convergence | Native loops, carried variables, checked numeric steps and algorithm-specific convergence kernels already exist. | Implement a real criterion/control path for the generic wrapper, with bounded termination and cancellation; its warned fixed-iteration fallback does not implement convergence. |

Relevant sources: [typed graph stages](../../../../src/algorithms/steps/typed_values.rs),
[staged capture](../../../../src/algorithms/steps/topology.rs),
[read authority](../../../../src/algorithms/steps/read_scope.rs),
[table grouping](../../../../src/storage/table/base.rs),
[public graph facade](../../../../python-groggy/python/groggy/builder/traits/graph.py),
[group facade](../../../../python-groggy/python/groggy/builder/traits/attr.py), and
[loop facade](../../../../python-groggy/python/groggy/builder/traits/iter.py).
Global strategy and the pass-through decorator retain their separately inventoried
limits; existing message-block ordering and checked register compilation do not
by themselves make those wrappers implemented. No new master row is added here.

Final-source platform qualification passed all **21 required jobs / 19 wheels**
in [run 47660689753](https://github.com/rollingstorms/groggy/actions/runs/47660689753),
workflow head f089a1b8, production-equivalent to 3baaa08e. The
[verified receipt](../../../benchmarks/history/2026-12/builder-topology-ci-qualification-2026-12-06.json)
checks all 502 production sources and the extracted-source rebuild. Linux Python
3.12 ran the full maintained suite and examples; other wheels ran the defined
ownership/application checks. Publication was skipped; no release or tag was created.
