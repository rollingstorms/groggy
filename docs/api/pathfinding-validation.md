# Checked traversal and weighted algorithms

Core Graph BFS/DFS require an active starting node. Shortest path and all-path enumeration require active start and end nodes, including the start-equals-end case. Unknown or deactivated IDs raise instead of appearing as phantom traversal results.

For `Graph.shortest_path(..., weight_attribute="weight")`, every active edge in the selected graph is checked before target early exit. Present weights must be integer (including compact integer storage) or floating scalars, finite and nonnegative. Zero is valid. A missing property retains the existing unit-weight default; explicit null, text, bool, NaN, infinity and negatives reject. Deactivated edges are excluded from this check. With no weight attribute, the unit-weight path remains unchanged.

```python
from groggy import Graph

graph = Graph()
a, b = graph.add_node(), graph.add_node()
edge = graph.add_edge(a, b, weight=3)
path = graph.shortest_path(b, a, weight_attribute="weight")
assert list(path.edge_ids) == [edge]
```

The selected path still retains exact edge-instance IDs and f64 total cost in Rust. Parallel edges remain separate facts. Graph-wide weighted validation costs O(E) in addition to the traversal; it is necessary before Dijkstra's early exit when weights have not been certified by a maintained index/schema.

The checked Dijkstra algorithm and weighted ShortestPathMap pipeline step share scalar validation and selection checks. Weighted [closeness](closeness.md) additionally requires strictly positive lengths. Their distance-only endpoint map takes the minimum weight across selected parallel edges and supplies both orientations for an undirected graph. It does not deduplicate the underlying graph or change the direct path API's edge identity. Stale selected nodes/edges reject before computing/writing these checked results. Tiny improvements are compared directly rather than discarded using an absolute machine-epsilon offset; heap ordering/equality agree.

[Dijkstra wrapper](dijkstra.md) nonpersistent output now returns original-ID f64 distance rows and validates one selected source marker; it checks cancellation during traversal and before final output. Dijkstra algorithm persistence now retains f64 property results. A nonfinite distance rejects before any result column write. The pipeline variable map and direct Path cost use f64. This does not change the graph's wider property dtype contract.

## Checked A*

`pathfinding.astar` now uses the same selected-state and weight preflight, including unit defaults, compact integers, zero weights, reverse undirected traversal and minimum parallel-edge costs. It stores zero-based **node path order**, not distances or chosen edge IDs. Each marker attribute must be present on exactly one selected node (the marker's value does not select it). Missing/ambiguous markers reject. An unreachable goal returns an error. Only the selected path's output rows are written; unrelated pre-existing output values are not cleared.

An omitted heuristic is zero. For an explicit heuristic attribute, missing values are zero; present values must be finite nonnegative scalar numbers. The goal estimate must equal zero, and every selected oriented pair must satisfy `h(u) <= w(u,v) + h(v)`. Undirected graphs check both orientations; parallel edges use the minimum weight. This sufficient consistency requirement certifies early goal termination; admissible but inconsistent heuristics are currently rejected. Comparisons use the stored numeric values without an absolute epsilon. Invalid input rejects before result-column writes, including start-equals-goal. Selected-state and weight preflight now run before cache access; marker/heuristic checks may still follow CSR construction.

A* heap equality/order now agree and relaxation preserves tiny cost improvements. Path ties are not promised a canonical selection, and the output remains a node sequence, so callers needing selected edge identity should use the direct shortest-path API. Tests: `tests/astar_validation.rs` and `tests/test_astar_validation.py`.

### A* nonpersistent output and cancellation

A nonpersistent run returns owned `(original_node_id, i64_path_index)` rows in
path order under `profile["outputs"]["pathfinding.astar.path"]`, using the existing
NodeIntegers bridge. `profile["stats"]["astar.path_cost"]` reports the f64 total
cost; `astar.count.path_nodes` reports path size. Persistent runs retain integer
path-index properties, so even a cost above f32 range is valid when its indices
fit i64. Start-equals-goal returns one row and zero cost.

```python
from groggy.pipeline import apply
import groggy.algorithms as algos

result, profile = apply(
    selection,
    algos.pathfinding.astar("start", "goal", weight_attr="length"),
    persist=False, return_profile=True,
)
path_rows = profile["outputs"]["pathfinding.astar.path"]
```

Cancellation is checked before work, during heap traversal and before final
property/output publication, including trivial paths. Finite accumulated costs
and priorities are checked; path-index conversion rejects overflow. Unreachable
paths still raise without returning output rows. No fixed cancellation latency
is promised for every setup/high-degree scan. Existing node-to-CSR lookup may
scan selected IDs for each expansion; no throughput or scale improvement is
claimed. This operation retains the existing bulk mutation boundary and does
not complete state-pinned historical inputs.

`tests/astar_output.rs` compares all 512 three-node edge sets in both graph
directions and every source/goal pair, including zero-weight parallel instances,
against independent Floyd-Warshall costs. It checks actual cache reuse, path
adjacency/order, nonpersistent ownership, unreachable goals, cancelled trivial
paths, stale/open selections, sparse IDs and large f64 costs. Rebuilt Python
checks are in `tests/test_astar_output.py`. These supplement the earlier
heuristic/input tests without claiming external-backend or production-scale
certification.

## Checked node betweenness

`centrality.betweenness` validates selected active entities in both unit and weighted modes. A supplied length property must be finite, numeric and **strictly positive**; missing lengths are one. Zero is rejected because this Brandes implementation requires distances to advance along its predecessor DAG. Positive self-loops cannot be shortest paths and have no contribution. Unit mode ignores unused weight properties.

Paths count distinct edge instances. Equal minimum-length parallel edges contribute separate shortest paths; more expensive parallel edges are excluded. Weighted CSR is built locally and never replaces the shared all-edge topology cache. Unweighted CSR retains parallel instances. Directed raw scores count ordered source/target pairs; undirected raw scores divide by two. Normalized scores divide the ordered-pair accumulation by `(n-1)*(n-2)`, including isolates in `n`.

Weighted distance/tie comparisons use exact computed f64 values, without an absolute tolerance. A positive step that rounds away in f64 rejects, as do nonfinite path counts or nonfinite f64 scores. Failures preserve existing output properties. This is not arbitrary precision shortest-path counting; rational/decimal mathematical ties can differ after floating arithmetic. Validation adds O(E) work, and weighted execution needs local O(E) CSR storage. No speedup is claimed.

Checks include an independent exhaustive simple edge-path enumerator for directed/undirected, normalized/raw, weighted/unit multigraphs with loops and an isolate; cache reuse, tiny lengths, invalid weights, stale selections, rounded-away distances and path-count overflow are covered. See `tests/betweenness_validation.rs` and `tests/test_betweenness_validation.py`.

## Checked Girvan–Newman

`algorithms.community.girvan_newman(...)` exposes the existing Rust algorithm through a thin Python handle factory. It accepts undirected selected graphs and rejects directed input explicitly. All selected IDs and lengths are validated even with zero removal budget or a trivial graph. Weighted lengths are strictly positive finite numeric scalars, including compact integers, with missing values one. Unit mode ignores unused weight properties. Numerical limits match checked Brandes: exact computed f64 ties, advancing distances, finite path counts/dependencies; invalid input leaves previous output properties intact.

The local CSR stores edge-instance indices in both orientations. Equal-cost parallel edges contribute distinct shortest paths. Each iteration removes only one edge instance, recalculates scores, and permits more expensive surviving parallels to become shortest paths. Equal removal scores choose the lowest edge ID. Self-loops do not connect components or participate in removals/shortest paths; they remain in original-graph modularity, contributing twice to degree. The source graph's edges and shared topology cache are unchanged.

`num_levels` is a maximum number of individual non-loop edge removals. Zero returns initial components. The initial partition and every visited partition **after** removal are scored, including after the final permitted removal. Scoring always uses all original selected edge instances and degrees, rather than the progressively cut graph. Modularity is unweighted; supplied lengths do not mean connection strength. Equal computed partition scores retain the earlier partition. Community labels are assigned by component traversal in sorted node-ID order.

The default modularity stopping threshold is 0.0001. An explicit threshold must be finite and nonnegative; execution stops when the visited score falls below the best by more than that amount. Negative level budgets reject before unsigned conversion. The result is the best visited partition under this stopping rule, not a global modularity optimum or an exported dendrogram. Empty graphs, one-node graphs, isolates and disconnected selections are valid. Cancellation is checked before work and within shortest-path processing.

```python
from groggy import Graph
import groggy.algorithms as algos

graph = Graph()
nodes = [graph.add_node() for _ in range(6)]
for u, v in [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)]:
    graph.add_edge(nodes[u], nodes[v])
graph.induced_subgraph(nodes).apply(
    algos.community.girvan_newman(num_levels=1)
)
assert graph.get_node_attr(nodes[0], "community") != graph.get_node_attr(nodes[3], "community")
```

The edge-instance CSR and work buffers use O(V+E) additional memory. Recomputing all-source betweenness after each removal is expensive; this remains a small-graph algorithm and no throughput improvement is claimed. Tests include an independent exhaustive edge-path score reference before/after removals, parallel bridges, original-graph modularity, reversed stored orientations, loops, isolates, empty/singleton graphs, invalid input, numerical failures and cancellation. See `src/algorithms/community/girvan_newman_paths.rs`, `tests/girvan_newman_validation.rs` and `tests/test_girvan_newman_validation.py`.

## Public Rust path helpers

`groggy::algorithms::pathfinding::utils` offers checked convenience functions:

| Function | Contract |
| --- | --- |
| `try_bfs_layers(&subgraph, source)` | Captured hop distances; invalid source or stale live selection returns `GraphError`. |
| `try_dijkstra(&subgraph, source, callback)` | Captures topology before calling the callback, checks all selected adjacency weights (including unreachable components), and rejects negative/nonfinite weights and distance overflow. |
| `try_collect_edge_weights(&subgraph, &attribute)` | Captured scalar weights, missing-as-one, minimum parallel weights and both orientations for undirected selections; invalid values return `GraphError`. |

Frozen Subgraphs retain their captured topology and values after owner changes or
deactivation. Live selections capture their current state and reject stale members.
These helpers publish no mutation. Callback weights remain caller-supplied values;
the helper pins topology, not state read by arbitrary callback code. The callback
runs once per selected adjacency occurrence before shortest-path traversal. Caller
mutations performed inside the callback are not rolled back if a later weight
validation fails.

Existing `bfs_layers`, `dijkstra` and `collect_edge_weights` retain their map return
types. The traversal helpers return an empty map on failure instead of partial or
phantom results; use the checked functions when failure must be distinguishable.
The compatibility collector keeps its stored-orientation and omit-absent/nonnumeric
behavior, now reads captured values and decodes compact integers. Parallel pairs
resolve deterministically to the greatest edge ID; use the checked collector for
minimum-weight Dijkstra semantics. The compatibility collector itself does not
validate negative/nonfinite numeric values.

Preparing a helper call validates/captures its selection and prepares the required
algorithm input. Repeated analysis should retain `view.algorithm_input()` explicitly
to reuse prepared topology. Raw CSR buffer utilities have separate caller-supplied
index/buffer/weight preconditions and are not covered by this checked Subgraph API.

## Direct traversal options and inplace results

Direct Graph/TraversalEngine BFS and DFS now share native predicate semantics for
node/edge filters. Start and target must be active and satisfy the node filter.
Node budgets count accepted results (zero returns empty); a supplied target stops
when accepted. Depth limits constrain discovery. Results contain only accepted
nodes and discovery-tree edges, ordered by ascending neighbor and edge IDs.
Python `Graph.bfs(inplace=True)` attaches true hop distances; DFS attaches native
discovery ordinals, after metadata/range validation and through one bulk setter.
Earlier immutable views remain unchanged.

Filtering may scan active columns/edges before traversal; unfiltered traversal
keeps its adjacency snapshot fast path. Sorting rows adds deterministic-order
cost. Other option consumers retain separate certification requirements.
[Implementation and boundaries](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/direct-traversal-closeout-2026-12-04.md).

## Remaining audit

These fixes do not complete all graph algorithms. Girvan–Newman has an explicit supported domain. Bounded Louvain/Leiden multilevel work is documented in [community modularity](community-modularity.md), with remaining limits made explicit. Other repaired algorithms have dedicated API documents; this does not certify every caller or input domain. Public Subgraph convenience helpers now have checked alternatives as described above; raw CSR buffer routines retain caller-supplied preconditions. Broader max-path/heuristic options, filters, cancellation, pinned view ownership, and algorithm-specific directed/weight definitions remain items 21/26/28/30. Algorithm persistence remains the legacy manual-grouping API, not a newly durable mutation boundary.

Tests cover live/dead endpoints, invalid/missing/zero/compact weights, reverse traversal, parallel minima, tiny-cost improvements, output range rejection, and direct distances compared with an independent Floyd-Warshall fixture. Python tests exercise the same public graph entry points. NetworkX was not available in the current test environment; no external graph backend comparison is claimed by this slice.

## Direct Rust component options

`Graph::connected_components` and `TraversalEngine::connected_components_for_nodes`
return complete weak components: stored edge orientation does not split membership.
Use the captured `GraphView::connected_components(ComponentMode::Strong)` API when
strong connectivity is required. The direct wrappers share the existing native
component labeling kernel with captured reads.

Node predicates run once over the selected active node column; edge predicates run
once over the active edge column with the canonical query semantics. Only accepted
edges with both endpoints in the filtered node selection contribute connectivity
or appear in results. Parallel edge IDs and self-loops remain distinct facts;
excluding all edges leaves isolated selected nodes. Explicit selections must have
active, unique IDs. Roots are the smallest member IDs; nodes and edges are sorted,
and components sort by descending size, then root ID.

Supplied `max_depth`, `max_nodes` or `target_node` reject, even on an empty graph.
Those controls define bounded traversals, not a complete component partition.
Preparation and labeling use O(V+E) memory, with sorting costs for deterministic
result identity. All calls are read-only. Tests: `tests/direct_component_options.rs`.

## Direct Rust shortest-path options

`PathFindingOptions.max_path_length` is an inclusive bound on the number of edge
instances, not nodes or total weight. The result minimizes cost among paths within
that bound. Zero allows only the trivial start-equals-end path; an unreachable or
over-budget goal returns `None`. Source/target and whole-active-graph weight
validation still run before trivial results. Any supplied `heuristic` rejects;
use checked A* for heuristic search.

A binding hop limit uses exact-hop relaxation layers, keeping a costlier short
prefix when a cheaper long prefix cannot reach the goal within budget. Equal-cost
end results retain the shortest hop count; equal-cost paths with the same length
have no canonical tie promise. Original edge-instance IDs, f64 costs, reverse
undirected traversal, compact numeric weights, missing-as-one and removed-edge
exclusion are preserved. A limit of V-1 or greater uses ordinary Dijkstra because
nonnegative shortest paths have a simple representative. Extremely large limits
do not allocate by the supplied integer.

For a binding limit L, worst-case work is O(L*E) and predecessor storage O(L*V),
in addition to selected-weight validation and adjacency preparation. This is a
finite hop constraint, not a latency or memory-budget promise. Explored distance
overflow rejects instead of returning an infinite path, in both bounded and
ordinary Dijkstra. Reads publish no mutation. Independent exhaustive simple-path
checks: `tests/direct_path_options.rs`.

Python exposes the same bound as the keyword-only
`Graph.shortest_path(source, target, weight_attribute=None, *, max_path_length=None)`
argument (existing compatibility arguments retain their positions). The result is
an immutable path subgraph, or `None`; the Rust `Path` additionally retains ordered
nodes/edges and total cost. Supplying a negative Python bound rejects during type
translation. Captured path values remain readable after owner mutation.

## Python shortest-path node output

The default remains a read-only immutable Subgraph (or `None`). Explicit
`inplace=True` now publishes one bulk node column on the selected path. This
repairs the historical no-op arguments; existing positional arguments retain
their positions.

```python
path = graph.shortest_path(source, target, "cost", inplace=True)
# Selected nodes carry integer path_order: 0, 1, 2, ... from source.

weighted = graph.shortest_path(
    source, target, "cost", inplace=True,
    inplace_output="cumulative_weight", attr_name="cost_from_source",
)
```

`inplace_output="order"` is the default, with default property `path_order`.
`"cumulative_weight"` writes f64 values starting at 0.0, with default property
`path_cumulative_weight`. Both describe the same minimum-cost route for the
supplied weight attribute and optional hop bound. For edge weights 2, 5 and 1,
cumulative node values are 0, 2, 7 and 8. Exact selected parallel-edge instances
are used. Missing weights count as one; without a weight attribute every edge
counts as one. Unknown output modes reject before computation, even on a read.
Valid output modes have no attachment effect unless inplace is true.

Output preparation uses the native selected path and weights under one graph
borrow. One existing bulk setter publishes the complete column under the owner's
publication mode. A zero-edge path writes zero on its sole node; no reachable
path writes nothing. Unselected nodes and older values on them stay unchanged.
Rejected search/output preparation publishes nothing. The returned Subgraph
captures the post-write state, while earlier views remain immutable. Later
property/weight changes do not alter returned values.

Rust `Graph::shortest_path_with_node_values` returns owned ordered path and scalar
rows without publishing. Python's Subgraph contains membership and properties;
its node-ID iteration is not path order. Read the stored order values when order
matters. Native output preparation adds O(P) work/storage for P path nodes;
cumulative mode also reads P-1 selected weights. This does not add an all-source
or production-scale distance guarantee. Tests: `tests/direct_path_node_values.rs`
and `tests/test_direct_path_node_values.py`.

## Direct Rust simple-path enumeration

`Graph::all_paths(start, end, max_length)` uses an inclusive **edge-count** bound,
matching `Path.metadata.length` and the shortest-path hop option. Earlier code
counted nodes before accepting the target, incorrectly excluding paths exactly at
the limit and the zero-edge start-equals-end path. This is a boundary correction.

The implementation captures adjacency once and uses heap DFS frames instead of
native recursion. Each returned path is node-simple, retains exact parallel-edge
IDs and follows the graph's directed/undirected policy. `total_weight` is the
unit-weight edge count; this API does not accept a weight property. A large bound
is capped at V-1, and unknown/deactivated endpoints still reject before work.

The number of simple paths can be exponential. Heap traversal avoids call-stack
failure on long chains, but collecting every result is not a bounded-memory or
large-graph throughput guarantee. Tests compare all returned edge sequences with
an independent recursive enumerator on tiny multigraphs and check a 10,000-node
single chain (`tests/direct_all_paths.rs`).

## Python neighbor ID arrays

`Graph.neighbors` translates an entire `BaseArray` or integer `NumArray` before
calling the native bulk reader. Each row must be an integer ID in the platform's
nonnegative ID range. Compact integers and int32/int64 numeric arrays are valid;
nulls, booleans, text and floating arrays reject. Invalid rows no longer disappear
silently, and negative integers no longer wrap to huge unsigned IDs. Unknown or
deactivated IDs still reject through the native active-state authority. Scalar
IDs retain the list result; collections retain the two-column neighbor table.
This is array-input conformance, not certification of every legacy ID adapter.

## Python traversal budgets and targets

`Graph.bfs` and `Graph.dfs` accept keyword-only `max_nodes` and `target`, in addition
to the existing depth and inplace arguments. They delegate to the same native
accepted-node budgets and target preflight. A zero budget returns an empty
selection; an empty inplace result publishes no change. Nonempty inplace results
write one bulk column using native hop distances (BFS) or discovery order (DFS).
Earlier captured values remain unchanged. Targets stop on acceptance and must be
active even if the node budget prevents reaching them.

The historical `Graph.neighborhood(max_nodes=...)` parameter did not enforce a
cap. Explicit caps now raise `NotImplementedError`; omitted caps retain the
existing complete neighborhood behavior. Use bounded BFS/DFS for a discovery tree,
or the uncapped neighborhood API for its existing neighborhood result. This guard
does not implement a neighborhood truncation policy. Tests:
`tests/test_direct_traversal_limits.py`.
