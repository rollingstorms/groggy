# Builder nearest-source distances

`builder.graph_ops.shortest_paths(sources, weights=None)` computes the shortest
distance from any source selected by a numeric 0/1 node map or column. Keys must
belong to the current selection. Missing keys are not sources. Boolean, null,
nonfinite and non-binary mask values reject.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph(directed=True)
graph.add_nodes(5)
graph.add_edges([(0, 1), (1, 2), (3, 2)])
builder = AlgorithmBuilder("nearest source")
ids = builder.init_nodes(unique=True)
sources = (ids == 0) | (ids == 3)
builder.attr.save("hops", builder.graph_ops.shortest_paths(sources))
weights = builder.graph().edges(0.5)
builder.attr.save("weighted", builder.graph_ops.shortest_paths(sources, weights))
graph.view().apply(builder.build(atomic=True), persist=True)
assert [graph.get_node_attr(n, "hops") for n in range(5)] == [0, 1, 1, 0, None]
assert [graph.get_node_attr(n, "weighted") for n in range(5)] == [0., 0.5, 0.5, 0., None]
```

Without weights, the shared native BFS kernel returns i64 hop counts. With an
edge map, the shared Dijkstra kernel returns f64 distances; weights must be finite
nonnegative integers/floats. Missing selected edge weights default to one, matching
the native attribute-weight path convention. An attribute loader may fill missing
properties itself; use `load_edge("weight", default=1.0)` for that convention.
Foreign edge keys reject. Each
parallel edge retains its own weight; traversal follows graph direction, with
both endpoints available in undirected graphs. Zero-cost edges/self loops are
valid. Nonfinite accumulated costs reject. Integer weights enter the established
f64 weighted-distance domain, including its rounding limits.

Results contain reachable nodes only, with each source at zero. Unreachable
nodes and an empty source set produce absent rows, not infinities or fabricated
values. Saving a partial result writes those rows; it does not clear older
properties on absent rows. Use an explicit clear/update when that is intended.
`init_nodes(unique=True)` supplies selected row indices; load an ID/source
property when sources must be identified by noncontiguous actual graph IDs.

Both handles must belong to the same builder. Legacy/IR, optimization settings,
ordinary/atomic execution, nested loops and durable recovery share one native
implementation. Computing results alone publishes nothing; explicit saves use
existing attachment clocks and transient/persistent publication. Cancellation and
validation failures preserve the previous step output; atomic failures discard
earlier staged writes. Python translates handles; FFI contains no path algorithm.
The ordinary loop route remains available when register compilation does not
encode the stage. Topology preparation/sorting and owned distances are real
costs; no production-scale or latency claim follows from these correctness tests.

These standalone stages reject inside message-pass blocks before recording a
step. Compute their values outside the block; no per-node block implementation
is claimed.
