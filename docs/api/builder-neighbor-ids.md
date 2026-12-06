# Builder neighbor-ID lists

`builder.graph_ops.neighbors(nodes)` produces a node map of integer lists. Input
node-map/column keys select result rows; their values are ignored. Lists contain
actual neighbor IDs from the current selected graph, sorted in ascending order.
They preserve parallel-edge occurrences and include a self loop once per edge.
`unique=True` explicitly deduplicates each list.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph(directed=True)
graph.add_nodes(5)
graph.add_edges([(0, 2), (0, 2), (2, 2), (4, 0)])
builder = AlgorithmBuilder("neighbor IDs")
nodes = builder.init_nodes(None)
builder.attr.save("outgoing", builder.graph_ops.neighbors(nodes))
builder.attr.save("incoming", builder.graph_ops.neighbors(nodes, direction="in"))
builder.attr.save("distinct", builder.graph_ops.neighbors(nodes, unique=True))
graph.view().apply(builder.build(atomic=True), persist=True)
assert graph.get_node_attr(0, "outgoing") == [2, 2]
assert graph.get_node_attr(0, "incoming") == [4]
assert graph.get_node_attr(0, "distinct") == [2]
assert graph.get_node_attr(2, "outgoing") == [2]
assert graph.get_node_attr(3, "outgoing") == []
```

Directed graphs default to outgoing traversal; `direction="in"` reverses it,
and `"undirected"` traverses either endpoint. Undirected graphs always traverse
either endpoint. Only selected edge instances participate; the input's keys do
not restrict which selected neighbors may occur in a row. A foreign or inactive
source ID rejects, rather than widening the selection. Empty lists/maps remain
empty. Neighbor IDs must fit the engine's i64 integer-property range.

This operation is a read: explicit saving uses the existing attachment clock,
transient/persistent behavior, atomic coordinator and durable recovery. It does
not publish a graph change by itself. Legacy/IR builders and nested ordinary
loops use the same sealed native read kernel and canonical selected CSR. The
register compiler may retain the ordinary loop route for this operation.
Cancellation or failed validation does not replace the prior output variable.
The operation builds selected topology and owned lists in Rust; it is O(V + E)
plus the existing CSR neighbor sorting and requested result size, not a constant
cost per facade call. No per-row graph computation runs in Python or FFI.

These standalone stages reject inside message-pass blocks before recording a
step. Compute their values outside the block; no per-node block implementation
is claimed.
