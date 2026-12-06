# Builder component labels

`builder.graph_ops.connected_components()` computes a node map of i64 labels
through the existing canonical BFS/Tarjan component kernels. It operates on the
selected nodes and exact selected edge instances, including isolated nodes.
Labels begin at zero, ordered by each component's smallest actual node ID.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph(directed=True)
graph.add_nodes(4)
graph.add_edges([(0, 1), (1, 0), (1, 2)])
builder = AlgorithmBuilder("component labels")
builder.attr.save("weak", builder.graph_ops.connected_components(mode="weak"))
builder.attr.save("strong", builder.graph_ops.connected_components(mode="strong"))
graph.view().apply(builder.build(atomic=True), persist=True)
assert [graph.get_node_attr(n, "weak") for n in range(4)] == [0, 0, 0, 1]
assert [graph.get_node_attr(n, "strong") for n in range(4)] == [0, 0, 1, 2]
```

The default `mode="undirected"` and explicit `"weak"` both ignore orientation.
`"strong"` follows directed reachability; all modes agree on undirected graphs.
The ordering agrees with immutable component views, including strong components
whose Tarjan discovery order differs. Labels are local to this computation:
changing the selection/topology can renumber them; they are not persistent IDs.

This is a read producing owned values. Saving is explicit and shares existing
attachment clocks, transient/persistent behavior, atomic publication and durable
recovery. Empty graphs produce empty maps and no save mutation. Cancellation or
validation errors preserve any previous output. The fewer-than-u32::MAX-node
bound matches the canonical component kernels.

Legacy/IR, optimized/unoptimized and ordinary nested-loop routes are covered;
these stages use sealed native read authority. The register compiler can retain
the ordinary loop route. No Python or FFI graph algorithm, graph clone, implicit
cache, history entry or per-node language crossing is introduced. Selected CSR
construction, neighbor sorting and owned labels remain real work; no production
latency, allocation or scale guarantee is claimed.

These standalone stages reject inside message-pass blocks before recording a
step. Compute their values outside the block; no per-node block implementation
is claimed.
