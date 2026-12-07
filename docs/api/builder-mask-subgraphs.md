# Mask-selected immutable builder graphs

`builder.graph_ops.subgraph(mask)` produces a graph-valued handle, distinct from
numeric `VarHandle` values and sampler collections. Emit it explicitly to obtain
a native immutable `GraphView` in the execution profile:

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph(directed=True)
graph.add_nodes([{"score": 3}, {"score": 1}, {"score": 4}])
graph.add_edges([(0, 2), (0, 2), (2, 2), (0, 1)])
builder = AlgorithmBuilder("selected graph")
mask = builder.attr.load("score") > 2
builder.graph_ops.subgraph(mask).emit("chosen")
head = graph.current_state_id
_, profile = graph.apply(builder.build(atomic=True), persist=False, return_profile=True)
chosen = profile["outputs"]["chosen"]
assert chosen.node_ids == [0, 2]
assert chosen.edge_ids == [0, 1, 2]
assert graph.current_state_id == head

graph.set_node_attr(0, "score", -1)
assert chosen.node_attr(0, "score") == 3
assert chosen.nodes_table().source_entity_ids == [0, 2]
```

Masks must be node maps or ordered node columns containing numeric zero/one
values. Missing keys exclude nodes. Every supplied key must belong to the source,
including zero-valued keys; an all-owner mask cannot silently select against a
smaller source. Duplicate column IDs and bool/string/null/nonbinary/nonfinite
values reject. These are the same native mask rules used for multi-source paths.
Mask order does not change graph identity: node and edge IDs retain native stable
order, parallel edges remain separate, and self loops survive if selected.
Only edges already selected in the source can survive; no owner-wide induction.

## Ordinary versus staged capture

The default source is `builder.graph_ops.capture()`: a pin of the invocation
selection at that statement, excluding unpublished changes. Ordinary writes
already published before the statement are visible. In an atomic run pending
writes remain excluded. Frozen invocation views retain their original values.
No effective-time or retained-state reconstruction is implied.

To include pending changes, capture them **explicitly** and pass that source:

```python
builder = AlgorithmBuilder("pending graph")
builder.attr.save("score", builder.init_nodes(7))
accepted = builder.graph_ops.capture()
pending = builder.graph_ops.capture(staged=True)
mask = builder.init_nodes(1)
builder.graph_ops.subgraph(mask, source=accepted).emit("accepted")
builder.graph_ops.subgraph(mask, source=pending).emit("pending")
builder.attr.save("score", builder.init_nodes(9))
_, profile = graph.apply(builder.build(atomic=True), persist=True, return_profile=True)
assert profile["outputs"]["accepted"].node_attr(0, "score") == -1
assert profile["outputs"]["pending"].node_attr(0, "score") == 7
assert graph.get_node_attr(0, "score") == 9
```

Staged captures retain the existing persistent-atomic execution requirement; they
do not enable unsupported transient topology writes. All captures and graph
outputs are immutable read values, with no implicit property attachment, branch,
checkpoint, cache, or retained run record. Explicit property writes publish using
the ordinary coordinator. Returned graphs survive later owner changes/closure.

These standalone stages can compose inside ordinary native loops and durable
pipelines. They reject inside per-node message blocks before recording stages.
Plans containing captures/emissions retain statement order in both Python build
modes; the numeric IR optimizer does not yet model graph-valued liveness/capture
effects. A graph handle supports explicit selection sources and `emit`, not
numeric arithmetic or an implicit switch of the pipeline's working selection.
Raw native equivalents are `graph.capture`, `graph.select_mask` with `source`,
`mask`, `output`, and `graph.emit` with `source`, `name`.
