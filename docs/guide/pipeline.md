# Pipeline API

A pipeline is a reusable sequence of native algorithms. Use it when the same
analysis has several named outputs, or when a later step uses an earlier result.
A sequence is not necessarily one scan or one publication.

## Three Ways to Run Algorithms

| Form | Use it for |
| --- | --- |
| `selection.apply(handle)` | One algorithm |
| `groggy.apply(selection, [first, second])` | A short one-off sequence |
| `pipe = groggy.pipeline([first, second]); pipe(selection)` | A reusable sequence |

## Basic Example

This pipeline records distances from a marked start node, then ranks the same
selection. Run it on a fresh selection when you want to publish against the
current graph.

```python
import groggy as gr

g = gr.Graph(directed=True)
a, b, c = g.add_nodes([{"is_start": True}, {}, {}])
g.add_edges([(a, b), (b, c)])
original = g.view()
before = g.current_state_id

pipe = gr.pipeline([
    gr.algorithms.pathfinding.bfs(start_attr="is_start", output_attr="distance"),
    gr.algorithms.centrality.pagerank(output_attr="rank"),
])
result = pipe(original, atomic=True)

assert len(pipe) == 2
assert g.current_state_id == before + 1
distances = result.pin_view()
assert [distances.node_attr(node, "distance") for node in (a, b, c)] == [0, 1, 2]
assert distances.node_attr(c, "rank") > distances.node_attr(a, "rank")
assert g.get_node_attr(c, "distance") == 2
assert original.pin_view().node_attr(c, "distance") is None
```

## Publication and failure

Ordinary persistent sequences may publish per algorithm. Use `atomic=True` for
one checked acceptance when every step supports the atomic execution contract.
Unsupported effects reject; a failed atomic run does not publish a prefix.
Even after a successful run, the input selection retains its captured values.
Use the returned selection for results.

`persist=False` requests transient output on supported routes. It is not the
same as atomic staged execution: do not assume later steps see transient
attachments as intermediate graph properties. See
[atomic pipelines](../api/atomic-pipelines.md) for that boundary, and
[durable pipelines](../api/durable-pipelines.md) for supported journal-backed
programs.

## Inspecting Pipelines

`len(pipe)` is the number of steps and `repr(pipe)` gives a summary. Pipeline
objects own their native handles and release them when collected; normal code
does not need a private cleanup API.

## Interop with the Builder DSL

Builders produce algorithm handles for supported custom steps. Use the
[Builder DSL guide](builder.md) for construction examples and the [execution
reference](../api/topics/execution.md) to check which combinations can publish
atomically.

## Further Reading

- [Algorithm catalogue](algorithms.md)
- [Pipeline API reference](../api/pipeline.md)
- [Views and ownership](../concepts/views-and-ownership.md)
