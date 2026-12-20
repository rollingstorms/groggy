# Object relationships and transformations

A Groggy workflow often moves between objects: select connected data, inspect it
as rows, then export selected relationships for numerical work. Follow the shape
of the result, but keep track of its **source**. Converting the same graph in two
ways is useful precisely because the results have different semantics.

For ownership, captured reads and the explicitly live compatibility view, read
[Views and ownership](views-and-ownership.md).

## The Object Transformation Graph

| From | To | What the result means |
| --- | --- | --- |
| Working graph | Captured view | A read of the graph at capture time. The owner remains writable. |
| Captured view | Smaller captured selection | A restriction of that source; edges already excluded do not reappear. |
| Selected graph | Node table or edge table | Rows and properties for analysis. Check source/row identity before any graph writeback. |
| Selected graph | Adjacency matrix | Selected topology in a numerical layout. Check the matrix's entity ordering. |
| Selected graph | Feature matrix | Properties represented numerically. Check the supported types and null rules. |
| Graph table | Independent graph | A new working graph, with IDs assigned on materialization, not recovered source history. |
| Captured graph | Component collection | Groups computed from the selected topology. Inspect the scope of the returned groups before converting again. |

These are representative transitions, not an exhaustive method catalogue. Use
the [topics reference](../api/index.md) for exact contracts.

## Core Transformations

### From Graph

Capture first when you need related results to agree even as you edit the owner.
In this example, filtering and adjacency export operate on a capture taken
before the edit:

```python
import groggy as gr

graph = gr.Graph(directed=True)
draft = graph.add_node(name="Draft", open=True)
review = graph.add_node(name="Review", open=True)
release = graph.add_node(name="Release", open=False)
graph.add_edge(draft, review)
graph.add_edge(review, release)

captured = graph.read_view()
open_tasks = captured.filter_nodes("open == true")
graph.set_node_attr(draft, "open", False)

assert open_tasks.node_ids == [draft, review]
assert open_tasks.node_attr(draft, "open") is True
assert graph.read_view().node_attr(draft, "open") is False

adjacency = open_tasks.adjacency_matrix()
assert adjacency.shape == (2, 2)
```

### From Subgraph

Derive a selection from the current capture to narrow its membership without
reading new owner state. Reading, selecting or analyzing a captured view
does not itself write to the graph. See the [immutable read
examples](../immutable-read-views.md) for filtering, traversal and matrix export.

### From GraphTable

Use `GraphTable.to_graph()` when you want an independent graph from the table
rows. It is not a restore operation: reconstructed IDs and history are not
the original graph's. Pass `directed=True` when directed conversion is intended.
Use an [archive or journal](../api/topics/storage.md) when you need retained
graph state rather than just rows.

### From BaseArray

A column is useful when values, rather than connectivity, drive the next
calculation. Keep the relationship between values and entity IDs in mind when
sorting, filtering or writing results back. See [Columns and arrays](../api/topics/arrays.md).

### From GraphMatrix

An adjacency matrix represents graph relationships in a numerical layout.
A feature matrix instead represents properties of selected entities. Converting
to plain arrays can leave behind source metadata, so keep the entity order when
you will relate a result back to the graph. See [Matrices and numerical
methods](../api/topics/matrices.md).

## Understanding Method Delegation

Two supported methods can share a name and implementation without sharing an
effect. An analysis on a pinned read uses the captured source. An explicit
write requires an owner and may reject stale inputs. To decide whether a chain
does what you intend, follow its return types and read the effect contract of
each step that can publish.

## Next Steps

- [Views and ownership](views-and-ownership.md)
- [Immutable read views](../immutable-read-views.md)
- [Tables and writeback](../api/topics/tables.md)
