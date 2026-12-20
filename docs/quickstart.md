# Quickstart Guide

Build a small dependency graph, inspect unfinished work, and save the graph so
you can reopen it later. The Python blocks below are meant to be run in order.

## Installation

This example uses the **0.6 API**. Follow the [installation guide](install.md)
to choose a matching package or build the reviewed checkout. Installing
`groggy` without a version selects a published package, not an unpublished
candidate.

## Your First Graph

In this graph, an arrow points from a task to the task that depends on it.
`add_node()` returns an ID you can use in links and lookups. Here `name` and
`done` are ordinary node attributes.

```python
import groggy as gr

graph = gr.Graph(directed=True)
draft = graph.add_node(name="Draft", done=False)
review = graph.add_node(name="Review", done=False)
ship = graph.add_node(name="Ship", done=False)

graph.add_edge(draft, review)
graph.add_edge(review, ship)

assert graph.node_count() == 3
assert graph.edge_count() == 2
```

## Inspect the Graph

The working graph exposes nodes and edges through `graph.nodes` and
`graph.edges`. To inspect their attributes as tables:

```python
print(graph.nodes.table())
print(graph.edges.table())
```

The node table includes `node_id`; the edge table includes `source` and
`target`. Use those identifiers rather than display order to match rows to
graph entities.

## Query the Graph

Capture a view before a change, then compare the same filter on that capture
and on the current graph:

```python
before = graph.query()
unfinished_before = before.filter_nodes("done == false")

graph.set_node_attr(draft, "done", True)

now = graph.query()
unfinished_now = now.filter_nodes("done == false")
assert unfinished_before.node_count() == 3
assert unfinished_now.node_count() == 2
assert before.node_attr(draft, "done") is False
assert now.node_attr(draft, "done") is True

print(unfinished_now.nodes_table())
```

The ordinary write was accepted immediately. The old query and its selection
still read the earlier capture. Make a fresh query when you want current
values, and keep a capture when you want reproducible inputs. See
[views and ownership](concepts/views-and-ownership.md) for how explicit
writeback differs from reading a selection.

## Save and Load

A retained archive saves the graph and its retained history. This example uses
a temporary directory so you can run it more than once without overwriting a
file. In an application, choose a new path you want to keep.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "workflow.gga"
    graph.save_archive(path)
    restored = gr.Graph.load_archive(path)

    assert restored.is_directed
    assert restored.edge_count() == 2
    assert restored.get_node_attr(draft, "done") is True
```

An in-memory `Graph` is not automatically saved on each edit. Use
[DurableGraph](api/durable-storage.md) if you need supported writes recorded
in a journal as they are accepted. Export a table instead if you only need
to exchange rows with another tool.

## Next Steps

- [Graph core](guide/graph-core.md) for creating graphs, updating properties, and inspecting IDs.
- [Graph algorithms](guide/algorithms.md) and [builder tutorials](builder/index.md) for turning selections into computations.
- [Language atlas](reviews/index.md) for runnable examples spanning the library.
- [Embedded core workflow](api/core-release-workflow.md) for a larger example with history and recovery.
