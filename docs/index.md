# Groggy

**An embedded graph engine for Python, built in Rust.**

Use Groggy when the relationships in your data matter as much as the properties:
a workflow with dependencies, a network with changing connections, or an
experiment whose inputs and results you need to revisit. Build a graph inside
your Python process and work with it as a graph, a table, or a matrix.

## A quick taste

A captured view gives you a consistent state to inspect while the graph keeps
changing. This example uses the 0.6 API.

```python
import groggy as gr

graph = gr.Graph(directed=True)
draft = graph.add_node(name="Draft", done=False)
review = graph.add_node(name="Review", done=False)
graph.add_edge(draft, review)

before = graph.read_view()
graph.set_node_attr(draft, "done", True)

assert before.node_attr(draft, "done") is False
assert graph.read_view().node_attr(draft, "done") is True
```

The edit did not require a separate commit, and it did not rewrite the old
view. The [quickstart](quickstart.md) takes the same graph through a query and
an archive round trip.

## What you can do

| If you want to… | Start here |
| --- | --- |
| Install Groggy and build a small graph | [Installation](install.md) and [Quickstart](quickstart.md) |
| Understand which objects read live data and which keep a capture | [Views and ownership](concepts/views-and-ownership.md) |
| Filter, traverse, group or compute over a graph | [User guides](NAVIGATION.md#learn-by-working-with-data) and [Language atlas](reviews/index.md) |
| Save a retained snapshot, or record writes in a recoverable journal | [Persistence](api/topics/storage.md) |
| Look up a method or check its supported cases | [API reference](api/index.md) and [Capability matrix](api/capability-matrix.md) |

## Current support

These docs describe the 0.6.0 release scope. Check [release status](releases/status.md)
before installing: the latest package on PyPI may not match the documentation
you are reading. If you are coming from 0.5.2, start with the
[upgrade guide](releases/upgrade-0.6.0.md).

The [implementation checklist](roadmap/checklist.md) separates complete
components from broader work still open. See the
[maintained benchmarks](benchmarks/index.md) for measured workloads and limits.

## Community & support

Groggy is open source. Browse the [repository](https://github.com/rollingstorms/groggy),
[report an issue](https://github.com/rollingstorms/groggy/issues), or read the
[documentation maintenance guide](contributing/documentation.md).
