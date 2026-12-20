# Concepts & Architecture Overview

Groggy is an embedded graph engine: your Python process owns the graph, and the
Rust core stores and operates on it. Use it when you want to work with the same
connected data as topology, property columns, tables, or matrices without
treating every representation as a separate database.

## The Big Ideas

### 1. Structure vs. Signal

**Topology** tells you which nodes and edge instances are present and how they
connect. **Properties** carry values such as a task status, an edge weight, or a
timestamp. Groggy keeps those concerns separate so that looking up neighbors and
working over a whole property column do not have to use the same storage path.
Changing a property need not change topology; rewiring an edge need not recreate
its properties.

### 2. Everything is a View

Think **view by default**, not “every object is a view.” A `Graph` is the
working owner. A default selection captures the topology and values it reads. A
table or matrix is an analytical result, not a live window onto the graph. Some
operations share source storage; others allocate, materialize, or copy data.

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

The edit is accepted by the graph without an extra `commit()` in the default
mode. The earlier view still answers the earlier question. To learn about
explicit writeback, manual mode and historical reads, see
[Views and ownership](views-and-ownership.md).

### 3. Delegation & Transformation

Start with the data and choose the representation that fits the next operation:

| Question | Representation |
| --- | --- |
| Which tasks are connected to this one? | Graph view or subgraph |
| Which records match these values? | Property column or table |
| What are the selected relationships as a numerical operator? | Matrix |
| What was visible before the edit? | A previously captured view or an explicit history query |

The [object map](connected-views.md) shows when those conversions keep a source
and when they produce independent data.

### 4. Columnar Thinking

A bulk operation over a property column avoids repeatedly asking Python to
retrieve individual values. Prefer a supported column or batch operation when
it expresses what you need. Allocation and execution costs still depend on the
operation, the selected scope and the property types.

## Three-Tier Architecture

The Rust core owns topology, properties, history, and computation. PyO3 bindings
translate arguments, results, lifetimes and errors at the Python boundary. The
Python interface presents graph operations and integrations. The
[architecture deep dive](architecture.md) explains what each layer is
responsible for.

## Core Objects

- `Graph` owns the working graph. `DurableGraph` provides an embedded,
  single-writer journal at an explicit persistence boundary.
- `GraphView` captures a read without holding a write owner. A default
  `Subgraph` captures a read and can offer explicit checked writes through its
  associated owner.
- `NodesTable`, `EdgesTable`, and `GraphTable` organize entities into rows for
  analysis. Supported writeback checks source and row identity rather than
  treating the table as a mutable graph.
- Arrays represent values or entity collections; a `GraphMatrix` represents
  numerical data or graph-derived structure with its own row and column
  coordinate rules.

## Next Steps

- [Origins & design](origins.md) explains why topology, values and history are separate.
- [Views and ownership](views-and-ownership.md) distinguishes captures from writes.
- [Graph core](../guide/graph-core.md) starts with graph construction in Python.
- [Capability matrix](../api/capability-matrix.md) records which operations and
  domains are qualified.
