# Groggy

**An embedded graph engine for Python, built in Rust.**

---

## Welcome

Groggy lets you store connected data, query it, and work with it as **graphs,
tables, arrays and matrices**. Start with a few nodes and edges in memory. Add
persistent storage, retained history and analytical workflows as you need them,
in the same Python process.

The Rust core handles graph storage, columnar property operations, transactional
writes, temporal queries, and graph and numerical computation. The Python API
connects these capabilities through immutable views and explicit updates.

!!! info "0.6.0 documentation"
    Groggy 0.6.0 is available on [PyPI](https://pypi.org/project/groggy/0.6.0/).
    This site documents its supported features and compatibility changes. See the
    [release checklist](releases/status.md), [release notes](releases/0.6.0.md)
    and [upgrade guide](releases/upgrade-0.6.0.md).

## Current support

The [capability matrix](api/capability-matrix.md) describes the supported surface
and its limits, including Python and Rust availability, persistence support,
correctness evidence and planned work. Use it alongside the API contracts when
choosing features for an application.

## Find your way

- [Executable language atlas](reviews/index.md): small expressions spanning the library.
- [Views and ownership](concepts/views-and-ownership.md): captures, selections and explicit effects.
- [Reference by topic](api/index.md): classes and detailed behavior contracts.
- [Documentation map](NAVIGATION.md): guides, reference, examples and planning.
- [Release status](releases/status.md) and [0.6.0 notes](releases/0.6.0.md): current qualification and supported scope.
- [Implementation checklist](roadmap/checklist.md) and [benchmarks](benchmarks/index.md): remaining work, maintained measurements and their limits.

## Quick Links

### :material-clock-fast: Get Started in 5 Minutes
Install Groggy and build your first graph
→ [Quickstart](quickstart.md)

### :material-book-open-variant: User Guide
Comprehensive tutorials and examples
→ [User Guide](guide/graph-core.md)

### :material-flowchart: Pipelines
Compose and reuse algorithm sequences
→ [Pipeline Guide](guide/pipeline.md)

### :material-hammer-wrench: Builder DSL
Compose custom pipelines that execute in Rust
→ [Builder Guide](guide/builder.md)

### :material-api: API Reference
Detailed API documentation with theory and examples
→ [API Reference by Topic](api/index.md)

### History and mutation contracts

- [Effective-time graph reconstruction](api/effective-time-reads.md)
- [Property history, null and unsets](api/property-history.md)
- [Owned snapshots and restoration](api/owned-snapshots.md)
- [Branch state reads and manual reset](api/branch-state-reads.md)
- [Atomic property pipelines](api/atomic-pipelines.md)
- [Durable pipelines](api/durable-pipelines.md)
- [Durable computed writeback and topology](api/durable-pipeline-writeback.md)
- [Checked numeric loop plans](api/checked-numeric-loop-plans.md)
- [Explicit history pruning](api/history-retention.md)
- [Durable storage and recovery](api/durable-storage.md)

### :material-lightbulb: Core Concepts
Understand Groggy's architecture and design philosophy
→ [Concepts](concepts/overview.md)

---

## Why Groggy?

### Everything is Connected

At its core, **a graph is a network** - a collection of entities (nodes) and the relationships (edges) between them. But connections carry meaning: interactions, flows, dependencies, influence. When you map those connections, entire hidden structures reveal themselves.

### Graphs + Tables + Arrays + Matrices

Groggy takes this further: every node and edge can have attributes stored in an efficient columnar format. Your "graph" isn't just dots and lines — it's a rich, living dataset where you can:

- **Query** like a database
- **Transform** like pandas
- **Analyze** like NetworkX
- **Compute** like NumPy

### High Performance, Intuitive API

- **Rust core** for memory-safe, high-performance operations
- **Columnar storage** for efficient bulk attribute operations
- **Explicit trait-backed methods** with discoverable signatures and IDE support
- **Retained graph history** and effective-time reconstruction

!!! info "Implementation and release boundaries"
    Groggy uses explicit PyO3 methods backed by Rust traits for discoverable signatures and clearer stack traces. Call cost depends on the operation and ownership/validation work; historical delegation measurements are not a universal current FFI latency guarantee. See [Trait-Backed Delegation](concepts/trait-delegation.md) and the [current capability boundaries](api/capability-matrix.md).

---

## A Quick Taste

```python
# Example: Build → Inspect → Query → Algorithm → Views → Viz
# Goal: demonstrate connected views and common ops in ~20 lines.
# Remember: everything is a graph.

import groggy as gr
import groggy.algorithms as algos

# ───────────────────────────────────────────────
# 1. Build a tiny graph
# ───────────────────────────────────────────────
g = gr.Graph()

# add nodes
alice = g.add_node(name="Alice", age=29)
bob   = g.add_node(name="Bob",   club="Purple", active=True, age=55)
carol = g.add_node(name="Carol", club="Blue",   active=True, age=31)

# add edges
g.add_edge(alice, bob,   weight=5)
g.add_edge(alice, carol, weight=2)
g.add_edge(bob,   carol, weight=1)

# ───────────────────────────────────────────────
# 2. Inspect (Graph → Table)
# ───────────────────────────────────────────────
nodes_tbl = g.nodes.table()
edges_tbl = g.edges.table()

print("Nodes table:")
print(nodes_tbl.head())   # columns: [id, name, age, club, active, ...]
print("\nEdges table:")
print(edges_tbl.head())   # columns: [src, dst, weight, ...]

# ───────────────────────────────────────────────
# 3. Query / Slice → returns Subgraph
# ───────────────────────────────────────────────
purple_nodes  = g.nodes[g.nodes["club"] == "Purple"]
younger_nodes = g.nodes[g.nodes["age"]  <  30]

print(f"\nPurple nodes:  {len(purple_nodes)}")
print(f"Younger nodes: {len(younger_nodes)}")

# ───────────────────────────────────────────────
# 4. Algorithm → Connected Components
# ───────────────────────────────────────────────
g.connected_components(inplace=True, label="component")
num_components = len(g.nodes["component"].unique())
print(f"\nConnected components: {num_components}")

# ───────────────────────────────────────────────
# 5. Pipeline algorithms with g.apply()
# ───────────────────────────────────────────────
g.apply(algos.centrality.pagerank(max_iter=10, output_attr="score"))
print(g.nodes.table().sort_by("score").tail(10))

g.apply(algos.community.lpa(output_attr="label"))

# ───────────────────────────────────────────────
# 6. Views → Array → Matrix
# ───────────────────────────────────────────────
ages = g.nodes["age"]
mean_age = ages.mean()
print(f"\nMean age: {mean_age:.1f}")

L = g.laplacian_matrix()
print(f"Laplacian shape: {L.shape}")

# ───────────────────────────────────────────────
# 7. Viz → view the graph, color by computed attribute
# ───────────────────────────────────────────────
print("\nRendering visualization...")
g.viz.show(node_color="label")
```

---

## Everything is a Graph

Even the Groggy library itself can be thought of as a graph:

- **Nodes** = Object types (Graph, Subgraph, Table, Array, Matrix)
- **Edges** = Methods that transform one type into another

```
Graph → connected_components() → SubgraphArray
SubgraphArray → table() → GraphTable
GraphTable → agg() → AggregationResult
```

This design makes it easy to learn: once you understand the transformation patterns, the entire API becomes intuitive.

---

## Next Steps

!!! tip "New to Groggy?"
    Start with the [Quickstart Guide](quickstart.md) to get up and running in minutes.

!!! info "Want to understand the design?"
    Read the [Concepts & Architecture](concepts/overview.md) to learn how Groggy works under the hood.

!!! example "Ready to build?"
    Jump into the [User Guide](guide/graph-core.md) for comprehensive tutorials.

---

## Community & Support

- **GitHub**: [rollingstorms/groggy](https://github.com/rollingstorms/groggy)
- **Issues**: [Report bugs or request features](https://github.com/rollingstorms/groggy/issues)
- **Discussions**: [Ask questions and share ideas](https://github.com/rollingstorms/groggy/discussions)

---

*Built with performance in mind. Designed for humans.*
