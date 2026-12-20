<div align="left"><img src="img/groggy.svg" alt="groggy logo" width="600"/></div>

# groggy

**An embedded graph engine for Python, built in Rust.**

Groggy lets you store connected data, query it, and work with it as graphs,
tables, or matrices. Start with a few nodes and edges in memory. Add persistent
storage, history, and analytical workflows as you need them, in the same Python
process.

Behind that small API is a graph engine with columnar storage, transactional
writes, temporal queries, and native graph and numerical algorithms.

[Walkthrough & examples](docs/reviews/groggy-language-atlas.ipynb) ·
[API reference](docs/api/index.md) ·
[Documentation](https://rollingstorms.github.io/groggy/) ·
[Release notes](RELEASE_NOTES_0.6.0.md) ·
[Benchmarks](benches/README.md)

## Quickstart

This example uses the 0.6 API. Check the [installation guide](docs/install.md)
for supported Python versions and platform wheels. Once 0.6.0 is available on
PyPI, install it with:

```sh
python -m pip install "groggy==0.6.0"
```

To try an unpublished candidate, build the reviewed checkout instead. A bare
`pip install groggy` installs the latest published version, which may be older
than the API shown here.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import groggy as gr

# Build a small dependency graph.
g = gr.Graph(directed=True)
data = g.add_node(name="Prepare data", done=True)
analysis = g.add_node(name="Run analysis", done=False)
report = g.add_node(name="Write report", done=False)
g.add_edge(data, analysis)
g.add_edge(analysis, report)

# Capture a view and select the unfinished work.
view = g.query()
unfinished = view.filter_nodes("done == false")
print(unfinished.nodes_table())

# The graph can change while the earlier view stays consistent.
g.set_node_attr(analysis, "done", True)
assert unfinished.node_attr(analysis, "done") is False
assert g.query().node_attr(analysis, "done") is True

# Save the graph, including its retained history, and reopen it later.
with TemporaryDirectory() as folder:
    path = Path(folder) / "tasks.gga"
    g.save_archive(path)
    restored = gr.Graph.load_archive(path)
    assert restored.get_node_attr(analysis, "done") is True
```

Node and edge attributes hold your data; edges hold the relationships. Views let
you select and explore a consistent state while you continue editing the graph.

The [walkthrough](docs/reviews/groggy-language-atlas.ipynb) follows these ideas
through queries, traversal, tables, algorithms, and storage in small executable
recipes.

## What you can do

- **Model connected data.** Node and edge properties, directed or undirected
  graphs, external IDs, labels, relationship types, and optional schema validation.
  [Graph API →](docs/api/topics/graph.md)
- **Query and explore.** Filter properties, traverse relationships, select
  subgraphs, and build indexes over immutable views.
  [Views and queries →](docs/api/topics/views.md)
- **Work with tables and matrices.** Group, join, and reshape tables; derive
  adjacency and feature matrices; run numerical operations; explicitly write
  results back to the graph.
  [Tables →](docs/api/topics/tables.md) · [Matrices →](docs/api/topics/matrices.md)
- **Analyze structure.** Paths, centrality, communities, connected components,
  and sampling, with builders for custom algorithms and pipelines.
  [Algorithms →](docs/api/topics/algorithms.md) · [Builders →](docs/api/topics/execution.md)
- **Keep history.** Read earlier states, query by effective time, create
  checkpoints and branches, and restore retained states.
  [History →](docs/api/topics/history.md)
- **Persist your graph.** Save retained archives or use an embedded,
  single-writer journal with recovery and backups.
  [Storage →](docs/api/topics/storage.md)
- **Organize and visualize.** Retain groups of related nodes, compose
  hierarchical graphs, and explore selections with layouts and visualization.
  [Groups →](docs/api/topics/hierarchy.md) · [Visualization →](docs/api/topics/visualization.md)

## Under the surface

The Rust core handles graph storage, columnar data operations, and computation.
Python provides the interface for building and exploring your data.

Captured views retain the state they read. Checked mutation batches validate
before accepting changes. Durable writes are journaled and synced before success
is returned. These behaviors have explicit boundaries, documented alongside the
APIs in the [capability matrix](docs/api/capability-matrix.md).

For a small application that connects writes, immutable reads, analysis, history,
and reopening storage, see the [end-to-end workflow](docs/api/core-release-workflow.md).

## Benchmarks

The [benchmark suite and recorded results](benches/README.md) cover algorithm
comparisons, numerical kernels, allocations, and storage workflows. See the
benchmark page for run commands, validation and measurement boundaries.

## Contributing

Issues, small examples, bug reports, and contributions are welcome. See the
[architecture guide](docs/concepts/architecture.md) and
[repository guidelines](AGENTS.md) for development conventions.

## License

[MIT](LICENSE)
