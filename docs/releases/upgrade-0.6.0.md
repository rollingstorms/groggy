# Upgrading from 0.5.2 to 0.6.0

## Held selections now retain their earlier values

**Default selections are immutable captures in 0.6.0.** A held selection does not
observe later edits to the working graph. Refresh the selection when you want
current values. Explicit connected compatibility APIs retain their own contract.

```python
from groggy import Graph

graph = Graph()
node = graph.add_node(score=1)
earlier = graph.nodes[:]
graph.set_node_attr(node, "score", 2)
assert earlier["score"].to_list() == [1]
assert graph.nodes[:]["score"].to_list() == [2]
```

The independently reported 0.5.2 comparison observed the older held selection
seeing the edit. Review application code that held selections expecting live
updates. See [default immutable selections](../api/default-immutable-views.md).

## Bring over saved graph-table data explicitly

The tested small-data path uses **`GraphTable.save_bundle()`** in 0.5.2 and
`GraphTable.load_bundle()` in 0.6.0. The published 0.5.2 wheel did not expose the
`Graph.save_bundle()` spelling shown in its README. Keep the original files and
work on a copy.

Existing v2 graph-table bundles have a documented reader. Choose direction when
materializing the loaded tables: `to_graph()` defaults to undirected, including
when the original graph was directed.

```python
from groggy import Graph, GraphTable

# Supply a copy of your actual old bundle and a new archive destination.
table = GraphTable.load_bundle("copied-0.5.2.bundle")
graph = table.to_graph(directed=True)
graph.check_integrity()
graph.save_archive("converted-0.6.0.gga")
# Reopen in a separate process as part of your application's upgrade check.
restored = Graph.load_archive("converted-0.6.0.gga")
```

Table materialization creates a new graph and fresh graph IDs in table row order.
It preserves the documented data/connectivity conversion, not the original fact
namespace, allocation reservations, branch history or graph deltas. Old CSV
serialization may already have lost type information that no reader can recover.
See [typed bundles and the v2 reader](../api/graph-table-bundles.md) and
[retained archives](../api/graph-archives.md).

## Evidence and limits

An independent Linux/CPython 3.12 smoke was reported using separate published
0.5.2 and qualified 0.6 environments, with wheel hashes checked by its author.
It covered a small v2 bundle's nodes, endpoints and scalar types, explicit
`to_graph(directed=True)`, conversion to a 0.6 archive and fresh-process reopen.
The [original test script and receipt](../../notes/benchmarks/upgrade-0.5.2-0.6.0-2026-12-18/groggy-upgrade-smoke-receipt.md)
retain the exact wheel hashes and observations. This review also checks the
committed v2 fixture locally. These are separate sources of evidence;
development-series archive fixtures alone do not establish the 0.5.2 upgrade path.

This is not general certification for old JSON exports, meta-nodes, retained
history, all scalar/vector domains or every platform. Run your own representative
workflow on copies, compare values and direction, and keep the original data.
No in-place format upgrade is required by this guide.

## Other application changes

- Ordinary supported mutations publish automatically; checkpoints are explicit
  annotations. Use manual mode only when you intentionally need its staged path.
- Ordinary Python property floats use f64; existing f32 values cannot regain
  precision already lost.
- Transient indexes pin a capture and require explicit rebuilding after changes
  or reopening.
- Native Rust ownership and enum changes require the migration actions listed in
  the [0.6 release notes](0.6.0.md#migration-from-the-05-series).

See the release notes for the full bounded scope and the
[installation matrix](../install.md) for qualified interpreters/platforms.
