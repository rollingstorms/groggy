# About Groggy

## What is Groggy?

Groggy is an embedded graph engine: the graph and its data live in the Python
process that uses them. It combines graph traversal with attribute columns,
tables, numerical operations, and retained history. You can start with an
in-memory graph without running a database server, then choose an archive or an
embedded single-writer journal when work needs to survive a restart.

## Who is Groggy for?

- **Application developers** can model relationships and retain the state that
  was used to make a decision, even after the live data changes.
- **Data scientists and analysts** can select nodes and edges using attributes,
  traverse the selection, and work with the result in a table or matrix.
- **Researchers** can study how a graph changes over time or compare analyses
  against the same captured inputs. Groggy supplies numerical and graph
  primitives; it is not a general deep-learning framework.

## What makes Groggy different?

### One graph, several representations

A graph selection keeps the topology and property values it was captured from.
You can turn a selection into a table to inspect its properties or into a matrix
to compute with its structure. Tables and matrices have their own ownership and
conversion rules. Editing one is not a graph write; where writeback is
supported, request it explicitly.

See [views and ownership](concepts/views-and-ownership.md) and the
[table guide](guide/tables.md).

### History and persistence are explicit

An ordinary accepted write updates the working graph; a held read view
continues to see what it captured. Retained graph history lets you inspect
earlier accepted states. If the graph uses effective timestamps, you can also
ask what was effective at a given time. Holding a view in memory does not, by
itself, make it durable.

Choose a [graph archive](api/graph-archives.md) to save a graph and its retained
history, an [embedded journal](api/durable-storage.md) for recoverable writes,
or a tabular export when you only need interchange. These formats serve
different purposes.

### Bulk operations over attribute columns

The Rust engine stores properties in columns alongside separate graph topology.
That lets operations work over groups of values without issuing a Python call
for every node. Selection, copying, storage, and computation have different
costs; the [benchmark reports](benchmarks/index.md) describe what was measured
and on which workloads.

### Three-tier architecture

| Layer | Responsibility |
| --- | --- |
| Python interface | Graph, selection, table, array, and matrix operations |
| PyO3 bindings | Translate between Rust and Python values, handles, and errors |
| Rust core | Storage, graph state, and computation |

Read more in [architecture](concepts/architecture.md) and
[origins and design](concepts/origins.md).

## Project status

Check the [current release qualification](releases/status.md) for published
versions and what was tested. The [capability matrix](api/capability-matrix.md)
distinguishes supported paths from partial, experimental, and deferred work;
the [roadmap](roadmap/checklist.md) tracks what remains. The embedded engine is
not a distributed graph service.

## Community

Browse the [repository](https://github.com/rollingstorms/groggy), open an
[issue](https://github.com/rollingstorms/groggy/issues), or see the
[documentation maintenance guide](contributing/documentation.md).

## License

Groggy is released under the [MIT License](https://github.com/rollingstorms/groggy/blob/main/LICENSE).
