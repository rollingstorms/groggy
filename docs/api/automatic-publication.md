# Automatic publication for ordinary Python graph mutations

`Graph()` now publishes checked mutation versions by default. Successful ordinary
creation, scalar/bulk setters, semantic kinds, managed identities/upserts and
removals are visible in recorded history immediately. Each supported bulk call
publishes once. Rejected inputs do not consume entity IDs or change the head.

```python
from groggy import Graph

graph = Graph()
assert graph.automatic_publication
nodes = graph.add_nodes([{"name": "Ada"}, {"name": "Lin"}])
assert graph.current_state_id == 1
edge = graph.add_edge(*nodes, weight=1.5)
assert graph.current_state_id == 2
before = graph.read_view()
graph.set_node_attrs({"score": {nodes[0]: 1, nodes[1]: 2}})
assert graph.current_state_id == 3
assert graph.snapshot_at_commit(3).node_attr(nodes[0], "score").value == 1
assert before.node_attr(nodes[0], "score") is None
assert not graph.has_uncommitted_changes()
assert graph.commit("analysis checkpoint", "owner") == 3
assert len(graph.commit_history()) == 3
```

The native coordinator validates and timestamps the complete operation before
execution. Prepared execution uses internal bulk storage paths, with ordinary
publication dispatch disabled until completion; it does not recursively publish
one version per row. Initial edge properties are included in the edge creation
version, rather than a second setter version. Node-removal cascades share the
same version. Empty count/row/column/removal operations are no-ops.

## Clocks, writers and checkpoints

Ordinary calls use engine acceptance microseconds for their effective-time
default. Use `graph.writer()` or `GraphBatch` for explicit batch/per-change
effective timestamps, schema checks and optimistic expected states. Ordinary
writes advance the head, so an older writer session becomes stale and must be
explicitly refreshed. Passing a schema on one call does not install that schema
on unrelated calls.

`commit()` labels the current published state as an explicit checkpoint; it does
not publish another mutation delta. `commit_history()` contains mutation states,
while `checkpoints()` contains explicit labels. Immutable retained views and
snapshots continue reading their selected versions after ordinary updates.
`reset_hard()` selects the current published head; it does not undo already
published mutations. Earlier retained states remain available through snapshot
reads and existing branch selection. Full revert/effective-time reconstruction
remains separate roadmap work.

## Explicit manual compatibility

Use `Graph(manual=True)` to retain deferred/manual writes. Such pending writes
must be committed or reset before using the checked writer. The prior dirty
`commit()` adapter publishes them once and records a checkpoint. The default
migration does not silently absorb pending manual writes into a new checked
operation.

Rust `Graph::new`, `Default` and directional/config constructors now publish by
default. `add_node` and `add_nodes` return `GraphResult`; propagate errors with `?`.
Use explicit `new_manual`/directional/config manual constructors for deferred
assembly. `new_publishing` is an alias; `try_add_node(s)` always requests checked
publication even on a clean manual graph. Policy changes require a clean head.
See [native mutation migration](native-mutation-defaults.md) for exact signatures,
manual compatibility and atomic Python `nodes.append/extend`.

## Imports and pooled operations

Python `Graph.load_from_path(path)` and Rust `Graph::load_from_path(path)` accept
active contents as one new published import with current acceptance clocks; they
do not recreate source history. Use Python `manual=True` or Rust's explicit
`load_manual_from_path` to retain deferred-import behavior. Native
`load_publishing_from_path` remains a compatibility alias. Graph-table and
subgraph-array factories also return publishing graphs after accepting their
privately assembled contents. Existing checked journals retain their recovery
semantics and original clocks.

Ordinary [`add_graph`](graph-copy.md) stages base topology and properties as one batch
in both publishing and explicit manual modes, remapping typed entity references. Managed
external identities require explicit upserts. Cross-pool/meta references require
explicit portable copying and reject before allocation; copying pool-local IDs
as though they were portable could otherwise produce dangling references.

Meta-node creation publishes its required system attributes together. Meta
classification accepts all logical text storage representations, including
compact text. Higher-level collapse plans now stage their aggregations, retained
membership, boundary edges and removals as one checked operation; see
[meta composition](meta-composition.md) for semantics and limits. [Certified outer property pipelines](atomic-pipelines.md) now share one acceptance;
uncertified/topology algorithms still need migration. Explicit mapped
[table property writeback](table-writeback.md) now accepts mixed selected columns
as one checked batch. [Table materialization](table-materialization.md) now accepts
supported active rows/properties into an independent publishing graph; table/source
pins retain read provenance. Explicit [owned snapshots](owned-snapshots.md) copy
retained pool/history in memory; persistent arbitrary raw-pool import remains 10.3.
Mutable native pool/space escape hatches remain
outside this step. Native [subgraph bulk writes](subgraph-writes.md) now preserve
complete inputs for owner validation, including algorithm output attachment;
the all-edge convenience setter publishes one complete column.

Automatic publication retains more mutation history than deferred writes.
Prefer bulk operations for bulk workloads. The native receipt in
`benches/automatic_publication_2026-10-23.json` records workload time and version
counts; bulk and scalar workloads deliberately retain different histories. It
provides neither an FFI latency guarantee nor a memory/throughput SLA.

Bulk node removal prepares incident edges in one active-edge scan per phase
(publication clocks and storage execution), rather than rescanning retained
edges for each selected node. Loops/shared/parallel edge instances are removed
once. Implicit edge-removal time is the earliest removed endpoint time; an
explicit edge-removal override wins. Empty removals leave history and caches
unchanged. Isolated-node changes also invalidate the internal CSR cache. See
[the matched release comparison](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-10/bulk-removal-2026-10-25.md).
