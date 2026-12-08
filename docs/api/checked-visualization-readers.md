# Checked visualization readers

Native graph and subgraph visualization adapters capture immutable, owned rows.
Node IDs, edge IDs, parallel instances, loops, typed properties and source direction
remain attached to that capture. Later owner changes do not rewrite the picture.

## Capture failures

Rust callers can use `GraphDataSource::try_new`, `try_new_with_label`,
`SubgraphDataSource::try_from_subgraph` or `try_from_subgraph_operations` to receive
capture errors immediately. Current property reads validate retained value indices;
selected edges must exist and have both endpoints in the selected node set.
Frozen subgraphs read their captured source, including subsequently inactive IDs.

Existing infallible constructors and `.viz()` signatures remain available. A failed
capture retains its error and exposes no partial rows. Call `DataSource::validate()`
before consuming such a source directly. `VizModule::render`, `interactive`,
`static_viz`, realtime snapshot/control requests and streaming server startup perform
that validation before producing output or starting a server. Infallible metadata
and row accessors cannot return errors; empty rows alone do not certify a valid
capture. Custom DataSource implementations retain the default successful validation
unless they override it.

## Python accessor snapshots

`graph.nodes.viz` captures the accessible nodes and their properties, with no edges.
`graph.edges.viz` captures the accessible edge instances plus their endpoint nodes
and properties. Both preserve original IDs and source direction. `.base` and `.meta`
accessors use their captured ID constraints; inactive constrained IDs reject rather
than being silently omitted. These accessors no longer create temporary graphs or
allocate replacement graph IDs. Use a subgraph's `.viz` for an explicitly selected
graph topology.

```python
from groggy import Graph

graph = Graph(directed=True)
graph.add_nodes(4)
graph.add_edge(1, 3)
graph.set_node_attr(1, "name", "original node")
graph.set_edge_attr(0, "weight", 2.5)
node_picture = graph.nodes.viz  # Node rows only, including isolated nodes.
edge_picture = graph.edges.viz  # Exact edge instances and their endpoints.
graph.remove_node(1)  # Both pictures retain their earlier captured rows.
```

The owner capture happens while held by its existing guard. Selected projection and
immutable visualization preparation release the GIL. This does not promise GIL
release for the owner capture or for every visualization operation.

## One native layout adapter

The compatibility `SubgraphDataSource` delegates graph payloads, source identity,
versioning and layout computation to `GraphDataSource`. Clones share the immutable
payload and identity. New captures get distinct process-local identities, even when
node/edge counts match. Its legacy table schema remains `id/label/type/attributes`,
with ascending node IDs and bounded, overflow-safe windows.

Force-directed requests now reach the shared force-directed kernel; hierarchical
requests use the existing shared hierarchical placement, rather than an unrelated
circular substitute. Circular requests honor `start_angle` in the shared adapter.
Coordinates follow the canonical adapter's origin and spacing, replacing the old
subgraph-specific offsets. Compact numeric weights and stored positions use its
existing typed readers.

This repair does not certify all layout controls or algorithms. Existing canonical
fallback behavior, the simple hierarchical placement, broader numerical/domain
checks and visual error presentation remain separate open work under **28.15**.
The realtime presentation may convert typed attributes to display strings; this is
not a persistence or lossless serialization format.

The adapter's GraphMetadata retains direction; the existing realtime/debug GraphMeta
transport does not expose a direction field. Browser presentation is therefore not
qualified as a complete direction-metadata interchange by these tests. That
existing transport limitation remains in **28.15 / 19.2**, without a new master row.

## Native table presentation adapters

The direct `NodesTable`, `EdgesTable` and `GraphTable` DataSource implementations
also validate before VizModule output or server startup. This covers
`VizModule::from_nodes_table`, `from_edges_table`, `from_graph_table` and direct
`VizModule::new(Arc::new(table))` usage. Their existing table windows, headers,
labels and presentation defaults remain intact.

Structural cells must be nonnegative integer IDs with unique node/edge identity.
Null, floating-point, boolean, text and negative structural IDs reject without
coercion. Graph bundles require both endpoints in their node component even when
an advisory table policy permits dangling rows during intermediate processing.
Loops and parallel edges with distinct IDs remain valid. This rendering check does
not change the table's advisory policy or repair its data.

For direct consumers, `DataSource::validate(&table)` is the structural rendering
check. `GraphTable::validate()` remains its existing policy-based validation report;
the inherent method is a separate API. Validation borrows structural cells, checks
column lengths and retains only identity sets; it does not clone property payloads
or materialize another graph. Graph-bundle validation reuses the node identity set
for endpoint checks.
