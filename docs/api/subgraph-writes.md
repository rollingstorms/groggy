# Checked subgraph bulk writes

Ownership update: [default selections are immutable](default-immutable-views.md).
The earlier live-scope details below apply to explicit native execution scopes
and `graph.connected_view()`; default bound writes require a matching source.

Native `SubgraphOperations::set_node_attrs` and `set_node_attr_column` retain
the established owner-wide active-ID contract for explicit live execution scopes.
Historical diff attachments deliberately use that contract, even with an empty
invocation selection. Frozen setters additionally enforce their original source
and exact selected membership.

The explicit native `set_selected_node_attrs` / `set_selected_edge_attrs` methods
always constrain assignments to the selection. Python's constrained setters use
these methods after decoding input; an excluded parallel edge remains outside
the edge domain even when both endpoints are selected. Inactive, unknown and
duplicate owner targets reject the complete operation with existing diagnostics.
No active row is written when another row is invalid, and no input is silently
filtered.

The native `Subgraph::set_edge_attribute_bulk` helper also sends one complete
edge column to the graph coordinator. On a publishing graph, a successful bulk
node or edge operation accepts one version. Valid empty writes remain no-ops.
On a manual graph, successful ordinary setters retain the existing deferred
publication behavior. Rejected writes do not publish or change pending data.

Python subgraph/accessor bulk setters decode supported ID/value dictionaries
and column dictionaries (`{"nodes": ids, "values": values}`) before delegating
membership and publication checks to the same native operation. The `nodes` key
is also the existing column-format spelling for edge IDs. A scoped failure is a
`ValueError`; malformed inputs keep the shared bulk parser's diagnostics.
Frozen `.nodes`/`.edges` are immutable readers; use explicit subgraph write methods.
Explicit connected accessors retain their selected identities and follow owner
values. Bound setters revalidate the original source after Python input conversion,
which can itself run user code. If that code changes the graph, the stale setter
rejects; the caller's separate callback mutation is not rolled back. A stale selection is not an instruction to update only its surviving
members. Choose a fresh selection explicitly when that is the intended update.

```python
from groggy import Graph

graph = Graph()
a, b = graph.add_nodes(2)
selection = graph.induced_subgraph([a, b])
selection.set_node_attrs({"score": {a: 1, b: 2}})
prior = graph.read_view()
graph.remove_node(b)
before = graph.current_state_id
try:
    selection.set_node_attrs({"score": {a: 10, b: 20}})
except ValueError:
    pass
else:
    raise AssertionError("inactive target must reject the complete write")
assert graph.current_state_id == before
assert graph.get_node_attr(a, "score") == 1
assert prior.node_attr(b, "score") == 2
assert not graph.has_uncommitted_changes()
```

This concerns each bulk operation and algorithm output attachment. Full
multi-step pipeline publication boundaries, migration of every native mutation
entry point and legacy table materialization remain separate checklist work.
Historical reads and retained group membership are unchanged.
