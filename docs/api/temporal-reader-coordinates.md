# Temporal reader coordinates

An explicit graph state read and a retained temporal index have different scopes:

| Reader | State scope |
| --- | --- |
| `graph.neighbors_at_commit(nodes, state)` | The requested retained state's first-parent lineage, including a sibling branch. Does not switch the owner. |
| `graph.neighbors_in_window(node, start, end)` | The end state's first-parent lineage; both inclusive endpoints must belong to it. |
| `graph.node_attr_history(node, attr, start, end)` | The same inclusive lineage rule as neighbor windows. |
| `graph.build_temporal_index()` | Captures the current head's first-parent lineage. Subsequent index reads stay on that captured lineage. |

Index existence, membership, neighbor, attribute and changed-entity queries reject
missing, sibling and later uncaptured state coordinates with `ValueError`. Index
state windows also reject reversed bounds. Zero is the empty root. Absent entity
IDs at a valid state retain their existing false/empty/None results.

Graph-level reads can select any retained end state; cross-branch window endpoints
and nonexistent retained end states reject with `ValueError`. Property histories return
`AttrValue` wrappers, retaining the distinction between an absent value and
explicit null.

```python
from groggy import Graph

graph = Graph()
graph.add_nodes(3)
graph.add_edge(0, 1)
base = graph.current_state_id
graph.create_branch("side")
graph.set_node_attr(0, "value", "main")
main = graph.current_state_id
graph.checkout_branch("side")
graph.add_edge(0, 2)
side = graph.current_state_id
graph.checkout_branch("main")
index = graph.build_temporal_index()

# Explicit graph reads can request another branch without switching branches.
assert sorted(graph.neighbors_at_commit([0], side)[0]) == [1, 2]
assert sorted(graph.neighbors_in_window(0, base, side)) == [1, 2]
assert graph.current_state_id == main

# The captured index covers main, not side or future states.
assert index.neighbors_at_commit(0, main) == [1]
assert index.nodes_at_commit(0) == []
try:
    index.neighbors_at_commit(0, side)
except ValueError:
    pass
else:
    raise AssertionError("an index must reject a sibling state")
```

`index.commits_in_time_range(start_ts, end_ts)` selects **recorded Unix-second**
timestamps and rejects reversed timestamp bounds. These are distinct from state-ID
windows and property effective times in microseconds. Equal timestamp bounds are
valid. Returned states remain limited to the index's captured lineage.

Indexes remain transient immutable read objects: build and rebuild explicitly.
Owner mutation, switching, dropping or purging does not redirect an already owned
index to another lineage. A new index is needed to include later accepted writes.
The raw Rust `TemporalIndex` compatibility methods retain their low-level numeric
query behavior; Rust callers can enforce a captured coordinate using
`validate_state`/`validate_range`. The legacy whole-forest `from_history` constructor
is distinct from the explicit-lineage `from_history_at` constructor.
