# Accessors: NodesAccessor and EdgesAccessor

On a working graph, `g.nodes` and `g.edges` let you look up entities,
read property columns, and publish supported writes. Filtering or slicing an
accessor produces a selection; the selection's entity adapters read the
captured state rather than following later edits.

## What are Accessors?

The examples below use this small directed graph. Run this block first.

```python
from groggy import Graph

g = Graph(directed=True)
alice, bob, carol = g.add_nodes([
    {"name": "Alice", "age": 29, "active": True, "role": "Engineer"},
    {"name": "Bob", "age": 55, "active": True, "role": "Manager"},
    {"name": "Carol", "age": 31, "active": False, "role": "Engineer"},
])
ab, bc = g.add_edges([(alice, bob, {"weight": 5}), (bob, carol, {"weight": 2})])
assert set(g.nodes.ids().to_list()) == {alice, bob, carol}
assert set(g.edges.ids().to_list()) == {ab, bc}
```

## NodesAccessor: Working with Nodes

### Getting Node Attributes

Use a column when you want to compute over properties. Use an explicit ID when
you want a particular entity. IDs are not positions in every projection.

```python
ages = g.nodes["age"]
assert sorted(ages.to_list()) == [29, 31, 55]
assert g.get_node_attr(alice, "name") == "Alice"
```

### Filtering Nodes

An accessor supports a simple column comparison. Use the query expression for
multiple conditions rather than combining separately materialized Python masks.

```python
young = g.nodes[g.nodes["age"] < 40]
assert young.node_count() == 2

active_young = g.query().filter_nodes("active == true AND age < 40")
assert active_young.node_ids == [alice]
```

### Slicing Nodes

Use a slice for a positional selection, or a list for specific IDs. Use the
captured adapter's `ids` **property** to inspect the resulting membership.

```python
preview = g.nodes[:2]
wanted = g.nodes[[carol, alice]]
assert preview.node_count() == 2
assert set(wanted.nodes.ids.to_list()) == {alice, carol}
```

### Setting Node Attributes

Column assignment uses the working accessor's current ID order and publishes
one checked update on an ordinary graph. Capture the ID order immediately
before constructing positional input. Do not assume ascending order.

```python
ids = g.nodes.ids().to_list()
head = g.current_state_id
g.nodes["priority"] = [2 if node_id == alice else 1 for node_id in ids]
assert g.current_state_id == head + 1
assert g.get_node_attr(alice, "priority") == 2
assert g.get_node_attr(bob, "priority") == 1
```

## EdgesAccessor: Working with Edges

### Filtering Edges

```python
heavy = g.edges[g.edges["weight"] > 3]
assert heavy.edges.ids.to_list() == [ab]
assert g.edge_endpoints(ab) == (alice, bob)
```

### Edge Endpoints

A table keeps the source, target, and edge ID aligned on the same row. Parallel
edges can have the same endpoints but different edge IDs.

```python
edges = g.edges.table().base_table()
rows = zip(
    edges["edge_id"].to_list(),
    edges["source"].to_list(),
    edges["target"].to_list(),
)
assert set(rows) == {(ab, alice, bob), (bc, bob, carol)}
```

### Setting Edge Attributes

To change one property by edge ID, use the graph setter. For a whole column,
use the same positional assignment pattern as for nodes.

```python
before = g.view()
g.set_edge_attr(ab, "weight", 8)
assert before.pin_view().edge_attr(ab, "weight") == 5
assert g.get_edge_attr(ab, "weight") == 8
```

## Accessors on Subgraphs

Working `g.nodes.ids()` is a method. Captured `selection.nodes.ids` is a
property. Use a fresh selection when you need current values, and use the owner
or a documented checked writeback path for updates.

```python
working = g.nodes
selected = working[[alice]]
g.set_node_attr(alice, "active", False)
assert selected.nodes["active"].to_list() == [True]
assert selected.nodes.ids.to_list() == [alice]
assert g.get_node_attr(alice, "active") is False
```

## See Also

- [Immutable selections](../api/default-immutable-views.md) and [accessor column writes](../api/accessor-column-writes.md)
- [Node accessor](../api/nodesaccessor.md) and [edge accessor](../api/edgesaccessor.md)
- [Arrays](arrays.md) and [tables](tables.md)
