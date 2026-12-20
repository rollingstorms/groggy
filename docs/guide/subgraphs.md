# Working with Subgraphs

A default `Subgraph` selects nodes and edges from a **captured graph state**. Later changes to the working graph do not change what the selection reads.

---

## What is a Subgraph?

Think of a Subgraph as a **window onto a captured graph state**:

```python
import groggy as gr

# Examples below use this four-node graph unless noted.
g = gr.Graph()
alice = g.add_node(name="Alice", age=29, role="Engineer", active=True)
bob = g.add_node(name="Bob", age=55, role="Manager", active=True)
carol = g.add_node(name="Carol", age=31, role="Engineer", active=False)
dave = g.add_node(name="Dave", age=41, role="Manager", active=False)
ab = g.add_edge(alice, bob, weight=1.25)
bc = g.add_edge(bob, carol, weight=2.5)

sub = g.nodes[[alice, bob]]
assert sub.node_count() == 2
assert sub.edge_count() == 1
```

**Key characteristics:**
- **Stable reads:** Captured membership, values and endpoints stay readable.
- **Explicit writes:** Supported setters can write to the owning graph after source validation; the original selection stays unchanged.
- **Separate ownership:** Convert to a graph if you want an independently editable graph, or export a table or matrix for analysis.

---

## Creating Subgraphs

### Via Slicing

Use Python slice notation for positions in the accessor, not as a substitute for explicit IDs. The following slice example uses a larger built-in graph.

```python
karate = gr.generators.karate_club()

first_ten = karate.nodes[:10]
middle = karate.nodes[5:15]  # Positions 5 through 14
every_other = karate.nodes[::2]
first_edges = karate.edges[:5]

assert first_ten.node_count() == middle.node_count() == 10
assert every_other.node_count() == 17
assert first_edges.edge_count() == 5
```

### Via Filtering

Filter by attribute conditions:

```python
engineers = g.nodes[g.nodes["role"] == "Engineer"]
older = g.nodes[g.nodes["age"] > 30]
assert engineers.node_count() == 2
assert older.node_count() == 3
```

**Multiple conditions:** Use the query expression for Boolean combinations.

```python
young_engineers = g.query().filter_nodes('role == "Engineer" AND age < 30')
assert young_engineers.node_ids == [alice]
```

### Via Specific IDs

Select nodes or edges by their IDs:

```python
by_nodes = g.nodes[[alice, carol, dave]]
by_edges = g.edges[[ab, bc]]

assert set(by_nodes.node_ids.to_list()) == {alice, carol, dave}
assert set(by_edges.edge_ids.to_list()) == {ab, bc}
```

### Via Explicit Subgraph Method

Use `read_view().select_nodes(...)` or `select_edges(...)` to make a restriction explicit. Selecting edges also selects their endpoints; it does not keep unrelated nodes from the parent scope.

```python
scope = g.read_view().select_nodes([alice, bob, carol])
selected_edge = scope.select_edges([ab])
assert selected_edge.edge_ids == [ab]
assert selected_edge.node_ids == [alice, bob]
```

**Induced subgraphs (default):**

By default, selecting nodes automatically includes all edges between those nodes:

```python
induced = g.nodes[[alice, bob, carol]]
assert set(induced.edge_ids.to_list()) == {ab, bc}
```

---

## Working with Subgraphs

### Inspecting Subgraphs

Get basic information:

```python
sub = g.nodes[[alice, bob, carol]]

assert sub.node_count() == 3
assert sub.edge_count() == 2
assert set(sub.node_ids.to_list()) == {alice, bob, carol}
assert set(sub.edge_ids.to_list()) == {ab, bc}
assert not sub.is_empty()
assert sub.is_connected()
```

### Accessing Attributes

Read captured columns via the selection or its entity accessors:

```python
names = sub["name"]
ages = sub["age"]
weights = sub.edges["weight"]

assert set(names.to_list()) == {"Alice", "Bob", "Carol"}
assert sorted(ages.to_list()) == [29, 31, 55]
assert weights.max() == 2.5
assert sub.nodes["age"].mean() == (29 + 31 + 55) / 3
```

### Graph Properties

Subgraphs support many graph analysis methods:

```python
degrees = sub.degree()
density = sub.density()
adjacency = sub.adjacency_matrix()

assert adjacency.shape == (3, 3)
assert density > 0
assert set(sub.adjacency_list()[bob]) == {alice, carol}
```

---

## Transforming Subgraphs

### Subgraph → Graph

Materialize the view as an independent graph:

```python
original_count = g.node_count()
new_graph = sub.to_graph()
new_graph.add_node(name="NewPerson")
assert new_graph.node_count() == sub.node_count() + 1
assert g.node_count() == original_count
```

**When to materialize:**
- Need to modify the subset
- Want to persist it independently
- Need version control on the subset

### Subgraph → Table

Convert to tabular representation:

```python
active = g.nodes[g.nodes["active"] == True]
table = active.table()
nodes_table = active.nodes.table()

assert table.nodes.nrows() == nodes_table.nrows() == 2
assert table.edges.nrows() == 1
```

**When to use tables:**
- Exporting to CSV/Parquet
- Analysis with pandas
- Tabular aggregations

### Subgraph → Matrix

Choose between the selected topology (adjacency) and numeric node attributes (features).

```python
adjacency = sub.adjacency_matrix()
features = sub.pin_view().to_matrix()

assert adjacency.shape == (3, 3)
assert "age" in features.columns
assert features.shape[0] == 3
```

### Subgraph → Arrays

Extract specific data as arrays:

```python
node_ids = sub.node_ids
edge_ids = sub.edge_ids
ages = sub.nodes["age"]
names = sub.nodes["name"]

assert len(node_ids) == len(ages) == len(names) == 3
assert len(edge_ids) == 2
```

---

## Running Algorithms on Subgraphs

Subgraphs support graph algorithms:

### Connected Components

```python
components = sub.connected_components()
assert len(components) == 1
assert components[0].node_count() == 3
```

### Sampling

```python
sample = sub.sample(2, seed=42)
assert sample.node_count() == 2
```

### Neighborhood Expansion

Expand through the selected topology. A seed must be in the capture, and a traversal cannot cross an edge excluded from that scope.

```python
expanded = sub.neighborhood([alice], hops=2)
assert len(expanded) == 1
assert set(expanded[0].node_ids.to_list()) == {alice, bob, carol}
```

---

## Common Patterns

### Pattern 1: Filter → Analyze → Export

```python
from pathlib import Path
from tempfile import TemporaryDirectory

active_users = g.nodes[g.nodes["active"] == True]
assert active_users.nodes["age"].mean() == (29 + 55) / 2

with TemporaryDirectory() as folder:
    output = Path(folder) / "active_nodes.csv"
    active_users.nodes.table().to_csv(str(output))
    assert output.is_file()
```

### Pattern 2: Slice → Check → Expand

```python
scope = g.nodes[[alice, bob, carol]]
assert scope.is_connected()
expanded = scope.neighborhood([alice], hops=1)
assert set(expanded[0].node_ids.to_list()) == {alice, bob}
```

### Pattern 3: Chain Multiple Filters

```python
active = g.query().filter_nodes("active == true")
result = active.filter_nodes('age > 25 AND role == "Engineer"')
assert result.node_ids == [alice]
```

### Pattern 4: Compare Subgraphs

```python
engineers = g.nodes[g.nodes["role"] == "Engineer"]
senior = g.nodes[g.nodes["age"] > 40]

assert engineers.node_count() == senior.node_count() == 2
assert engineers["age"].mean() == 30
assert senior["age"].mean() == 48
```

### Pattern 5: Temporary Working Set

```python
working_set = g.nodes[[alice, bob]]
assert len(working_set.connected_components()) == 1
assert working_set.density() == 1
```

---

## Performance Considerations

A capture may retain the full read state used by the selection. Repeated
reads can share a capture, but neither capture creation nor `table()` is a
constant-cost promise. Tables own projected cell buffers. Put filters before
materialization when you only need part of the data, and use `to_graph()` when
you actually need a new owner. See [current read sharing](../api/current-read-sharing.md)
and [table export costs](../api/legacy-table-exports.md#costs).

---

## Subgraph Limitations

### Reads stay fixed; explicit writes can publish

```python
from groggy import Graph

g = Graph()
node = g.add_node(score=1)
selected = g.view()
selected.set_node_attrs({"score": {node: 2}})
assert selected.pin_view().node_attr(node, "score") == 1
assert g.read_view().node_attr(node, "score") == 2
```

A write through a captured selection requires the correct owner and a still-valid
source. After publishing, get a new selection for another write. To change
topology, use the owning graph's documented mutation APIs or materialize a new
graph with `to_graph()`.

### Keep a read without keeping the owner

Use `pin_view()` to retain the exact read as an owner-free `GraphView`:

```python
from groggy import Graph

def capture():
    owner = Graph()
    node = owner.add_node(name="Alice")
    return owner.view().pin_view(), node

view, node = capture()
assert view.node_attr(node, "name") == "Alice"
```

For code that intentionally needs a live compatibility view, choose
`graph.connected_view()` explicitly. See the
[immutable-selection contract](../api/default-immutable-views.md).

---

## When to Use Subgraphs

**Use Subgraphs when:**
- ✅ Filtering by conditions
- ✅ Working with a portion of a large graph
- ✅ Temporary analysis without modifications
- ✅ Building delegation chains
- ✅ Memory efficiency matters

**Use Graph when:**
- ❌ Need to modify structure
- ❌ Need version control
- ❌ Persisting for later use
- ❌ Independent lifecycle required

---

## See Also

- **[Subgraph API Reference](../api/subgraph.md)**: Complete method reference
- **[SubgraphArray Guide](subgraph-arrays.md)**: Working with collections of subgraphs
- **[Graph Core Guide](graph-core.md)**: Parent graph operations
- **[Accessors Guide](accessors.md)**: NodesAccessor and EdgesAccessor details
- **[Object Transformations](../concepts/connected-views.md)**: Delegation chains
