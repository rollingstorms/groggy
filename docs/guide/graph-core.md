# Graph Core

The `Graph` is the foundational object in Groggy. It represents a complete graph with nodes, edges, and their attributes.

---

## Creating a Graph

### Empty Graph

Start with an empty graph:

```python
import groggy as gr

g = gr.Graph()
print(len(g.nodes))  # 0
print(len(g.edges))  # 0
```

### From Built-in Generators

Use generators for quick experimentation:

```python
# Karate club network (classic dataset)
g = gr.generators.karate_club()

# Complete graph
g = gr.generators.complete_graph(5)

# Erdős-Rényi random graph
g = gr.generators.erdos_renyi(n=100, p=0.05)

# Path graph
g = gr.generators.path_graph(10)
```

See the Integration Guide for more generator examples.

---

## Adding Nodes

### Single Node

Start a fresh graph here. Run the examples in order through the first
algorithm examples; later sections introduce their own fixtures.

Add one node at a time:

```python
g = gr.Graph()

# Node without attributes
node_id = g.add_node()
assert isinstance(node_id, int)

# Node with attributes
alice = g.add_node(name="Alice", age=29, role="Engineer")
bob = g.add_node(name="Bob", age=55, active=True)
```

**Key points:**
- `add_node()` returns an integer ID
- Use this ID to reference the node later
- Any keyword arguments become node attributes
- Attribute names are arbitrary—make up whatever you need

### Multiple Nodes

Add many nodes at once:

```python
# List of attribute dicts
nodes = [
    {"name": "Carol", "age": 31},
    {"name": "Dave", "age": 40},
    {"name": "Eve", "age": 27},
]

node_ids = g.add_nodes(nodes)
assert len(node_ids) == 3
carol, dave, eve = node_ids
```

### Node Attribute Types

Nodes support various attribute types:

```python
node = g.add_node(
    # Primitives
    count=42,                    # int
    score=3.14,                  # float
    name="Alice",                # str
    active=True,                 # bool

    tags=["python", "rust"],     # list
    metadata={"key": "value"},   # dict
)
```

---

## Adding Edges

### Single Edge

Connect two nodes:

```python
# Edge without attributes
edge_id = g.add_edge(alice, bob)

# Edge with attributes
friendship = g.add_edge(alice, bob, weight=5, type="friendship")
```

### Multiple Edges

Add many edges at once:

```python
edges = [
    {"source": alice, "target": carol, "weight": 5},
    {"source": alice, "target": dave, "weight": 2},
    {"source": carol, "target": eve, "weight": 1},
]

edge_ids = g.add_edges(edges)
assert len(edge_ids) == 3
```

### Self-loops and Multiple Edges

```python
# Self-loop
g.add_edge(alice, alice)

# Multiple edges between same nodes
g.add_edge(alice, bob, type="friend")
g.add_edge(alice, bob, type="colleague")
```

---

## Accessing Nodes and Edges

### Check Existence

```python
assert g.contains_node(alice)
assert g.contains_edge(friendship)
```

### Count Nodes and Edges

```python
print(f"Nodes: {len(g.nodes)}")
print(f"Edges: {len(g.edges)}")
```

**Note:** `g.nodes` and `g.edges` are accessors, not lists. See [Accessors](accessors.md) for details.

---

## Working with Attributes

### Get Attributes

Access node/edge attributes:

```python
# Via nodes accessor
assert g.nodes[alice]["name"] == "Alice"

# Get column for all nodes
names = g.nodes["name"]  # Returns BaseArray
print(names.head(5))
```

### Set Attributes

Update attributes:

```python
# Single attribute
g.nodes.set_attrs({alice: {"age": 30}})

# Multiple attributes
g.nodes.set_attrs({
    alice: {"age": 30, "active": True},
    bob: {"age": 56}
})
```

### Bulk Attribute Operations

Operate on entire columns:

```python
# Get all ages
ages = g.nodes["age"]  # BaseArray

# Statistics (if numeric)
mean_age = ages.mean()
max_age = ages.max()

# Filter
young_ages = ages.filter(lambda x: x is not None and x < 30)
```

---

## Querying the Graph

### Filtering Nodes

Use a captured query to filter nodes by their attributes:

```python
# Single condition
young_nodes = g.query().filter_nodes("age < 30")

# Multiple conditions
active_engineers = g.query().filter_nodes('active == true AND role == "Engineer"')

# Check result
assert young_nodes.nodes.ids.to_list() == [eve]
assert active_engineers.node_count() == 1
```

### Filtering Edges

Same pattern for edges:

```python
# Heavy edges
heavy = g.edges[g.edges["weight"] > 3]

# By type
friendships = g.edges[g.edges["type"] == "friendship"]
```

### Slicing

Slices use positions in the current accessor order. A list selects explicit
node IDs, not row positions:

```python
# First 10 nodes
first_ten = g.nodes[:10]

# Specific node IDs returned by add_node/add_nodes
subset = g.nodes[[alice, carol, eve]]
assert subset.node_count() == 3

# Every other node
evens = g.nodes[::2]
```

---

## Graph Algorithms

### Connected Components

Connected components are returned as captured selections. To label the working
graph, use the separate connected-components algorithm handle and choose a
property name; asking for components alone does not publish labels.

```python
components = g.connected_components()
print(f"Components: {len(components)}")
```

### Other Algorithms

```python
from groggy.algorithms import centrality

ranked = g.view().apply(centrality.pagerank(output_attr="rank"))
ranks = ranked.nodes["rank"]
```

See [Algorithms Guide](algorithms.md) for comprehensive coverage.

---

## State Management & Version Control

### Committing Changes

Ordinary checked writes on `Graph()` publish automatically. A checkpoint
labels an accepted state; it does not publish another mutation.

```python
from groggy import Graph

g = Graph()
alice = g.add_node(name="Alice")
accepted = g.current_state_id
assert g.checkpoint("Added Alice", "example") == accepted
assert g.current_state_id == accepted
assert g.read_view().node_attr(alice, "name") == "Alice"
```

`Graph(manual=True)` is the compatibility mode for code that intentionally
stages ordinary edits and then commits them. See
[explicit checkpoints](../api/explicit-checkpoints.md).

### Branching

Create branches to experiment:

```python
# Create a branch
g.create_branch("experiment")

# Switch to branch
g.checkout_branch("experiment")

# Make experimental changes
charlie = g.add_node(name="Charlie")
assert g.contains_node(charlie)

g.checkout_branch("main")
assert not g.contains_node(charlie)
```

### Viewing History

Use `commit_history()` for mutation versions and `checkpoints()` for labels.
They are separate lists: multiple checkpoints can refer to one state. See the
[history guide](../api/topics/history.md) for effective-time reads, branches and
restoration.

---

## Converting and Exporting

### To Table

View graph as tables:

```python
# Nodes table
nodes_table = g.nodes.table()
print(nodes_table.head())

# Edges table
edges_table = g.edges.table()
print(edges_table.head())

# Both
graph_table = g.table()  # GraphTable
```

### To Matrix

Get matrix representations:

```python
# Adjacency matrix
A = g.adj()
#or 
A = g.adjacency_matrix()

# Laplacian matrix
L = g.laplacian_matrix()

# Degree array
D = g.degree()
```

### Save and Load

Choose the format based on what you need to recover. An archive preserves
retained graph state and history; a table bundle exchanges node and edge rows.
A journal-backed `DurableGraph` is the option for ongoing checked writes with
recovery rather than a point-in-time archive.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from groggy import Graph, GraphTable

archive_graph = Graph(directed=True)
node = archive_graph.add_node(name="Alice")
archive_graph.set_node_attr(node, "name", "Alicia")

with TemporaryDirectory() as directory:
    archive = Path(directory) / "graph.gga"
    archive_graph.save_archive(archive)
    restored = Graph.load_archive(archive)
    assert restored.is_directed
    assert restored.current_state_id == archive_graph.current_state_id
    assert restored.get_node_attr(node, "name") == "Alicia"

    bundle = Path(directory) / "rows"
    archive_graph.table().save_bundle(str(bundle))
    imported = GraphTable.load_bundle(str(bundle)).to_graph(directed=True)
    assert imported.node_count() == 1
```

See [persistence](../api/topics/storage.md) and
[typed table bundles](../api/graph-table-bundles.md) for their distinct guarantees.
For CSV, Parquet, or pandas exports, start with the [table guide](tables.md).

---

## Complete Example

Putting it all together:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import groggy as gr

# 1. Create graph
g = gr.Graph()

# 2. Add nodes with attributes
alice = g.add_node(name="Alice", age=29, role="Engineer", active=True)
bob = g.add_node(name="Bob", age=55, role="Manager", active=True)
carol = g.add_node(name="Carol", age=31, role="Analyst", active=True)
dave = g.add_node(name="Dave", age=42, role="Engineer", active=False)

# 3. Add edges with weights
g.add_edge(alice, bob, weight=5)
g.add_edge(alice, carol, weight=2)
g.add_edge(bob, carol, weight=1)
g.add_edge(carol, dave, weight=3)

# 4. Query
print("=== Active Users ===")
active = g.nodes[g.nodes["active"] == True]
assert active.node_count() == 3

print("\n=== Young Engineers ===")
young_eng = g.query().filter_nodes('age < 35 AND role == "Engineer"')
assert young_eng.node_count() == 1

# 5. Analyze
print("\n=== Graph Statistics ===")
assert len(g.connected_components()) == 1
assert g.nodes["age"].mean() == 39.25

# 6. Export
print("\n=== Export ===")
with TemporaryDirectory() as directory:
    directory = Path(directory)
    g.nodes.table().to_csv(str(directory / "nodes.csv"))
    g.save_archive(directory / "social_network.gga")
    assert gr.Graph.load_archive(directory / "social_network.gga").edge_count() == 4
```

---

## Performance Considerations

### Bulk Operations

Use a bulk operation when the updates belong in one acceptance. These are
alternatives, shown on different graphs:

```python
node_data = [{"name": "Alice", "age": 29}, {"name": "Bob", "age": 55}]

# One acceptance per call
row_graph = gr.Graph()
for data in node_data:
    row_graph.add_node(**data)

# One bulk acceptance
bulk_graph = gr.Graph()
bulk_graph.add_nodes(node_data)
assert bulk_graph.node_count() == row_graph.node_count()
```

### Attribute Access

For a column reduction, prefer the native reduction to a Python loop:

```python
total_by_id = sum(
    bulk_graph.nodes[node_id]["age"] for node_id in bulk_graph.nodes.ids().to_list()
)
total_by_column = bulk_graph.nodes["age"].sum()
assert total_by_id == total_by_column == 84
```

### Memory

A captured selection keeps its read state alive. Holding many selections from
different states can retain more data than the selected rows alone suggest.
Reuse a capture for repeated reads, and materialize an independent graph with
`to_graph()` only when you need independent ownership. See
[current read sharing](../api/current-read-sharing.md).

---

## Common Patterns

### Pattern 1: Build → Query → Analyze

```python
work = gr.Graph()
a, b, c = work.add_nodes([{"active": True}, {"active": True}, {"active": False}])
work.add_edge(a, b)
work.add_edge(b, c)

active = work.query().filter_nodes("active == true")
components = active.connected_components()
assert active.node_count() == 2
assert len(components) == 1
```

### Pattern 2: Import → Transform → Export

```python
with TemporaryDirectory() as directory:
    incoming = str(Path(directory) / "incoming.bundle")
    outgoing = str(Path(directory) / "processed.bundle")
    work.table().save_bundle(incoming)

    imported = gr.GraphTable.load_bundle(incoming).to_graph()
    imported.nodes.set_attrs({
        node_id: {"processed": True}
        for node_id in imported.nodes.ids().to_list()
    })
    imported.table().save_bundle(outgoing)
    reopened = gr.GraphTable.load_bundle(outgoing).to_graph()
    assert reopened.nodes["processed"].to_list() == [True, True, True]
```

### Pattern 3: Experiment with Branches

```python
experiment = gr.Graph()
node = experiment.add_node(score=1)
experiment.checkpoint("baseline", "example")

experiment.create_branch("try-new-score")
experiment.checkout_branch("try-new-score")
experiment.set_node_attr(node, "score", 2)
trial = experiment.read_view()

experiment.checkout_branch("main")
assert experiment.get_node_attr(node, "score") == 1
assert trial.node_attr(node, "score") == 2
```

---

## Next Steps

- **[Subgraphs](subgraphs.md)**: Work with graph subsets
- **[Accessors](accessors.md)**: Deep dive into `g.nodes` and `g.edges`
- **[Algorithms](algorithms.md)**: Comprehensive algorithm guide
- **[Graph API Reference](../api/graph.md)**: Complete API documentation
