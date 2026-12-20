# Working with Subgraphs

A default `Subgraph` selects nodes and edges from a **captured graph state**. Later changes to the working graph do not change what the selection reads.

---

## What is a Subgraph?

Think of a Subgraph as a **window** into your graph:

```python
import groggy as gr

# Full graph
g = gr.generators.karate_club()
print(f"Full graph: {g.node_count()} nodes")

# Capture a selection
sub = g.nodes[:10]  # First 10 nodes
print(f"Subgraph: {sub.node_count()} nodes")

```

**Key characteristics:**
- **Stable reads:** Captured membership, values and endpoints stay readable.
- **Explicit writes:** Supported setters can write to the owning graph after source validation; the original selection stays unchanged.
- **Separate ownership:** Convert to a graph if you want an independently editable graph, or export a table or matrix for analysis.

---

## Creating Subgraphs

### Via Slicing

Use Python slice notation on nodes or edges:

```python
g = gr.generators.karate_club()

# First 10 nodes
first_ten = g.nodes[:10]

# Nodes 5 through 15
middle = g.nodes[5:15]

# Every other node
every_other = g.nodes[::2]

# First 5 edges
first_edges = g.edges[:5]
```

### Via Filtering

Filter by attribute conditions:

```python
g = gr.Graph()
alice = g.add_node(name="Alice", age=29, role="Engineer")
bob = g.add_node(name="Bob", age=55, role="Manager")
carol = g.add_node(name="Carol", age=31, role="Engineer")

# Engineers only
engineers = g.nodes[g.nodes["role"] == "Engineer"]
print(f"Engineers: {engineers.node_count()}")  # 2

# People over 30
older = g.nodes[g.nodes["age"] > 30]
print(f"Over 30: {older.node_count()}")  # 2
```

**Multiple conditions:** Use the query expression for Boolean combinations.

```python
young_engineers = g.query().filter_nodes('role == "Engineer" AND age < 30')
```

### Via Specific IDs

Select nodes or edges by their IDs:

```python
# Specific node IDs
sub = g.nodes[[0, 5, 10, 15]]

# Specific edge IDs
edge_sub = g.edges[[0, 1, 2]]
```

### Via Explicit Subgraph Method

Use the `subgraph()` method for full control:

```python
# Specify both nodes and edges
sub = g.subgraph(
    nodes=[0, 1, 2, 3],
    edges=[0, 1]  # Only include specific edges
)
```

**Induced subgraphs (default):**

By default, selecting nodes automatically includes all edges between those nodes:

```python
# Selects nodes 0, 1, 2 and ALL edges between them
sub = g.nodes[[0, 1, 2]]

# This is an "induced" subgraph
```

---

## Working with Subgraphs

### Inspecting Subgraphs

Get basic information:

```python
sub = g.nodes[:100]

# Counts
print(f"Nodes: {sub.node_count()}")
print(f"Edges: {sub.edge_count()}")

# IDs
node_ids = sub.node_ids()  # NumArray
edge_ids = sub.edge_ids()  # NumArray

# Check if empty
if sub.is_empty():
    print("No nodes in subgraph")

# Check connectivity
if sub.is_connected():
    print("Subgraph is connected")
```

### Accessing Attributes

Access attributes just like on a Graph:

```python
# Via attribute name
names = sub["name"]  # BaseArray
ages = sub["age"]    # NumArray (if numeric)

# Via accessors
names = sub.nodes["name"]
weights = sub.edges["weight"]

# Statistical operations on numeric attributes
mean_age = sub.nodes["age"].mean()
max_weight = sub.edges["weight"].max()
```

### Graph Properties

Subgraphs support many graph analysis methods:

```python
# Degree
degrees = sub.degree()      # NumArray
in_deg = sub.in_degree()
out_deg = sub.out_degree()

# Density
density = sub.density()
print(f"Edge density: {density:.3f}")

# Adjacency
adj_matrix = sub.adjacency_matrix()  # GraphMatrix
adj_list = sub.adjacency_list()      # dict
```

---

## Transforming Subgraphs

### Subgraph → Graph

Materialize the view as an independent graph:

```python
sub = g.nodes[:100]

# Convert to full Graph (copies data)
new_graph = sub.to_graph()

# Now you can modify it
new_graph.add_node(name="NewPerson")
assert new_graph.node_count() == sub.node_count() + 1
```

**When to materialize:**
- Need to modify the subset
- Want to persist it independently
- Need version control on the subset

### Subgraph → Table

Convert to tabular representation:

```python
sub = g.nodes[g.nodes["active"] == True]

# Get as table
table = sub.table()  # GraphTable

# Access node/edge tables
nodes_df = table.nodes.to_pandas()
edges_df = table.edges.to_pandas()

# Or directly
nodes_table = sub.nodes.table()  # NodesTable
```

**When to use tables:**
- Exporting to CSV/Parquet
- Analysis with pandas
- Tabular aggregations

### Subgraph → Matrix

Get matrix representations:

```python
# Adjacency matrix
A = sub.adjacency_matrix()
# or
A = sub.to_matrix()

# Adjacency list
adj = sub.adjacency_list()
print(adj[0])  # Neighbors of node 0
```

### Subgraph → Arrays

Extract specific data as arrays:

```python
# Node/edge IDs
node_ids = sub.node_ids()  # NumArray
edge_ids = sub.edge_ids()  # NumArray

# Attributes
ages = sub.nodes["age"]    # NumArray
names = sub.nodes["name"]  # BaseArray

# Accessors
nodes_accessor = sub.nodes  # NodesAccessor
edges_accessor = sub.edges  # EdgesAccessor
```

---

## Running Algorithms on Subgraphs

Subgraphs support graph algorithms:

### Connected Components

```python
# Find components within the subgraph
components = sub.connected_components()  # SubgraphArray

# Check if connected
if sub.is_connected():
    print("Subgraph is a single component")
else:
    print(f"Found {len(components)} components")
```

### Sampling

```python
# Random sample of nodes
sample = sub.sample(n=50)  # Returns Subgraph

# Sample gives you another subgraph view
print(f"Sampled {sample.node_count()} nodes")
```

### Neighborhood Expansion

```python
# Expand to k-hop neighborhood
expanded = sub.neighborhood(depth=2)  # SubgraphArray

# This returns an array of neighborhoods around each node
```

---

## Common Patterns

### Pattern 1: Filter → Analyze → Export

```python
# Filter to subset
active_users = g.nodes[g.nodes["active"] == True]

# Analyze
mean_age = active_users["age"].mean()
num_users = active_users.node_count()
print(f"Active users: {num_users}, mean age: {mean_age:.1f}")

# Export
active_users.table().to_csv("active_users.csv")
```

### Pattern 2: Slice → Check → Expand

```python
# Start with specific nodes
seed_nodes = g.nodes[[0, 1, 2]]

# Check properties
if seed_nodes.is_connected():
    print("Seeds are connected")

# Expand to neighborhood
expanded = seed_nodes.neighborhood(depth=2)
```

### Pattern 3: Chain Multiple Filters

```python
# Apply both filters to the same captured source.
active = g.query().filter_nodes("active == true")
result = active.filter_nodes('age > 25 AND role == "Engineer"')
```

### Pattern 4: Compare Subgraphs

```python
# Create two views
engineers = g.nodes[g.nodes["role"] == "Engineer"]
senior = g.nodes[g.nodes["age"] > 40]

# Compare sizes
print(f"Engineers: {engineers.node_count()}")
print(f"Senior: {senior.node_count()}")

# Get stats
print(f"Engineers mean age: {engineers['age'].mean():.1f}")
print(f"Senior mean age: {senior['age'].mean():.1f}")
```

### Pattern 5: Temporary Working Set

```python
# Create temporary view for analysis
temp = g.nodes[:1000]  # First 1000 nodes

# Do expensive computation on subset
components = temp.connected_components()
density = temp.density()

# Discard when done (temp is just a view)
# No cleanup needed!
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
