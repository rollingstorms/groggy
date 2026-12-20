# Working with SubgraphArrays

A `SubgraphArray` represents a collection of selected subgraphs. Connected components use the specialized `ComponentsArray`: both offer indexing and iteration, but their collection methods differ. Both retain their original capture, even when you access a member later.

---

## What is a SubgraphArray?

SubgraphArrays are collections of related subgraphs:

```python
import groggy as gr

# Examples below reuse this graph: a three-node path and a separate pair.
g = gr.Graph()
alice = g.add_node(name="Alice", role="Engineer", age=29)
bob = g.add_node(name="Bob", role="Manager", age=55)
carol = g.add_node(name="Carol", role="Engineer", age=31)
dave = g.add_node(name="Dave", role="Manager", age=41)
eve = g.add_node(name="Eve", role="Engineer", age=36)
g.add_edge(alice, bob)
g.add_edge(bob, carol)
g.add_edge(dave, eve)

components = g.connected_components()
assert len(components) == 2
```

**Common sources:**
- `g.connected_components()` - One subgraph per component
- `g.nodes.group_by("attribute")` - One subgraph per group
- `g.edges.group_by("attribute")` - Groups of edges
- `sub.neighborhood(seeds, hops=k)` - A neighborhood for each specified seed, restricted to the selected topology.

---

## Creating SubgraphArrays

### From Connected Components

Use the specialized `ComponentsArray` to work with one selection per connected component:

```python
components = g.connected_components()
first = components[0]  # Position is not a size ranking.
assert first.node_count() in {2, 3}
```

### From Grouping

Group nodes or edges by attribute:

```python
by_role = g.nodes.group_by("role")
assert isinstance(by_role, gr.SubgraphArray)
assert sorted(group.node_count() for group in by_role) == [2, 3]
```

### From Neighborhoods

Expand neighborhoods around nodes:

```python
scope = g.nodes[[alice, bob, carol]]
neighborhoods = scope.neighborhood([alice, bob], hops=1)
assert len(neighborhoods) == 2
assert [item.node_count() for item in neighborhoods] == [2, 3]
```

### From Samplers

Custom samplers built with the Builder DSL return `SubgraphArray`:

```python
b = gr.builder("sample_2_1hop")
nodes = b.sample_nodes(count=2, seed=42)
nbh = b.neighbors(nodes, hops=1)
b.emit_subgraphs(nbh, mode="unified")

samples = g.view().sample(b.build_sampler())
assert isinstance(samples, gr.SubgraphArray)
assert len(samples) == 1
assert 2 <= samples[0].node_count() <= g.node_count()
```

---

## Accessing Elements

### Indexing

Access individual subgraphs by integer index. Neither collection supports slice indexing; use `collection.to_list()[:3]` for a Python list of the first three.

```python
first = components[0]
last = components[-1]
assert first.node_count() + last.node_count() == 5
```

### Iteration

Loop over subgraphs:

```python
stats = [(comp.node_count(), comp.edge_count()) for comp in components]
assert sorted(stats) == [(2, 1), (3, 2)]
```

### To List

Both collections support `to_list()`. General `SubgraphArray` also supports `collect()`.

```python
comp_list = components.to_list()
group_list = by_role.collect()
assert len(comp_list) == len(group_list) == 2
```

---

## Analyzing SubgraphArrays

### Summary Statistics

For a general `SubgraphArray`, use `summary()`. For component results, derive the statistics by iterating (see Size Analysis).

```python
summary = by_role.summary()
assert summary.nrows == 2
```

### Checking Contents

```python
assert len(components) > 0
assert not by_role.is_empty()
```

### Size Analysis

Analyze component sizes:

```python
sizes = [comp.node_count() for comp in components]
assert min(sizes) == 2
assert max(sizes) == 3
assert sum(sizes) / len(sizes) == 2.5
```

---

## Transformations

### SubgraphArray → Tables

Convert to tabular format:

```python
component_tables = components.table()  # A table per component
group_tables = by_role.table()
node_tables = by_role.nodes_table()
edge_tables = by_role.edges_table()

assert len(component_tables) == len(components)
assert len(group_tables) == len(node_tables) == len(edge_tables) == len(by_role)
```

### SubgraphArray → Graph

For a general `SubgraphArray`, `merge()` materializes the union of the selections as an independent graph. It does not add missing edges between the selected nodes.

```python
merged = by_role.merge()
assert merged.node_count() == g.node_count()
assert merged.edge_count() == 0  # Cross-role links were not in either group.
```

**Filtering components:** keep the specialized collection with `filter()`, or use a Python list. `ComponentsArray` does not offer `merge()`.

```python
large = components.filter(lambda component: component.node_count() > 2)
assert len(large) == 1
assert large[0].node_count() == 3
```

### Individual Subgraph → Graph

Convert a single subgraph to graph:

```python
largest = max(components, key=lambda comp: comp.node_count())
largest_graph = largest.to_graph()
largest_graph.add_node(name="NewNode")
assert largest_graph.node_count() == 4
assert largest.node_count() == 3
```

---

## Filtering and Sampling

### Sampling Subgraphs

Sample nodes within every component. The array retains one result per component;
this is not a random choice of one component.

```python
sample = components.sample(1)
assert len(sample) == len(components)
assert all(part.node_count() == 1 for part in sample)
```

### Filtering by Condition

Use list comprehension to filter:

```python
large_components = [comp for comp in components if comp.node_count() > 2]
assert [comp.node_count() for comp in large_components] == [3]
```

---

## Common Patterns

### Pattern 1: Find Largest Component

```python
largest = max(components, key=lambda comp: comp.node_count())
assert largest.node_count() == 3
assert largest.edge_count() == 2
largest_graph = largest.to_graph()
```

### Pattern 2: Component Size Distribution

```python
from collections import Counter

size_dist = Counter(comp.node_count() for comp in components)
assert size_dist == {2: 1, 3: 1}
```

### Pattern 3: Analyze Each Component

```python
results = [
    {"nodes": comp.node_count(), "edges": comp.edge_count()}
    for comp in components
]
assert sum(row["nodes"] for row in results) == g.node_count()
assert sum(row["edges"] for row in results) == g.edge_count()
```

### Pattern 4: Group Analysis

```python
mean_ages = {
    group.nodes["role"].to_list()[0]: group.nodes["age"].mean()
    for group in by_role
}
assert mean_ages == {"Engineer": 32, "Manager": 48}
```

### Pattern 5: Export Components Separately

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    for i, comp in enumerate(components):
        output = Path(folder) / f"component_{i}_nodes.csv"
        comp.nodes.table().to_csv(str(output))
        assert output.is_file()
```

### Pattern 6: Filter and Merge

This combines two overlapping neighborhood selections. The shared nodes and edge appear once in the merged graph.

```python
neighborhoods = g.view().neighborhood([alice, bob], hops=1)
merged_neighborhood = neighborhoods.merge()

assert merged_neighborhood.node_count() == 3
assert merged_neighborhood.edge_count() == 2
```

### Pattern 7: Neighborhood Analysis

```python
seeds = [alice, bob]
neighborhoods = g.view().neighborhood(seeds, hops=2)
counts = dict(zip(seeds, [part.node_count() for part in neighborhoods]))
assert counts == {alice: 3, bob: 3}
```

---

## Advanced Usage

### Delegation Chains

SubgraphArrays enable powerful chains:

```python
result = g.connected_components().sample(1).table()
assert len(result) == len(components)
```

### Combining with Subgraph Methods

Each element supports subgraph methods:

```python
for comp in components:
    assert len(comp.connected_components()) == 1
    adjacency = comp.adjacency_matrix()
    assert adjacency.shape == (comp.node_count(), comp.node_count())
    assert comp.sample(1, seed=42).node_count() == 1
```

---

## Performance Considerations

### Memory

Collections can share a captured state across several selections. Lazy access
does not mean later reads use the latest owner state. Keep the collection only
as long as you need its capture.

```python
owner = gr.Graph()
first = owner.add_node(status="old")
owner.add_node(status="other")
captured_components = owner.connected_components()
owner.set_node_attr(first, "status", "new")
captured_statuses = sorted(
    status
    for component in captured_components
    for status in component.nodes["status"].to_list()
)
assert captured_statuses == ["old", "other"]
```

### Iteration

Select or sample before producing owned tables or independent graphs when only
some components are needed. Read the [collection contracts](../api/subgrapharray.md)
and [immutable defaults](../api/default-immutable-views.md) for operations
that preserve the shared capture.

---

## Limitations

### Not a Standard Array

SubgraphArray is not a numpy array or list:

```python
first = components[0]
assert first.node_count() in {2, 3}
assert [part.node_count() for part in components] == [
    part.node_count() for part in components.to_list()
]
```

### Element Type

A collection yields individual subgraph selections. Related collection types do not necessarily expose the same collection operations.

```python
for component in components:
    assert isinstance(component, gr.Subgraph)
```

---

## Quick Reference

| Operation | `ComponentsArray` | `SubgraphArray` |
|-----------|-------------------|-----------------|
| Integer indexing, iteration, `len(arr)` | Yes | Yes |
| `arr.sample(k)` | Samples nodes in each component | Samples nodes in each selection |
| `arr.to_list()`, `arr.table()` | Yes | Yes |
| `arr.filter(predicate)` | Yes | Use a Python list comprehension |
| `arr.collect()`, `arr.summary()`, `arr.is_empty()` | Use list conversion, iteration or `len(arr)` | Yes |
| `arr.nodes_table()`, `arr.edges_table()` | Project individual components | Yes |
| `arr.merge()` | No | Yes |

---

## See Also

- **[SubgraphArray API Reference](../api/subgrapharray.md)**: Complete method reference
- **[Subgraphs Guide](subgraphs.md)**: Working with individual subgraphs
- **[Graph Core Guide](graph-core.md)**: Graph algorithms that return SubgraphArrays
- **[Accessors Guide](accessors.md)**: Grouping operations
- **[Arrays Guide](arrays.md)**: Other array types in Groggy
