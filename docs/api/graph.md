# Graph API Reference

**Type**: `groggy.Graph`

Ordinary Python mutations now publish checked versions automatically; `commit()`
labels the published state. See [automatic publication](automatic-publication.md)
for clocks, bulk boundaries and explicit `manual=True` compatibility.

---

## Overview

The core mutable graph object containing nodes, edges, and attributes.

**Primary Use Cases:**
- Building and modifying graph structures
- Running graph algorithms
- Querying and filtering graph data

**Related Objects:**
- `Subgraph`
- `GraphTable`
- `NodesAccessor`
- `EdgesAccessor`

---

<!-- BEGIN GENERATED CURRENT MEMBERS -->
## Complete Method Reference

This table lists current public members and their inspected or binding-supplied signatures. **Exposed** means the member exists; it does not certify every input, execution route or differentiation domain. Properties are read without parentheses unless a documented callable compatibility value is intended.

**Behavior and limits:** [Default immutable graph selections](default-immutable-views.md) · [Publishing writes](publishing-writes.md) · [Complete retained graph archives](graph-archives.md) · [Labels, relationship types and schema](kinds-schema.md).

Use the [capability matrix](capability-matrix.md) for verified support and test evidence, and the linked contracts for returns, effects and restrictions.

| Member and parameters | Kind | Availability |
| --- | --- | --- |
| `add_edge(self, /, source, target, uid_key=None, **kwargs)` | Method | Exposed |
| `add_edges(self, /, edges, node_mapping=None, uid_key=None, source=None, target=None, warm_cache=None)` | Method | Exposed |
| `add_graph(self, /, other)` | Method | Exposed |
| `add_node(self, /, node_id=None, **kwargs)` | Method | Exposed |
| `add_nodes(self, /, data, uid_key=None)` | Method | Exposed |
| `adjacency_list(self, /)` | Method | Exposed |
| `aggregate(self, /, attribute, operation, target=None, _node_ids=None)` | Method | Exposed |
| `all_edge_attribute_names(self, /)` | Method | Exposed |
| `all_node_attribute_names(self, /)` | Method | Exposed |
| `allocated_entity_for_external_id(self, /, external_id)` | Method | Exposed |
| `apply(self, algorithm_or_pipeline, persist=True, return_profile=False, *, atomic=False)` | Method | Exposed |
| `apply_batch(self, /, batch, expected_state, message, author, *, schema=None, expected_coordinate=None)` | Method | Exposed |
| `apply_view_batch(self, /, view, batch, message, author, *, schema=None)` | Method | Exposed |
| `automatic_publication` | Property | Exposed |
| `bfs(self, /, start, max_depth=None, inplace=None, attr_name=None, *, max_nodes=None, target=None)` | Method | Exposed |
| `branches(self, /)` | Method | Exposed |
| `build_effective_index(self, /, *, legacy_times=None, group_sources=None)` | Method | Exposed |
| `build_group_index(self, /)` | Method | Exposed |
| `build_index(self, /, *, node_properties=Ellipsis, edge_properties=Ellipsis, topology=True)` | Method | Exposed |
| `build_temporal_index(self, /)` | Method | Exposed |
| `calculate_similarity(self, /, other, metric='jaccard')` | Method | Exposed |
| `check_integrity(self, /)` | Method | Exposed |
| `checkout_branch(self, /, branch_name)` | Method | Exposed |
| `checkpoint(self, /, message, author, *, expected_state=None, schema=None, expected_coordinate=None)` | Method | Exposed |
| `checkpoints(self, /)` | Method | Exposed |
| `child_meta_nodes(self, /)` | Method | Exposed |
| `clustering_coefficient(self, /, node_id=None)` | Method | Exposed |
| `collapse(self, /, aggregations)` | Method | Exposed |
| `combine_embeddings(self, /, matrices, strategy='interleave', chunk_size=1, weights=None)` | Method | Exposed |
| `commit(self, /, message, author)` | Method | Exposed |
| `commit_history(self, /)` | Method | Exposed |
| `compact_pool(self, /, *, reclaim_unreferenced=False)` | Method | Exposed |
| `configuration(self, /)` | Method | Exposed |
| `connected_components(self, /)` | Method | Exposed |
| `connected_view(self, /)` | Method | Exposed |
| `contains_edge(self, /, edge)` | Method | Exposed |
| `contains_node(self, /, node)` | Method | Exposed |
| `create_branch(self, /, branch_name)` | Method | Exposed |
| `create_evidence(self, /, source, *, attrs=None, expected_state=None, effective_at=None)` | Method | Exposed |
| `create_meta_node(self, /, group, *, attrs=None, effective_at=None)` | Method | Exposed |
| `current_state_id` | Property | Exposed |
| `degree(self, /, nodes=None, *, full_graph=False)` | Method | Exposed |
| `density(self, /)` | Method | Exposed |
| `dfs(self, /, start, max_depth=None, inplace=None, attr_name=None, *, max_nodes=None, target=None)` | Method | Exposed |
| `diff_commits(self, from, to)` | Method | Exposed |
| `edge_attribute_keys(self, /, edge_id)` | Method | Exposed |
| `edge_by_external_id(self, /, external_id, group_id=None)` | Method | Exposed |
| `edge_count(self, /)` | Method | Exposed |
| `edge_endpoints(self, /, edge)` | Method | Exposed |
| `edge_identity(self, /, id)` | Method | Exposed |
| `edge_ids` | Property | Exposed |
| `edge_relationship_type(self, /, edge)` | Method | Exposed |
| `edges` | Property | Exposed |
| `edges_table(self, /)` | Method | Exposed |
| `edges_with_relationship_type(self, /, kind)` | Method | Exposed |
| `entity_type(self, /)` | Method | Exposed |
| `experimental(self, /, method_name, *args, **_kwargs)` | Method | Exposed |
| `filter_edges(self, /, filter)` | Method | Exposed |
| `filter_nodes(self, /, filter)` | Method | Exposed |
| `finish_merge(self, /, outcome, *, effective_at=None, change_times=None, message='merge', author='writer', schema=None)` | Method | Exposed |
| `flat_embedding(self, /, embedding, iterations=800, learning_rate=0.03, edge_cohesion_weight=1.0, repulsion_weight=0.1, repulsion_power=1.5, spread_weight=0.05, radius_clip=0.98, seed=0)` | Method | Exposed |
| `gc_history(self, /)` | Method | Exposed |
| `get_edge_attr(self, /, edge, attr, default=None)` | Method | Exposed |
| `get_edge_attribute(self, /, edge_id, attr_name)` | Method | Exposed |
| `get_edge_attrs(self, /, edges, attrs)` | Method | Exposed |
| `get_node_attr(self, /, node, attr, default=None)` | Method | Exposed |
| `get_node_attribute(self, /, node_id, attr_name)` | Method | Exposed |
| `get_node_attrs(self, /, nodes, attrs)` | Method | Exposed |
| `get_node_mapping(self, /, uid_key, return_inverse=False)` | Method | Exposed |
| `group_by(self, /, attribute, aggregation_attr, operation)` | Method | Exposed |
| `group_nodes_by_attribute(self, /, attribute, aggregation_attr, operation)` | Method | Exposed |
| `has_edge(self, /, edge_id)` | Method | Exposed |
| `has_edge_attribute(self, /, edge_id, attr_name)` | Method | Exposed |
| `has_edge_between(self, /, source, target)` | Method | Exposed |
| `has_meta_nodes(self, /)` | Method | Exposed |
| `has_node(self, /, node_id)` | Method | Exposed |
| `has_node_attribute(self, /, node_id, attr_name)` | Method | Exposed |
| `has_path(self, /, source, target)` | Method | Exposed |
| `has_uncommitted_changes(self, /)` | Method | Exposed |
| `hierarchy_level(self, /)` | Method | Exposed |
| `historical_view(self, /, commit_id)` | Method | Exposed |
| `in_degree(self, /, nodes=None, *, full_graph=False)` | Method | Exposed |
| `induced_subgraph(self, /, nodes)` | Method | Exposed |
| `initialize_source_identity(self, /)` | Method | Exposed |
| `intersect_with(self, /, other)` | Method | Exposed |
| `is_connected(self, /)` | Method | Exposed |
| `is_directed` | Property | Exposed |
| `is_edge_allocated(self, /, id)` | Method | Exposed |
| `is_empty(self, /)` | Method | Exposed |
| `is_node_allocated(self, /, id)` | Method | Exposed |
| `is_undirected` | Property | Exposed |
| `laplacian_matrix(self, /, normalized=None)` | Method | Exposed |
| `load_archive(path)` | Static method | Exposed |
| `load_from_path(path, *, manual=False)` | Static method | Exposed |
| `merge_with(self, /, other)` | Method | Exposed |
| `meta_nodes(self, /)` | Method | Exposed |
| `neighborhood(self, /, center_nodes, radius=None, max_nodes=None)` | Method | Exposed |
| `neighbors(self, /, nodes=None)` | Method | Exposed |
| `neighbors_at_commit(self, /, node_ids, commit_id)` | Method | Exposed |
| `neighbors_in_window(self, /, node_id, start_commit, end_commit)` | Method | Exposed |
| `node_attr_history(self, /, node_id, attr, from_commit, to_commit)` | Method | Exposed |
| `node_attribute_keys(self, /, node_id)` | Method | Exposed |
| `node_by_external_id(self, /, external_id, group_id=None)` | Method | Exposed |
| `node_count(self, /)` | Method | Exposed |
| `node_identity(self, /, id)` | Method | Exposed |
| `node_ids` | Property | Exposed |
| `node_labels(self, /, node)` | Method | Exposed |
| `nodes` | Property | Exposed |
| `nodes_with_label(self, /, label)` | Method | Exposed |
| `optimize(self, /)` | Method | Exposed |
| `out_degree(self, /, nodes=None, *, full_graph=False)` | Method | Exposed |
| `parent_meta_node(self, /)` | Method | Exposed |
| `pin_legacy_group(self, /, group, source)` | Method | Exposed |
| `prepare_merge(self, /, right, *, base=None, expected_state=None, expected_coordinate=None)` | Method | Exposed |
| `preview_purge(self, /)` | Method | Exposed |
| `prune_branch(self, /, name)` | Method | Exposed |
| `publication_metadata(self, /, state_id)` | Method | Exposed |
| `publish_upsert_edges(self, /, rows, expected_state, *, author='upsert', uid_key='external_id', schema=None, effective_at=None, expected_coordinate=None)` | Method | Exposed |
| `publish_upsert_nodes(self, /, rows, expected_state, *, author='upsert', uid_key='external_id', schema=None, effective_at=None, expected_coordinate=None)` | Method | Exposed |
| `purge_unreferenced(self, /)` | Method | Exposed |
| `query(self, /)` | Method | Exposed |
| `read_view(self, /)` | Method | Exposed |
| `read_view_at(self, /, effective_at, *, recorded_by=None, legacy_times=None, group_sources=None)` | Method | Exposed |
| `remove_edge(self, /, edge)` | Method | Exposed |
| `remove_edges(self, /, edges)` | Method | Exposed |
| `remove_node(self, /, node)` | Method | Exposed |
| `remove_nodes(self, /, nodes)` | Method | Exposed |
| `reset_hard(self, /)` | Method | Exposed |
| `resolve_string_id_to_node(self, /, string_id, uid_key)` | Method | Exposed |
| `restore_state(self, /, state, *, mode, expected_state=None, effective_at=None, change_times=None, message='restore', author='writer', schema=None, expected_coordinate=None)` | Method | Exposed |
| `retain_group(self, /, source, kind='group')` | Method | Exposed |
| `reverse_edges(self, /, edges, *, effective_at=None)` | Method | Exposed |
| `sample(self, /, k, *, seed=None)` | Method | Exposed |
| `save_archive(self, /, path)` | Method | Exposed |
| `save_to_path(self, /, path)` | Method | Exposed |
| `set_edge_attr(self, /, edge, attr, value)` | Method | Exposed |
| `set_edge_attrs(self, /, attrs_dict)` | Method | Exposed |
| `set_edge_endpoints(self, /, edge, source, target, *, effective_at=None)` | Method | Exposed |
| `set_edge_endpoints_bulk(self, /, rows, *, effective_at=None)` | Method | Exposed |
| `set_edge_external_id(self, /, edge, external_id)` | Method | Exposed |
| `set_edge_relationship_type(self, /, edge, kind=None)` | Method | Exposed |
| `set_node_attr(self, /, node, attr, value)` | Method | Exposed |
| `set_node_attrs(self, /, attrs_dict)` | Method | Exposed |
| `set_node_external_id(self, /, node, external_id)` | Method | Exposed |
| `set_node_labels(self, /, node, labels)` | Method | Exposed |
| `shortest_path(self, /, source, target, weight_attribute=None, inplace=None, attr_name=None, *, max_path_length=None, inplace_output='order')` | Method | Exposed |
| `shortest_path_subgraph(self, /, source, target)` | Method | Exposed |
| `snapshot_at_commit(self, /, commit_id, *, owned=False)` | Method | Exposed |
| `snapshot_at_timestamp(self, /, timestamp, *, owned=False)` | Method | Exposed |
| `source_id` | Property | Exposed |
| `spectral_embedding(self, /, dimensions, normalized=True, eigenvalue_threshold=1e-08, skip_nullspace=True)` | Method | Exposed |
| `subgraph_from_edges(self, /, edges)` | Method | Exposed |
| `subtract_from(self, /, other)` | Method | Exposed |
| `summary(self, /)` | Method | Exposed |
| `table(self, /)` | Method | Exposed |
| `to_edges(self, /)` | Method | Exposed |
| `to_graph(self, /)` | Method | Exposed |
| `to_matrix(self, /)` | Method | Exposed |
| `to_networkx(self, /, directed=None, include_attributes=True, node_attr_prefix='', edge_attr_prefix='')` | Method | Exposed |
| `to_nodes(self, /)` | Method | Exposed |
| `to_subgraph(self, /)` | Method | Exposed |
| `transition_matrix(self, /)` | Method | Exposed |
| `transitivity(self, /)` | Method | Exposed |
| `unset_edge_attr(self, /, edge_id, name)` | Method | Exposed |
| `unset_edge_attrs(self, /, columns)` | Method | Exposed |
| `unset_node_attr(self, /, node_id, name)` | Method | Exposed |
| `unset_node_attrs(self, /, columns)` | Method | Exposed |
| `upsert_edges(self, /, rows, uid_key='external_id')` | Method | Exposed |
| `upsert_nodes(self, /, rows, uid_key='external_id')` | Method | Exposed |
| `validate_schema(self, /, schema)` | Method | Exposed |
| `view(self, /)` | Method | Exposed |
| `viz` | Property | Exposed |
| `write_coordinate(self, /)` | Method | Exposed |
| `writer(self, /, *, author='writer', schema=None)` | Method | Exposed |

**Legacy name:** `neighborhood_statistics()` from the old table is not exported by the current Graph API.


<!-- END GENERATED CURRENT MEMBERS -->

---

## Detailed Method Reference

### Creation & Construction

#### `add_node(**attrs)`

Add a single node with optional attributes.

**Parameters:**
- `**attrs` (dict): Arbitrary keyword arguments become node attributes

**Returns:**
- `int`: The node ID

**Example:**
```python
g = gr.Graph()
n0 = g.add_node(name="Alice", age=29)
n1 = g.add_node(name="Bob", age=55)
print(f"Created nodes: {n0}, {n1}")  # 0, 1
```

**Notes:**
- Node IDs are auto-incrementing integers starting at 0
- All attribute values must be JSON-serializable
- Duplicate IDs are not allowed

---

#### `add_nodes(nodes_data)`

Add multiple nodes in bulk.

**Parameters:**
- `nodes_data` (list[dict]): List of dictionaries, each representing a node with its attributes

**Returns:**
- `list[int]`: List of created node IDs

**Example:**
```python
nodes = [
    {"name": "Alice", "age": 29},
    {"name": "Bob", "age": 55},
    {"name": "Carol", "age": 31}
]
ids = g.add_nodes(nodes)
print(ids)  # [0, 1, 2]
```

**Performance:**
- O(n) where n is number of nodes
- Much faster than individual `add_node()` calls
- Single FFI crossing for entire batch

---

#### `add_edge(source, target, **attrs)`

Add a single edge between two nodes.

**Parameters:**
- `source` (int): Source node ID
- `target` (int): Target node ID
- `**attrs` (dict): Optional edge attributes

**Returns:**
- `int`: The edge ID

**Example:**
```python
g = gr.Graph()
n0 = g.add_node(name="Alice")
n1 = g.add_node(name="Bob")
e = g.add_edge(n0, n1, weight=5.0, type="friend")
print(f"Created edge: {e}")  # 0
```

**Raises:**
- `ValueError`: If source or target node doesn't exist

**Notes:**
- Edge IDs are auto-incrementing starting at 0
- Self-loops are allowed
- Multiple edges between same nodes are allowed

---

#### `add_edges(edges_data)`

Add multiple edges in bulk.

**Parameters:**
- `edges_data` (list[tuple | dict]): List of (source, target) tuples or dicts with 'source', 'target', and optional attributes

**Returns:**
- `list[int]`: List of created edge IDs (implementation-dependent)

**Example:**
```python
# As tuples
edges = [(0, 1), (1, 2), (0, 2)]
g.add_edges(edges)

# With attributes
edges = [
    {"source": 0, "target": 1, "weight": 5.0},
    {"source": 1, "target": 2, "weight": 2.0}
]
g.add_edges(edges)
```

**Performance:**
- O(m) where m is number of edges
- Significantly faster than individual `add_edge()` calls

---

### Queries & Inspection

#### `node_count()`

Get the number of nodes in the graph.

**Returns:**
- `int`: Number of nodes

**Example:**
```python
g = gr.generators.karate_club()
print(g.node_count())  # 34
```

**Performance:** O(1)

---

#### `edge_count()`

Get the number of edges in the graph.

**Returns:**
- `int`: Number of edges

**Example:**
```python
g = gr.generators.karate_club()
print(g.edge_count())  # 78
```

**Performance:** O(1)

---

#### `contains_node(node_id)` / `has_node(node_id)`

Check if a node exists in the graph.

**Parameters:**
- `node_id` (int): Node ID to check

**Returns:**
- `bool`: True if node exists

**Example:**
```python
g = gr.Graph()
n = g.add_node(name="Alice")
print(g.has_node(n))     # True
print(g.has_node(999))   # False
```

**Notes:** Both methods are aliases with identical behavior

---

#### `contains_edge(edge_id)` / `has_edge(edge_id)`

Check if an edge exists in the graph.

**Parameters:**
- `edge_id` (int): Edge ID to check

**Returns:**
- `bool`: True if edge exists

**Example:**
```python
g = gr.Graph()
n0, n1 = g.add_node(), g.add_node()
e = g.add_edge(n0, n1)
print(g.has_edge(e))    # True
print(g.has_edge(999))  # False
```

---

#### `has_node_attribute(attr_name)`

Check if any node has the specified attribute.

**Parameters:**
- `attr_name` (str): Attribute name to check

**Returns:**
- `bool`: True if at least one node has this attribute

**Example:**
```python
g = gr.Graph()
g.add_node(name="Alice", age=29)
g.add_node(name="Bob")  # No age
print(g.has_node_attribute("age"))   # True
print(g.has_node_attribute("city"))  # False
```

---

#### `has_edge_attribute(attr_name)`

Check if any edge has the specified attribute.

**Parameters:**
- `attr_name` (str): Attribute name to check

**Returns:**
- `bool`: True if at least one edge has this attribute

**Example:**
```python
g = gr.Graph()
n0, n1 = g.add_node(), g.add_node()
g.add_edge(n0, n1, weight=5.0)
print(g.has_edge_attribute("weight"))  # True
print(g.has_edge_attribute("type"))    # False
```

---

#### `node_ids()`

Get all node IDs as an array.

**Returns:**
- `NumArray`: Array of all node IDs

**Example:**
```python
g = gr.Graph()
g.add_nodes([{}, {}, {}])
ids = g.node_ids()
print(ids.to_list())  # [0, 1, 2]
```

**Performance:** O(n)

---

#### `edge_ids()`

Get all edge IDs as an array.

**Returns:**
- `NumArray`: Array of all edge IDs

**Example:**
```python
g = gr.Graph()
n0, n1, n2 = g.add_nodes([{}, {}, {}])
g.add_edge(n0, n1)
g.add_edge(n1, n2)
ids = g.edge_ids()
print(ids.to_list())  # [0, 1]
```

**Performance:** O(m)

---

#### `get_node_attr(node_id, attr_name)`

Get a single attribute value from a node.

**Parameters:**
- `node_id` (int): Node ID
- `attr_name` (str): Attribute name

**Returns:**
- `Any`: Attribute value (type varies)

**Example:**
```python
g = gr.Graph()
n = g.add_node(name="Alice", age=29)
name = g.get_node_attr(n, "name")
age = g.get_node_attr(n, "age")
print(name, age)  # Alice 29
```

**Raises:**
- `KeyError`: If node doesn't exist or doesn't have that attribute

---

#### `get_edge_attr(edge_id, attr_name)`

Get a single attribute value from an edge.

**Parameters:**
- `edge_id` (int): Edge ID
- `attr_name` (str): Attribute name

**Returns:**
- `Any`: Attribute value

**Example:**
```python
g = gr.Graph()
n0, n1 = g.add_node(), g.add_node()
e = g.add_edge(n0, n1, weight=5.0)
weight = g.get_edge_attr(e, "weight")
print(weight)  # 5.0
```

**Raises:**
- `KeyError`: If edge doesn't exist or doesn't have that attribute

---

#### `all_node_attribute_names()`

Get all attribute names used by any node.

**Returns:**
- `list[str]`: List of unique attribute names

**Example:**
```python
g = gr.Graph()
g.add_node(name="Alice", age=29)
g.add_node(name="Bob", city="NYC")
attrs = g.all_node_attribute_names()
print(sorted(attrs))  # ['age', 'city', 'name']
```

---

#### `all_edge_attribute_names()`

Get all attribute names used by any edge.

**Returns:**
- `list[str]`: List of unique attribute names

**Example:**
```python
g = gr.Graph()
n0, n1, n2 = g.add_nodes([{}, {}, {}])
g.add_edge(n0, n1, weight=5.0)
g.add_edge(n1, n2, type="friend")
attrs = g.all_edge_attribute_names()
print(sorted(attrs))  # ['type', 'weight']
```

---

#### `edge_endpoints(edge_id)`

Get the source and target nodes of an edge.

**Parameters:**
- `edge_id` (int): Edge ID

**Returns:**
- `tuple[int, int]`: (source, target) node IDs

**Example:**
```python
g = gr.Graph()
n0, n1 = g.add_node(), g.add_node()
e = g.add_edge(n0, n1)
src, tgt = g.edge_endpoints(e)
print(f"{src} -> {tgt}")  # 0 -> 1
```

---

#### `density()`

Calculate graph density (ratio of actual to possible edges).

**Returns:**
- `float`: Density value between 0.0 and 1.0

**Example:**
```python
g = gr.generators.complete_graph(10)
print(g.density())  # 1.0

g = gr.generators.path_graph(10)
print(g.density())  # ~0.09 (9 edges, 45 possible)
```

**Formula:**
- Undirected: `2m / (n(n-1))`
- Directed: `m / (n(n-1))`

---

#### `is_empty()`

Check if graph has no nodes.

**Returns:**
- `bool`: True if graph has zero nodes

**Example:**
```python
g = gr.Graph()
print(g.is_empty())  # True
g.add_node()
print(g.is_empty())  # False
```

---

#### `is_connected()`

Check if graph is connected (all nodes reachable from any node).

**Returns:**
- `bool`: True if graph is connected

**Example:**
```python
g = gr.generators.path_graph(10)
print(g.is_connected())  # True

g.add_node()  # Isolated node
print(g.is_connected())  # False
```

**Performance:** O(V + E) - runs BFS internally

---

#### `is_directed()`

Check if graph is directed.

**Returns:**
- `bool`: True if directed

**Example:**
```python
g = gr.Graph(directed=True)
print(g.is_directed())  # True
```

---

#### `is_undirected()`

Check if graph is undirected.

**Returns:**
- `bool`: True if undirected

**Example:**
```python
g = gr.Graph()  # Default undirected
print(g.is_undirected())  # True
```

---

### Algorithms

#### `bfs(start)`

Breadth-first search from a starting node.

**Parameters:**
- `start` (int): Starting node ID

**Returns:**
- `Subgraph`: Subgraph containing all reachable nodes in BFS order

**Example:**
```python
g = gr.generators.karate_club()
reachable = g.bfs(start=0)
print(f"BFS from node 0 reached {reachable.node_count()} nodes")
```

**Performance:** O(V + E)

---

#### `dfs(start)`

Depth-first search from a starting node.

**Parameters:**
- `start` (int): Starting node ID

**Returns:**
- `Subgraph`: Subgraph containing all reachable nodes in DFS order

**Example:**
```python
g = gr.generators.karate_club()
reachable = g.dfs(start=0)
print(f"DFS from node 0 reached {reachable.node_count()} nodes")
```

**Performance:** O(V + E)

---

#### `shortest_path(source, target=None, weight=None)`

Find shortest path(s) from source node.

**Parameters:**
- `source` (int): Starting node ID
- `target` (int, optional): End node ID. If None, finds paths to all nodes
- `weight` (str, optional): Edge attribute to use as weight

**Returns:**
- `Subgraph`: Subgraph containing nodes on shortest paths

**Example:**
```python
# Unweighted shortest paths from node 0
paths = g.shortest_path(source=0)

# Weighted shortest path
g_weighted = gr.Graph()
# ... add edges with weight attribute ...
path = g_weighted.shortest_path(source=0, target=5, weight="weight")
```

**Performance:**
- Unweighted: O(V + E) via BFS
- Weighted: O((V + E) log V) via Dijkstra

---

#### `neighborhood(node, depth=1)`

Get k-hop neighborhood around a node.

**Parameters:**
- `node` (int): Center node ID
- `depth` (int): Number of hops (default 1)

**Returns:**
- `NeighborhoodResult` or `Subgraph`: Nodes within k hops

**Example:**
```python
# 2-hop neighborhood around node 0
nbh = g.neighborhood(node=0, depth=2)
print(f"2-hop neighborhood: {nbh.node_count()} nodes")
```

**Performance:** O(V + E) worst case, often much faster

---

### Transformations

#### `nodes`

Access nodes via NodesAccessor.

**Returns:**
- `NodesAccessor`: Accessor for node operations

**Example:**
```python
g = gr.generators.karate_club()

# Access via property
ages = g.nodes["age"]
young = g.nodes[g.nodes["age"] < 30]
first_five = g.nodes[:5]
```

**See:** [NodesAccessor API](nodesaccessor.md)

---

#### `edges`

Access edges via EdgesAccessor.

**Returns:**
- `EdgesAccessor`: Accessor for edge operations

**Example:**
```python
g = gr.generators.karate_club()

# Access via property
weights = g.edges["weight"]
heavy = g.edges[g.edges["weight"] > 5.0]
```

**See:** [EdgesAccessor API](edgesaccessor.md)

---

#### `table()`

Convert graph to tabular representation.

**Returns:**
- `GraphTable`: Table containing all graph data

**Example:**
```python
g = gr.generators.karate_club()
tbl = g.table()
print(tbl.head())

# Export to pandas
df = tbl.to_pandas()
```

**See:** [GraphTable API](graphtable.md)

---

#### `to_matrix()`

Convert graph to matrix representation.

**Returns:**
- `GraphMatrix`: Adjacency matrix

**Example:**
```python
g = gr.generators.karate_club()
A = g.to_matrix()
print(A.shape())  # (34, 34)
```

**Notes:** Alias for `adjacency_matrix()`

---

#### `laplacian_matrix()`

Get the graph Laplacian matrix.

**Returns:**
- `GraphMatrix`: Laplacian matrix (D - A)

**Example:**
```python
g = gr.generators.karate_club()
L = g.laplacian_matrix()

# Use for spectral methods
# eigenvalues, eigenvectors = scipy.linalg.eigh(L.data())
```

**Formula:** L = D - A, where D is degree matrix, A is adjacency

---

#### `to_networkx()`

Convert to NetworkX graph.

**Returns:**
- `networkx.Graph` or `networkx.DiGraph`: NetworkX representation

**Example:**
```python
import networkx as nx

g = gr.generators.karate_club()
G_nx = g.to_networkx()

# Use NetworkX algorithms
pagerank = nx.pagerank(G_nx)
```

---

### State Management

#### `remove_node(node_id)`

Remove a node and all its edges.

**Parameters:**
- `node_id` (int): Node ID to remove

**Returns:**
- `None`

**Example:**
```python
g = gr.Graph()
n = g.add_node(name="Alice")
g.remove_node(n)
print(g.node_count())  # 0
```

**Notes:** Also removes all edges connected to this node

---

#### `remove_edge(edge_id)`

Remove an edge.

**Parameters:**
- `edge_id` (int): Edge ID to remove

**Returns:**
- `None`

**Example:**
```python
g = gr.Graph()
n0, n1 = g.add_node(), g.add_node()
e = g.add_edge(n0, n1)
g.remove_edge(e)
print(g.edge_count())  # 0
```

---

### Filtering

#### `filter_nodes(condition)`

Filter to subgraph containing only matching nodes.

**Parameters:**
- `condition`: Node filter condition

**Returns:**
- `Subgraph`: Filtered subgraph

**Example:**
```python
g = gr.generators.karate_club()
young = g.filter_nodes(lambda n: g.get_node_attr(n, "age") < 30)
```

**Notes:** Prefer using `g.nodes[condition]` syntax

---

#### `filter_edges(condition)`

Filter to subgraph containing only matching edges.

**Parameters:**
- `condition`: Edge filter condition

**Returns:**
- `Subgraph`: Filtered subgraph

**Example:**
```python
g = gr.Graph()
# ... build graph with edge weights ...
heavy = g.filter_edges(lambda e: g.get_edge_attr(e, "weight") > 5.0)
```

**Notes:** Prefer using `g.edges[condition]` syntax

---

### Version Control

#### `commit(message="")`

Create a commit snapshot of current graph state.

**Parameters:**
- `message` (str, optional): Commit message

**Returns:**
- `int`: Commit ID

**Example:**
```python
g = gr.Graph()
g.add_nodes([{}, {}, {}])
commit_id = g.commit("Added initial nodes")
print(f"Commit: {commit_id}")
```

---

#### `commit_history()`

Get list of all commits.

**Returns:**
- `list`: List of commit records

**Example:**
```python
g = gr.Graph()
g.add_node()
g.commit("First")
g.add_node()
g.commit("Second")

history = g.commit_history()
print(f"{len(history)} commits")
```

---

#### `branches()`

Get list of all branches.

**Returns:**
- `list[str]`: Branch names

**Example:**
```python
g = gr.Graph()
g.create_branch("experiment")
print(g.branches())  # ['main', 'experiment']
```

---

#### `has_uncommitted_changes()`

Check if graph has uncommitted changes.

**Returns:**
- `bool`: True if there are uncommitted changes

**Example:**
```python
g = gr.Graph()
g.add_node()
print(g.has_uncommitted_changes())  # True
g.commit("Save")
print(g.has_uncommitted_changes())  # False
```

---

## Additional Methods

**Note:** The following methods are available but less commonly used. See method table above for complete list.

- `aggregate()` - Aggregate node/edge attributes
- `group_by()` / `group_nodes_by_attribute()` - Group nodes by attribute values
- `get_node_mapping()` - Get internal node ID mapping
- `view()` - Create a view of the graph

For full details on these methods, see the [User Guide](../guide/graph-core.md) or explore via `help(Graph)` in Python.

---

## Object Transformations

`Graph` can transform into:

- **Graph → Subgraph**: `g.nodes[condition]`, `g.subgraph(nodes=[...])`
- **Graph → GraphTable**: `g.table()`
- **Graph → NodesAccessor**: `g.nodes`
- **Graph → EdgesAccessor**: `g.edges`
- **Graph → ComponentsArray**: `g.connected_components()`

See [Object Transformation Graph](../concepts/connected-views.md) for complete delegation chains.

---

## See Also

- **[User Guide](../guide/graph-core.md)**: Comprehensive tutorial and patterns
- **[Architecture](../concepts/architecture.md)**: How Graph works internally
- **[Object Transformations](../concepts/connected-views.md)**: Delegation chains
#### `add_graph(other)`

Add Graph.

**Parameters:**
- `other`: other

**Returns:**
- `None`: Return value

**Example:**
```python
obj.add_graph(other=...)
```

---

#### `aggregate()`

Aggregate.

**Returns:**
- `AggregationResult`: Return value

**Example:**
```python
obj.aggregate()
```

---

#### `checkout_branch()`

Checkout Branch.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.checkout_branch()
```

---

#### `create_branch()`

Create Branch.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.create_branch()
```

---

#### `edge_attribute_keys()`

Edge Attribute Keys.

**Returns:**
- `list`: Return value

**Example:**
```python
obj.edge_attribute_keys()
```

---

#### `edges()`

Edges.

**Returns:**
- `EdgesAccessor`: Return value

**Example:**
```python
obj.edges()
```

---

#### `get_edge_attrs()`

Get Edge Attrs.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.get_edge_attrs()
```

---

#### `get_node_attrs()`

Get Node Attrs.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.get_node_attrs()
```

---

#### `get_node_mapping()`

Get Node Mapping.

**Returns:**
- `dict`: Return value

**Example:**
```python
obj.get_node_mapping()
```

---

#### `group_by()`

Group By.

**Returns:**
- `GroupedAggregationResult`: Return value

**Example:**
```python
obj.group_by()
```

---

#### `group_nodes_by_attribute()`

Group Nodes By Attribute.

**Returns:**
- `GroupedAggregationResult`: Return value

**Example:**
```python
obj.group_nodes_by_attribute()
```

---

#### `has_edge()`

Has Edge.

**Returns:**
- `bool`: Return value

**Example:**
```python
obj.has_edge()
```

---

#### `has_node()`

Has Node.

**Returns:**
- `bool`: Return value

**Example:**
```python
obj.has_node()
```

---

#### `historical_view()`

Historical View.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.historical_view()
```

---

#### `neighbors()`

Neighbors.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.neighbors()
```

---

#### `node_attribute_keys()`

Node Attribute Keys.

**Returns:**
- `list`: Return value

**Example:**
```python
obj.node_attribute_keys()
```

---

#### `nodes()`

Nodes.

**Returns:**
- `NodesAccessor`: Return value

**Example:**
```python
obj.nodes()
```

---

#### `remove_edges()`

Remove Edges.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.remove_edges()
```

---

#### `remove_nodes()`

Remove Nodes.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.remove_nodes()
```

---

#### `resolve_string_id_to_node()`

Resolve String Id To Node.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.resolve_string_id_to_node()
```

---

#### `set_edge_attr()`

Set Edge Attr.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.set_edge_attr()
```

---

#### `set_edge_attrs()`

Set Edge Attrs.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.set_edge_attrs()
```

---

#### `set_node_attr()`

Set Node Attr.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.set_node_attr()
```

---

#### `set_node_attrs()`

Set Node Attrs.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.set_node_attrs()
```

---

#### `transition_matrix()`

Transition Matrix.

**Returns:**
- `None`: Return value

**Example:**
```python
obj.transition_matrix()
```

---

#### `view()`

View.

**Returns:**
- `Subgraph`: Return value

**Example:**
```python
obj.view()
```

---


Durable checked writes: [binary transaction journal and recovery](durable-storage.md).
