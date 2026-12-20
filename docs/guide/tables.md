# Working with Tables

A graph table is an owned tabular projection. It can retain a captured source
and exact row IDs for supported transformations and explicit writeback, but
later graph edits do not change an existing table.

## Table Types in Groggy

Run this setup before the examples below. `GraphTable` holds node and edge
tables; `NodesTable` and `EdgesTable` wrap a `BaseTable` for tabular operations.

```python
from groggy import Graph, GraphTable

g = Graph(directed=True)
alice, bob, carol = g.add_nodes([
    {"name": "Alice", "team": "red", "score": 2},
    {"name": "Bob", "team": "blue", "score": 4},
    {"name": "Carol", "team": "red", "score": 6},
])
ab, bc = g.add_edges([(alice, bob, {"weight": 1.5}), (bob, carol, {"weight": 2.5})])
table = g.table()
assert table.shape()["nodes"][0] == 3
assert table.shape()["edges"][0] == 2
```

## GraphTable: Complete Graph View

### Accessing Nodes and Edges

`table.nodes` and `table.edges` are properties. In a mixed table from
`graph.table()`, both components share one captured source. Separate calls to
`graph.nodes.table()` and `graph.edges.table()` are separate captures.

```python
nodes = table.nodes
edges = table.edges
assert nodes.base_table().source_entity_ids == [alice, bob, carol]
assert edges.base_table().source_entity_ids == [ab, bc]
```

### Converting Back to Graph

`to_graph()` materializes a new owner with fresh IDs allocated from table
row order. Pass `directed=True` when direction is required. This is not
restoration of the source's branches or retained history.

```python
independent = table.to_graph(directed=True)
assert independent.is_directed
assert independent.edge_count() == 2
assert independent.get_node_attr(0, "name") == "Alice"
```

## NodesTable: Node Data

### Selecting Columns

Use the structural IDs to identify rows. Sorting and projection can change
row positions, so do not join results back to graph entities by position.

```python
rows = table.nodes.base_table()
selected = rows.select(["node_id", "name"]).sort_by("name")
assert selected["name"].to_list() == ["Alice", "Bob", "Carol"]
assert selected["node_id"].to_list() == [alice, bob, carol]
```

### Grouping

```python
summary = table.nodes.base_table().group_by_agg(["team"], {"score": "sum"})
totals = dict(zip(summary["team"].to_list(), summary["score"].to_list()))
assert totals == {"red": 8, "blue": 4}
```

## EdgesTable: Edge Data

### Edge Endpoints

```python
rows = table.edges.base_table()
assert rows["edge_id"].to_list() == [ab, bc]
assert list(zip(rows["source"].to_list(), rows["target"].to_list())) == [
    (alice, bob), (bob, carol),
]
```

## Exporting Tables

### To pandas

`table.nodes.to_pandas()` and `table.edges.to_pandas()` require pandas. The
DataFrames are external values and do not preserve graph writeback authority.
See [interoperability](integration.md#pandas-integration) for a complete example.

### To CSV

CSV is useful for interchange, not a typed graph backup. For example, a
numeric-looking string can be inferred as a number when read back.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from groggy import BaseTable

with TemporaryDirectory() as directory:
    path = str(Path(directory) / "nodes.csv")
    table.nodes.base_table().to_csv(path)
    imported = BaseTable.from_csv(path)
    assert imported["name"].to_list() == ["Alice", "Bob", "Carol"]
```

### To Parquet

For a pandas-based export, convert the chosen component with `to_pandas()`
and use pandas' Parquet support with a suitable optional engine. Do not
assume arbitrary property types round-trip unchanged.

## Graph Bundles

A v3 bundle writes typed node and edge tables as `bundle.cbor` within the
destination directory. It does not store the source graph's history, branches,
or writeback authority. Use a graph archive or journal for those storage
requirements.

```python
with TemporaryDirectory() as directory:
    table.save_bundle(directory)
    assert GraphTable.verify_bundle(directory)["checksum_verified"]
    loaded = GraphTable.load_bundle(directory)
    assert loaded.nodes.base_table()["name"].to_list() == ["Alice", "Bob", "Carol"]
```

## Common Patterns

### Write back specific columns

Use a sourced table when you want to attach derived attributes to the original
graph. Choose the columns explicitly; verify or resolve entity identity before
writing imported rows. This example writes a new node property without
modifying the held table.

```python
head = g.current_state_id
annotated = table.nodes.with_attributes("priority", {alice: 3, bob: 1, carol: 1})
result = GraphTable(annotated, table.edges).update_source_graph(
    g, node_columns=["priority"], edge_columns=[],
)
assert result["state_id"] == head + 1
assert g.get_node_attr(alice, "priority") == 3
assert "priority" not in table.nodes.base_table().columns
```

## See Also

- [Source-bound exports](../api/legacy-table-exports.md) and [writeback](../api/table-writeback.md)
- [Row operations](../api/table-row-operations.md), [interchange](../api/table-interchange.md), and [typed bundles](../api/graph-table-bundles.md)
- [Storage and recovery](../api/topics/storage.md)
