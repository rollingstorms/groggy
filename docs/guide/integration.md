# Interoperability

Groggy owns graph state; analysis libraries consume exports. Choose the unit
you need to move: tables for rows and attributes, matrices for numerical work,
and archives or journals for recoverable graph state. pandas and NumPy in the
examples are separate optional dependencies.

## pandas Integration

### Graph to DataFrame

Use the structural ID columns, not the DataFrame index, to join the exported
data. A DataFrame is an external copy, not a live graph view or an authorized
graph writeback record.

```python
from groggy import Graph

g = Graph(directed=True)
a = g.add_node(label="start")
b = g.add_node(label="end")
g.add_edge(a, b, weight=1.5)

table = g.table()
nodes = table.nodes.to_pandas()
edges = table.edges.to_pandas()
assert set(nodes["node_id"]) == {a, b}
assert list(edges[["source", "target"]].itertuples(index=False, name=None)) == [(a, b)]
```

### DataFrame to Graph

Build tables from aligned columns and supply stable source identifiers. This
example uses integers as input identities. The new graph gets its own fresh
IDs rather than adopting the DataFrame index or those input identities.

```python
import pandas as pd
from groggy import BaseTable, EdgesTable, GraphTable, NodesTable

node_rows = pd.DataFrame({"node_id": [10, 20], "label": ["start", "end"]})
edge_rows = pd.DataFrame({
    "edge_id": [7], "source": [10], "target": [20], "weight": [1.5],
})

nodes = NodesTable.from_base_table(BaseTable.from_dict(node_rows.to_dict("list")))
edges = EdgesTable.from_base_table(BaseTable.from_dict(edge_rows.to_dict("list")))
g = GraphTable(nodes, edges).to_graph(directed=True)
assert g.is_directed and g.node_count() == 2 and g.edge_count() == 1
assert g.edge_endpoints(0) == (0, 1)
```

Normalize missing values and unsupported library-specific objects before
import. To apply computed attributes to an existing owner, use [explicit table
writeback](../api/table-writeback.md) rather than round-tripping the graph.

## NumPy Integration

### Matrices to NumPy

Keep the row and column labels alongside exported arrays; array position is not
an entity ID. The dense export materializes the chosen shape.

```python
import numpy as np
from groggy import Graph

g = Graph(directed=True)
a, b = g.add_nodes(2)
g.add_edge(a, b, weight=1.5)
matrix = g.view().adjacency_matrix(weight_attr="weight")
values = np.asarray(matrix.to_list())
assert matrix.row_labels == [f"node_{a}", f"node_{b}"]
assert values.shape == (2, 2)
assert values[0, 1] == 1.5
```

For SciPy, start with the [CSR contract](../api/matrix-csr.md) and transfer the
buffers deliberately rather than densifying. Keep dtype, shape, and axes
explicit when handing features to scikit-learn or PyTorch. Groggy does not make
a general zero-copy, GPU, or external autograd integration guarantee; see the
[neural primitives guide](neural.md).

## NetworkX Integration

If you build an adapter, map external node keys to the IDs returned by
`add_node()`. Do not use arbitrary NetworkX keys directly as Groggy IDs. When
exporting in the opposite direction, choose a directed or undirected graph
explicitly and use a multigraph if parallel edges must survive. Preserve the
edge identifier separately if downstream results need to refer to individual
edge instances. A materialized adjacency matrix cannot recover every parallel
edge, because entries combine their contributions.

## File Format Integration

| Need | Use |
| --- | --- |
| Rows for another tool | CSV or plain JSON; optional pandas/Parquet export |
| Typed node and edge tables | `graph.table().save_bundle(directory)` and `GraphTable.load_bundle(directory)` |
| Recoverable graph state with retained history | `Graph.save_archive(path)` and `Graph.load_archive(path)` |
| Ongoing single-writer recovery | A journal-backed `DurableGraph` |

CSV and plain JSON are interchange formats, not round-trip storage for every
logical property type. See [table interchange](../api/table-interchange.md),
[table bundles](../api/graph-table-bundles.md), and [storage](../api/topics/storage.md)
for format and platform boundaries.
