# Appendix A: Glossary

A vocabulary guide for the public graph model, analysis tools and retained history.

---

The short Python fragments use an existing graph named `g` with the indicated
attributes. For runnable setup, start with the [quickstart](../quickstart.md).

## Core Concepts

### Graph
The main data structure in Groggy representing a network of nodes and edges. A Graph maintains both the **graph structure** (topology) and **graph signal** (attributes) in a columnar storage system. Implemented as a thin Python wrapper over Rust core data structures.

**See:** [Graph API](../api/graph.md), [Graph Core Guide](../guide/graph-core.md)

### Node
An entity in the graph, also called a vertex. Nodes can have arbitrary attributes stored in the columnar pool. Identified by a unique `NodeId`.

**Related:** Edge, NodeId, Attribute

### Edge
A connection between two nodes. Edges can be directed or undirected and can have arbitrary attributes. Identified by a unique `EdgeId`.

**Related:** Node, EdgeId, Directed Graph, Undirected Graph

### NodeId
Integer identifier for a node. Used to reference nodes when creating edges and querying the graph.

**Type:** Python integer (Rust: `usize`). IDs belong to their graph, not to a global namespace.

### EdgeId
Integer identifier for an edge. Used to reference edges in queries and operations.

**Type:** Python integer (Rust: `usize`). IDs belong to their graph, not to a global namespace.

---

## Graph Types

### Directed Graph
A graph where edges go from a source node to a target node. Request it with `Graph(directed=True)`.

**Example:** Social network following relationships, web page links, dependency graphs

### Undirected Graph
A graph where edges have no direction. This is the default for `Graph()`.

**Example:** Friendships, physical proximity, collaboration networks

### Weighted Graph
A graph where edges (or nodes) have numerical weights representing strength, cost, distance, or other metrics.

**Related:** Attribute, NumArray

### Multigraph
A graph that allows distinct edge instances between the same pair of nodes. Parallel edges have distinct IDs and can hold different properties.

---

## Views and Substructures

### Subgraph
A selection of nodes and/or edges. Default subgraphs read their captured topology and properties. The capture does not follow later edits, and its readable data does not depend on keeping the working owner alive. Explicit checked writeback, where supported, targets the owner without changing the captured selection.

**See:** [Subgraph API](../api/subgraph.md), [Subgraphs Guide](../guide/subgraphs.md)

**Related:** View, Induced Subgraph, Filter

### Induced Subgraph
A subgraph containing a specified set of nodes and all edges between those nodes in the parent graph.

**Example:**
```python
induced = g.nodes[[alice_id, bob_id]]  # Existing IDs, with their internal edges
```

### View
A read of graph data at a captured source. Derived selections preserve that source. Holding a view can keep backing data alive; a view is not a promise of zero allocations. An explicit connected view has different behavior.

**See:** [Views and ownership](../concepts/views-and-ownership.md) and [default immutable selections](../api/default-immutable-views.md).

**Related:** Materialization, Lazy Evaluation

### SubgraphArray
A collection of Subgraph objects, typically the result of graph algorithms like connected components or community detection. Supports delegation chains for batch operations.

**See:** [SubgraphArray API](../api/subgrapharray.md), [Subgraph Arrays Guide](../guide/subgraph-arrays.md)

---

## Accessors

### NodesAccessor
The `g.nodes` accessor providing node-level operations and queries. Enables filtering nodes, accessing attributes, and creating node-based subgraphs.

**Access Pattern:** `g.nodes[condition]` or `g.nodes["attribute"]`

**See:** [NodesAccessor API](../api/nodesaccessor.md), [Accessors Guide](../guide/accessors.md)

### EdgesAccessor
The `g.edges` accessor providing edge-level operations and queries. Enables filtering edges, accessing attributes, and creating edge-based subgraphs.

**Access Pattern:** `g.edges[condition]` or `g.edges["attribute"]`

**See:** [EdgesAccessor API](../api/edgesaccessor.md), [Accessors Guide](../guide/accessors.md)

---

## Data Structures

### Attribute
Data attached to nodes or edges. Attributes are stored separately from the graph structure in a columnar pool for efficient bulk operations.

**Key Concept:** Nodes and edges only **point to** attributes; they never store them directly.

**Example:**
```python
g.add_node(name="Alice", age=29, role="Engineer")
# name, age, role are attributes
```

### Columnar Storage
Storage architecture where each attribute is stored as a separate column (array) rather than row-wise. Enables efficient bulk operations and SIMD optimization.

**Benefits:**
- Cache-friendly access patterns
- Efficient filtering and aggregation
- Optimal for machine learning workflows

**Related:** GraphPool, Attribute

### GraphSpace
The active state of the graph - which nodes and edges are currently alive. Part of the core Rust implementation.

**Related:** GraphPool, HistoryForest

### GraphPool
The flyweight pool containing all node and edge attributes in columnar format. Part of the core Rust implementation.

**Related:** GraphSpace, Columnar Storage

### HistoryForest
Git-like version control system for graphs, enabling time-travel queries and branching. Part of the core Rust implementation.

**Related:** State, Branch, Version Control

---

## Tables

### GraphTable
Unified tabular view of the entire graph containing both node and edge data. Can be split into NodesTable and EdgesTable.

**See:** [GraphTable API](../api/graphtable.md), [Tables Guide](../guide/tables.md)

### NodesTable
Tabular view of node data with columns for node attributes. Each row represents a node.

**See:** [NodesTable API](../api/nodestable.md)

### EdgesTable
Tabular view of edge data with columns for edge attributes. Each row represents an edge.

**See:** [EdgesTable API](../api/edgestable.md)

### BaseTable
Base table type providing common table operations. Other table types (GraphTable, NodesTable, EdgesTable) inherit from this.

**See:** [BaseTable API](../api/basetable.md)

---

## Arrays

### BaseArray
Base array type for attribute data. Provides common array operations and can be specialized to NumArray for numeric data.

**Related:** NumArray, Columnar Storage

### NumArray
Specialized array for numeric data with statistical and mathematical operations (mean, sum, min, max, etc.).

**See:** [NumArray API](../api/numarray.md), [Arrays Guide](../guide/arrays.md)

### NodesArray
Array of node IDs, typically returned from node queries. Supports node-specific operations.

**See:** [NodesArray API](../api/nodesarray.md)

### EdgesArray
Array of edge IDs, typically returned from edge queries. Supports edge-specific operations.

**See:** [EdgesArray API](../api/edgesarray.md)

---

## Matrices

### GraphMatrix
Matrix representation of graph data, including adjacency matrices, Laplacian matrices, and embeddings.

**See:** [GraphMatrix API](../api/graphmatrix.md), [Matrices Guide](../guide/matrices.md)

### Adjacency Matrix
Matrix A where A[i,j] = 1 (or edge weight) if there's an edge from node i to node j, 0 otherwise.

**Example:**
```python
A = g.adjacency_matrix()
```

### Laplacian Matrix
Matrix L = D - A where D is the degree matrix and A is the adjacency matrix. Used in spectral graph theory.

**Types:**
- **Graph Laplacian:** `L = D - A`
- **Normalized Laplacian:** `L_norm = I - D^(-1/2) A D^(-1/2)`
- **Random Walk Laplacian:** `L_rw = I - D^(-1) A`

**Example:**
```python
L = g.laplacian_matrix()
```

### Degree Matrix
Diagonal matrix D where D[i,i] equals the degree (number of connections) of node i.

### Spectral Embedding
Low-dimensional representation of graph structure derived from eigenvectors of the Laplacian matrix.

This is a numerical technique, not an assertion that `Graph.spectral()` is a public method. See [matrix algorithms and supported decompositions](../api/topics/matrices.md).

---

## Algorithms

### Connected Components
Maximal subgraphs where every node is reachable from every other node. For directed graphs, can be strongly or weakly connected.

**Example:**
```python
components = g.connected_components()
# Returns a ComponentsArray
```

**See:** [Algorithms Guide](../guide/algorithms.md)

### Shortest Path
Minimum-length path between two nodes, measured by edge count or edge weights.

**Algorithms:**
- Dijkstra's algorithm (weighted)
- Breadth-first search (unweighted)

### Centrality
Measure of a node's importance in the network.

**Types:**
- **Degree Centrality:** Number of connections
- **Betweenness Centrality:** Number of shortest paths through node
- **Closeness Centrality:** Average distance to all other nodes
- **Eigenvector Centrality:** Importance based on neighbor importance

### Community Detection
Algorithms for finding groups of densely connected nodes.

**Algorithms:**
- Modularity optimization
- Label propagation
- Louvain method

---

## Operations

### Delegation
Pattern where objects forward method calls to related objects, enabling chainable operations.

**Example:**
```python
adult_rows = g.query().filter_nodes("age >= 18").nodes_table()
```

**See:** [Connected Views](../concepts/connected-views.md)

### Chaining
Calling multiple methods in sequence where each returns an object supporting the next method. Made possible by delegation.

**Related:** Delegation, Method Forwarding

### Filtering
Selecting a subset of nodes or edges based on conditions. Returns a Subgraph view.

**Example:**
```python
young = g.nodes[g.nodes["age"] < 30]
heavy_edges = g.edges[g.edges["weight"] > 5.0]
```

### Materialization
Producing a concrete output from an input selection, for example an independent graph or a pandas DataFrame. The cost and ownership depend on the conversion.

**Example:**
```python
independent_graph = g.table().to_graph()
```

**Related:** View, Lazy Evaluation

### Aggregation
Computing summary statistics across groups or the entire graph.

**Example:**
```python
average_age = g.nodes["age"].mean()
```

---

## Architecture Terms

### Three-Tier Architecture
Groggy's architectural layers:
1. **Rust Core:** High-performance algorithms and storage
2. **FFI Bridge:** PyO3 bindings (pure translation, no logic)
3. **Python API:** User-facing interface

**See:** [Architecture](../concepts/architecture.md)

### FFI (Foreign Function Interface)
The PyO3-based bridge between Rust and Python. Contains pure translation code with no business logic.

**Related:** PyO3, Three-Tier Architecture

### PyO3
Rust framework for creating Python extensions. Used to expose Rust core to Python.

### Method Forwarding
Technique where one object type delegates an operation to an underlying representation. The public method still has the contract of the object you called; similar wrappers do not necessarily expose the same methods or return types.

---

## State and Versioning

### State
A snapshot of the graph at a point in time, including which nodes/edges are alive and their attributes.

**Related:** GraphSpace, StateId. See [history, time and branches](../api/topics/history.md).

### StateId
Identifier for a specific graph state in the history system.

### Branch
Named sequence of graph states, similar to Git branches. Enables parallel development of graph versions.

**Related:** HistoryForest, Version Control

### BranchName
String identifier for a branch in the history system.

### Commit
An explicit graph checkpoint in the default publishing mode. Ordinary accepted writes already create a new state, and labeling that state with `commit()` does not create a second mutation version. Explicit manual mode can use `commit()` to publish pending changes.

### Inplace Operation
An explicit operation option that publishes supported effects to the working graph. On a captured input it does not replace the old values that the input sees. Check the operation for supported targets and return values.

**Example:**
```python
g.set_node_attr(alice_id, "reviewed", True)  # Updates the working graph
```

---

## Data Interchange

### Bundle
A serialized graph-table interchange format for node and edge rows. It does not preserve the original owner, IDs after graph materialization, or retained history. For graph history use an archive or journal, not a table bundle.

**Example:**
```python
from pathlib import Path
from tempfile import TemporaryDirectory

from groggy import GraphTable

with TemporaryDirectory() as folder:
    bundle = str(Path(folder) / "rows")
    g.table().save_bundle(bundle)
    loaded = GraphTable.load_bundle(bundle)
```

**See:** [Table interchange](../api/topics/tables.md) and [storage formats](../api/topics/storage.md).

### Parquet
Apache Parquet format for efficient columnar storage. Used for table export/import.

**Example (requires PyArrow; choose an output path that does not exist):**
```python
g.nodes.table().to_parquet("nodes.parquet")
```

---

## Performance Terms

### Amortized Complexity
Average time complexity over a sequence of operations, accounting for occasional expensive operations.

**Example:** Graph node insertion is O(1) amortized

### Columnar Operation
Bulk operation on an entire attribute column, typically SIMD-optimized for performance.

**Related:** Columnar Storage

### Sparse Matrix
Matrix where most entries are zero. Stored efficiently using sparse formats (CSR, COO).

**Related:** GraphMatrix, Adjacency Matrix

### Dense Matrix
Matrix stored as a complete 2D array. More memory but faster access for dense data.

---

## Integration Terms

### NetworkX Compatibility
Ability to convert between Groggy and NetworkX graph formats.

**See:** [Integration Guide](../guide/integration.md)

### Pandas Integration
Converting supported Groggy tables to or from pandas DataFrames. These helpers require pandas.

**Example:**
```python
df = g.nodes.table().to_pandas()
```

### NumPy Interop
Explicit conversion between Groggy and NumPy arrays. This example copies values and lets NumPy infer its dtype; check conversion requirements for nullable or typed data.

**Example:**
```python
import numpy as np

np_array = np.asarray(g.nodes["age"].to_list())
```

---

## Common Abbreviations

| Abbreviation | Full Term |
|--------------|-----------|
| API | Application Programming Interface |
| FFI | Foreign Function Interface |
| CSR | Compressed Sparse Row (matrix format) |
| COO | Coordinate List (matrix format) |
| SIMD | Single Instruction Multiple Data |
| GIL | Global Interpreter Lock (Python) |
| ADR | Architectural Decision Record |
| BFS | Breadth-First Search |
| DFS | Depth-First Search |

---

## Quick Reference

### Common Object Transformations

```
Graph → Subgraph → SubgraphArray → GraphTable → NodesTable/EdgesTable
      → BaseArray → NumArray
      → GraphMatrix
```

### Access Patterns

```python
g.nodes[g.nodes["age"] > 30]      # Node filter → Subgraph
g.nodes["age"]              # Column → BaseArray
g.edges[g.edges["weight"] > 5.0]  # Edge filter → Subgraph
g.table()                   # Graph → GraphTable
g.adjacency_matrix()        # Graph → GraphMatrix
```

---

## See Also

- **[Architecture](../concepts/architecture.md)** - System design and structure
- **[Connected Views](../concepts/connected-views.md)** - Object transformation graph
- **[Performance Cookbook](performance-cookbook.md)** - Optimization patterns
- **[Design Decisions](design-decisions.md)** - Architectural rationale
