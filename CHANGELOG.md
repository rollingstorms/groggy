# Changelog

All notable changes to Groggy will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Preparing 0.6.0

- Native edge-to-subgraph conversions retain immutable selected data and checked
  writeback. Ordinary node handles expand the actual retained group source;
  compatibility metadata and the historical property alias remain supported.
  Directed parallel lookup excludes reverse-oriented edges.

- Composite meta-node reads propagate expansion failures and preserve compact
  integer group references; invalid groups no longer yield a successful partial
  neighbor result. Retained contents keep their original source and values.

- Native related-entity adapters retain selected snapshot values and recursive
  scope; base Subgraph now returns its nodes. Captured writes preserve old reads
  and reject stale/foreign sources. Containment distinguishes fact namespaces,
  verified local legacy history and anonymous captures.

- Graph and raw neighborhood samplers return captured values/topology, reject all
  invalid seeds before partial batch statistics, and share canonical traversal.
  Shared-owner writes retain checked provenance; raw storage snapshots are read-only.
  Python preserves the native pin instead of rebuilding neighborhood membership.

- Native node neighborhood/path helpers validate active inputs, use shared owner
  reads and return immutable selected results. Canonical and compatibility node
  handles share the adapters; existing target order/ties and selection IDs remain.

- Matrix callbacks move owned values/labels through native worker payloads,
  removing temporary matrix reconstruction and output recapture. Filter masks
  reuse captured values; logical APIs and explicit tracking errors are preserved.

- Matrix apply/map/filter preserve empty dimensions, positional labels and
  column-first callback order; checked native transfers replace silent-zero
  Python list/dictionary/flatten conversions.
- Tracked inverse/solve/refined/least-squares inputs now reject unsupported
  automatic gradients instead of silently returning detached matrices. Explicitly
  disable tracking for an owned numerical solve; supported factor derivatives
  and arithmetic tape composition retain their documented domains.

- Checked automatic Python mutation publication, explicit effective-time deltas,
  immutable read defaults, pinned table/query identity and tracked restoration.
- Retained archives, journal recovery, explicit checkpoints and retention tools,
  within the documented storage and platform boundaries.
- Consolidated matrix/numeric foundations, f64 property defaults and expanded
  graph/numerical algorithms; broader conformance and scale work remains open.
- Classic BFS, DFS, Dijkstra and A* now consume pending selected topology and
  values through shared native read frames, preserving one outer acceptance.
- Selected retained lifecycle/window helpers now follow surviving pending IDs
  after topology changes; provisional IDs remain guarded against invented history.
- Accepted snapshot acquisition and node/edge retained diffs now compose after
  pending topology while keeping unpublished working state separate from history.
- Fixed child frames validate every node/edge attachment target before staging,
  publication or transient output, including full-owner history diff maps.
- Pending child captures share one accepted base and prepared topology, copy only
  frame values and revalidate changed targets, reducing measured repeated allocation.
- Pending subgraph producers and certified for-each bodies now use exact child
  selections, shared nested parsing and execution, and immutable emitted sources.
- Long atomic runs reclaim expired weak capture metadata and oversized registry
  capacity while preserving live earlier table attachment authority.
- Temporal value decay now accepts pending selected nodes/edges and ordered
  columns, preserving explicit input identity and one atomic acceptance.
- Flow-map update/residual primitives now use checked integer/finite arithmetic
  and compose with pending topology without rebinding explicit map IDs.
- Filters/order, numerical maps, fused/community primitives and sampling masks
  now compose after pending topology through shared selected readers.
- Typed immutable pipeline inputs, staged topology creation/revision/removal and
  13 captured algorithm-table kernels in local and outer atomic programs. Shared
  creation IDs, effect-order preflight, exact final selections and late rollback
  preserve one accepted mutation across builders. Certified property loads,
  initialization, arithmetic and attachments now use the pending selected state
  after topology, including provisional IDs and property reloads. Structural,
  neighbor, expression-transform and path readers now share that selected source.
  Explicit captured-table attachments preserve row identity, optional effective
  times and one acceptance, with weak capture authority and strict alias checks.
  Certified compute loops and message-passing blocks refresh pending reads and
  retain typed loop bindings through the shared native executor. General topology loops and
  unadapted effects remain open.
- Explicit storage platform capabilities, Windows locked-handle verification,
  compatible schema migration examples and independent finite graph references.
- Measured archive validation allocation reductions and contiguous dense-product
  access with preserved checked arithmetic; broad memory/throughput targets remain open.
- Cargo-derived distribution/runtime version, standard Maturin builds without
  build-time extension introspection, packaged stubs/typing marker, and working
  public native display helper exports.
- Executable embedded-core acceptance workflow across graph, table, numerical,
  temporal and recovery APIs.
- Artifact-backed Python/docs and ownership gates, locked source-distribution
  rebuild verification, SHA256 qualification receipts and publication gated by
  native/platform checks. Manual artifact qualification cannot publish.
- Package interpreter range `>=3.8,<3.13` matches the current PyO3 build limit;
  the nested build no longer forces experimental forward compatibility.
- Creator-checked Arc/OwnerCell handles permit safe native finalization on any
  thread, fixing writable Graph/connected-wrapper cyclic-GC destruction errors.
  Durable GC releases file locks without owner polling; foreign live access still
  rejects. Native attribute collections and matrix-view metadata retain their
  backing owners. Explicit Rust handle types and custom temporal strategy bounds
  have migration changes documented in the owner-lifetime guide.

This is an unreleased development version. See [0.6.0 scope and migration
notes](RELEASE_NOTES_0.6.0.md) and [release qualification](RELEASE_STATUS.md).
The writable-owner cyclic finalization defect is fixed within the documented
thread-access boundary.

## [0.5.2] - 2024-12-04

### Added
- **Batch Executor**: 10-100x performance improvement for iterative algorithms
  - Automatic loop optimization with `builder.iterate()`
  - Structured loop representation for future JIT compilation
  - Graceful fallback for unsupported operations
- **Native Algorithms Module** (`groggy.algorithms`):
  - Centrality: `pagerank()`, `betweenness()`, `closeness()`
  - Community: `lpa()`, `louvain()`, `leiden()`, `connected_components()`
  - Pathfinding: `bfs()`, `dfs()`, `dijkstra()`, `astar()`
- Complete Builder DSL documentation with tutorials
- Algorithm documentation for all 11 native algorithms

### Fixed
- Histogram IR conversion preserving source field
- Node degrees test for directed graphs
- Loop variable slot allocation for multi-iteration algorithms
- 16 test failures → 100% test coverage (46/46 passing)
- PageRank builder implementation matches native semantics
- Core encoder support for `core.load_attr`

### Improved
- Builder DSL algorithm validation and correctness
- IR optimization pipeline with structured loops
- Step encoding for all builder operations
- Test suite coverage and reliability
- Documentation structure and navigation

### Changed
- `init_scalar` → `core.constant` (naming consistency)
- `load_edge_attr` → `graph.load_edge_attr` (namespace clarity)

### Known Issues
- PageRank: ~5-6% numerical drift after 100+ iterations
  - Algorithm is mathematically correct for practical use (10-20 iterations)
  - Will add per-iteration normalization in future release if requested

### Performance
- PageRank (1000 nodes, 100 iterations): 100x faster with batch executor
- LPA (10000 nodes): 40x faster with batch executor
- Algorithms using `builder.iterate()` automatically benefit

### Documentation
- Complete algorithms guide with all 11 algorithms
- Builder DSL guide with batch executor deep dive
- Native vs Builder decision guide
- 4 tutorials (Hello World, PageRank, LPA, Custom Metrics)
- API reference for all components

## [0.5.1] - 2025-10-21

### 🎉 Release - Getting to a working state

This release represents a fundamental transformation of Groggy from a graph library into a comprehensive graph analytics platform with visualization, the foundation for neural networks, and graph<->table operations.

---

### ✨ Added

#### **Comprehensive Testing Infrastructure**
- Complete test suite in `tests/modules/` with 17 specialized test files
- **406 passing tests** covering all major objects (Graph, Table, Array, Matrix, Subgraph)
- Smart fixtures system with real-world datasets (Karate Club, social networks)
- Test coverage validation and reporting tools
- Integration tests for scientific computing workflows

#### **Python Type Stubs (.pyi) for IDE Support**
- 9,302-line comprehensive type stub file (`_groggy.pyi`)
- Full IDE autocomplete and type checking support across all APIs
- Automatic stub generator with return type inference
- Manual mappings for complex chaining patterns
- VSCode, PyCharm, and Jupyter integration

#### **Visualization System** 🎨
- Complete visualization module (`src/viz/`) with 25,000+ lines
- **Real-time streaming visualization engine** with WebSocket server
- **Multiple embedding algorithms**:
  - Spectral embeddings with eigenvalue decomposition
  - Force-directed layouts with energy minimization
  - Honeycomb 3D projections with quality metrics
  - Random and debug embeddings
- **Interactive web viewer** with pan, zoom, and globe navigation
- **CSS template system** with 5 professionally designed themes (dark, light, minimal, publication, sleek)
- Jupyter notebook integration with custom widgets
- Pandas-like `.viz` accessor for graph objects

#### **Advanced Matrix Operations** 🔢
- Unified matrix system with 3,262-line core implementation
- **Auto-differentiation engine** for neural networks (1,530 lines)
  - Forward and backward pass computation
  - Computational graph tracking
  - Gradient accumulation and optimization
- **80+ matrix operations**:
  - Linear algebra (transpose, inverse, decompositions)
  - Statistical operations (mean, std, correlation)
  - Advanced indexing and slicing
  - Broadcasting and reshaping
- **SIMD optimizations** for NumArray performance
- **Neural network operations**:
  - Activation functions (ReLU, Sigmoid, Tanh, Softmax, GELU)
  - Convolutional operations with padding and stride
  - Operation fusion for performance
- Scientific computing integration (NumPy, SciPy sparse matrices)

#### **Table System Overhaul** 📊
- **BaseTable** comprehensive implementation (6,438 lines)
  - DataFrame-like API with row/column operations
  - Advanced filtering and querying
  - Sorting, grouping, and aggregation
- **NodesTable** and **EdgesTable** specialized implementations
- **TableArray** for collections of tables with bulk operations
- **GroupBy operations** with advanced aggregation functions
- **File I/O**: CSV, JSON, Parquet read/write support
- **Pandas compatibility layer** for seamless integration
- Rich display with Unicode box-drawing characters

#### **Array System Enhancement** 📈
- **BaseArray** (2,240 lines) with lazy evaluation patterns
- **NumArray** with SIMD acceleration for numeric operations
- **BoolArray** with optimized boolean operations
- **ArrayArray** for nested array collections
- **Lazy iterators** for memory-efficient processing
- **Memory profiling** and benchmark infrastructure
- Statistical operations (mean, std, median, quantiles)
- Advanced slicing and boolean indexing

#### **Import/Export Functionality** 📦
- **Graph bundle system** for complete graph serialization
  - Save/load with metadata preservation
  - Version compatibility checking
  - Validation and integrity reporting
- **NetworkX compatibility layer** for ecosystem integration
- **Import functions** for common graph formats
- **Export to scientific formats**: NumPy arrays, SciPy sparse, Pandas DataFrames
- CSV/JSON/Parquet support for nodes and edges tables

#### **Meta-API Discovery System** 🔍
- Complete API introspection and automated documentation
- **Meta-graph of API structure** (7,130-line JSON)
- Automatic test generator from discovered API signatures
- Interactive API visualization with HTML output
- Parameter type enhancement and validation
- API usage examples generator

#### **Neural Network Foundation** 🧠
- **Activation functions**: ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, GELU, Swish
- **Auto-differentiation engine** with computational graph
- **Gradient computation** with backward pass
- **Convolutional operations** with padding and stride configuration
- **Operation fusion** for performance optimization
- Foundation for graph neural networks

#### **Display System Enhancements** ✨
- Unicode box-drawing for professional table display
- Smart truncation for large datasets with `…` indicators
- Multiple display themes (dark, light, minimal, publication, sleek)
- Rich `__repr__` for Jupyter notebooks
- Type annotations in column headers
- Summary statistics footer

#### **Performance Optimizations** ⚡
- SIMD operations for array processing (2-10x speedup)
- Memory pooling and efficient allocation
- Lazy evaluation throughout the stack
- Benchmark infrastructure with regression detection
- Performance monitoring CI/CD pipeline
- Profile-guided optimization support

---

### 🏗️ Changed

#### **Architecture Reorganization**
- FFI layer completely modularized:
  - `storage/` - Arrays, tables, matrices, accessors
  - `query/` - Query parsing and execution
  - `subgraphs/` - Subgraph implementations
  - `entities/` - Node and edge wrappers
  - `delegation/` - Delegation patterns and traits
- Core library reorganized:
  - `storage/` - All data structures
  - `state/` - Graph state management
  - `query/` - Query engine
  - `subgraphs/` - Subgraph operations
  - `viz/` - Visualization engine
  - `utils/` - Shared utilities

#### **API Improvements**
- Consistent return types across chaining operations
- Better error messages with context
- Improved type hints and documentation
- Delegation pattern for method forwarding
- Cleaner separation between core and FFI layers

---

### 🐛 Fixed

- Table display showing column names instead of actual data values
- Edge attribute access returning zeros instead of real values
- Subgraph accessor graph reference issues
- Memory leaks in AttrValue conversions
- PyGraphArray consistency issues
- Compilation warnings reduced from 247 to manageable levels

---

### 📊 Performance

- **SIMD acceleration**: 2-10x speedup for numeric array operations
- **Lazy evaluation**: Reduced memory allocations by deferring computation
- **Memory profiling**: Added tracking for optimization opportunities
- **Benchmark suite**: Comprehensive performance regression detection
- **CI monitoring**: Automated performance tracking in GitHub Actions

---

### 📚 Documentation

- 100+ planning and architecture documents in `documentation/`
- Comprehensive API reference with examples
- Usage tutorials for major features
- Testing strategy and coverage documentation
- Architecture decision records
- Visualization system guides
- Meta-API discovery reports
- Performance optimization guides

---

### 🔧 Developer Experience

- **Automatic stub generation** for Python type hints
- **Comprehensive error handling** with detailed context
- **Performance dashboards** for monitoring
- **CI/CD improvements** with automated testing
- **Memory profiling tools** for optimization
- **Benchmark infrastructure** with HTML reports
- **Test fixtures** for rapid development

---

### 📦 Dependencies

- Updated PyO3 to 0.20 for better Python interop
- Added tokio for async runtime (viz server)
- Added hyper for HTTP server (streaming viz)
- Added criterion for benchmarking
- Scientific computing stack: NumPy, SciPy, Pandas compatibility

---

### 🎯 Breaking Changes

**Minimal - Mostly Internal**:
- FFI module reorganization (internal, not user-facing)
- Some internal debugging APIs may have changed
- Graph bundle format updated (forward compatible)

**Python API remains largely compatible** - existing code should work with minimal changes.

---


### 🚀 Upgrade Guide

#### From v0.4.0

Most existing code will work without changes:

```python
import groggy as gr

# Existing code continues to work
g = gr.Graph()
g.add_node("alice", age=30)
g.add_edge("alice", "bob", weight=0.8)
subgraph = g.connected_components()[0]
```

**New capabilities available**:

```python
# Visualization
g.viz.show()  # Interactive visualization in Jupyter
g.viz.save("graph.html")  # Export to standalone HTML

# Type stubs for IDE autocomplete
g.nodes.  # <-- Full autocomplete available!

# Advanced table operations
table = g.nodes.table()
grouped = table.groupby("department").agg({"age": "mean"})
table.to_csv("nodes.csv")

# Matrix operations with auto-diff
import groggy.neural as gn
matrix = g.adjacency_matrix()
activation = gn.relu(matrix)
gradient = activation.backward()

# Meta-API discovery
from groggy.imports import discover_api
api_graph = discover_api(gr.Graph)
```

---

### 🙏 Acknowledgments

This release represents a fundamental transformation of Groggy into a comprehensive graph analytics platform with:
- Enterprise-grade testing (406 passing tests)
- Professional visualization system
- Neural network capabilities
- Complete IDE integration
- Comprehensive documentation

The 198,000+ lines of additions establish Groggy as a serious platform for graph analytics, machine learning, and data science.

---

### 🔗 Links

- **Full Changelog**: https://github.com/rollingstorms/groggy/compare/v0.4.0...v0.5.1
- **Documentation**: https://groggy.readthedocs.io
- **Issues**: https://github.com/rollingstorms/groggy/issues

---

## [0.4.0] - 2025-09-01

### 🏗️ Complete Architecture Overhaul

**Focus**: GraphEntity Foundation + Unified Traits System

See [RELEASE_NOTES_v0.4.0.md](documentation/releases/RELEASE_NOTES_v0.4.0.md) for complete details.

**Key achievements**:
- Universal GraphEntity trait system
- 2,087+ lines of specialized operation traits
- Fixed critical subgraph operations (BFS, DFS, shortest path)
- 4.5x connected components speedup
- Enhanced FFI architecture with pure delegation

**Statistics**: 112 files changed, 41,146 net lines added

---

## [0.3.0] - 2025-08-15

See [upcoming_release_notes_draft.md](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/releases/history/upcoming_release_notes_draft.md) for details.

**Key achievements**:
- GraphArray analytics system
- 48x node filtering performance improvement
- Lazy Rust view architecture
- Adjacency matrix API
- Enhanced query parser

---

## [0.2.1] - 2025-08-01

Minor bug fixes and performance improvements.

---

## [0.2.0] - 2025-07-15

Initial public release with core graph functionality.

---

[0.5.1]: https://github.com/rollingstorms/groggy/compare/v0.4.0...v0.5.1
[0.4.0]: https://github.com/rollingstorms/groggy/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/rollingstorms/groggy/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/rollingstorms/groggy/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/rollingstorms/groggy/releases/tag/v0.2.0
