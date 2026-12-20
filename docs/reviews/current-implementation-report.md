# Historical implementation review — 27 October 2026

> This report describes the October review. Use the [language atlas](index.md), [current API reference](../api/index.md), and [capability matrix](../api/capability-matrix.md) for newer examples and contracts.

The [executed notebook](groggy_current_implementation.ipynb) covers the twelve models with one shared directed collaboration graph and focused examples for temporal, hierarchical, and durable state. The [searchable inventory](../appendices/current-public-api-inventory.md) records 98 `groggy.__all__` names, their public class members, additional Python module definitions, and 4,530 Rust `pub` declarations. Rust entries are source declarations, not a promise of Python bindings or external reachability through every module path.

## Execution

- Built with the in-tree Groggy 0.5.1 import and active project Python; no library source was changed.
- Executed all 27 code cells with `python notes/scripts/execute_current_review.py` using a temporary Jupyter kernelspec. There were zero cell errors.
- Examples exercised graph identity and parallel edges; typed labels and external IDs; bulk attributes; table grouping, joining, and checked writeback; sparse and dense matrices; dense and sparse gradients; paths, centrality, and components; classic and builder pipelines; effective-time reconstruction and branching; meta nodes; captured indexes and scoped publication; journal recovery; and headless display formatting.

## Boundaries observed

- `Subgraph` is connected to its live owner. `GraphView` is a pinned immutable read. Tables and matrices exported from a view own their result data; table edits need explicit checked writeback.
- Effective-time reads reconstruct from accepted changes. `checkpoint` and `checkpoint_storage` are materialization/maintenance operations, distinct from property deltas and accepted state IDs.
- `GraphMatrix.from_data` consumes columns in the examples here; its `to_list()` shows rows. Sparse computation and gradients work for the demonstrated operations, while the broader method set has operation-specific restrictions.
- The legacy compatibility and visualization surfaces are present, but the notebook only exercises headless formatting. Interactive browser/widget behavior was not verified.

## Documentation discrepancies

- `groggy.__all__` lists `format_data_structure` and `detect_display_type`, but neither is bound on the imported package. The inventory marks both explicitly.
- Several exposed legacy methods describe themselves as “not yet implemented” in runtime docstrings, including `Graph.adjacency_list`, `clustering_coefficient`, `intersect_with`, `merge_with`, `subtract_from`, and `transitivity`. The inventory labels these as deferred or compatibility stubs rather than treating exposure as verification.
- `docs/guide/neural.md` uses conceptual calls such as `Graph.adjacency_matrix()`, `GraphMatrix.matmul()`, and `g.neural.message_pass()`. The verified path here is `Graph.read_view().adjacency_matrix()` and `GraphMatrix.multiply()`; neural capabilities should be checked against the current module before copying old examples.
- `docs/guide/pipeline.md` says pipelines run entirely in Rust, though Python performs handle validation, specification building, and profiling around the Rust execution path.
- The repository’s registered `python3` Jupyter kernel points to a removed interpreter. The execution helper uses the active project Python through a temporary kernelspec.

The review intentionally leaves the roadmap in `notes/planning/` as a separate account of future work. Rebuild the artifacts with `python notes/scripts/build_current_implementation_review.py`, then execute with `python notes/scripts/execute_current_review.py`.
