# Builder multi-source paths — 2026-12-06

Finite completion in existing 30.1 / AR7.8 / AR7.11 / 34.2; inventory stays
**218 checked / 50 open / 268 total**.

- [x] Replace `graph_ops.shortest_paths(sources, weights)`'s unsupported guard.
- [x] Extend the existing selected path topology/BFS/Dijkstra machinery to seed
  multiple source IDs, sharing it with the existing scalar-source path step.
- [x] Accept numeric 0/1 node maps/columns and optional finite nonnegative edge
  weights; reject foreign or wrong-kind inputs and invalid masks/weights.
- [x] Preserve actual selected node/edge IDs, parallel minima, zero/self edges,
  direction, sparse masks, default-one missing weights and reachable-only output.
- [x] Preserve exact i64 hop counts, established f64 weighted distances, output
  retention on native errors/cancellation, and atomic rollback.
- [x] Verify legacy/IR, optimization settings, ordinary/atomic publication,
  explicit transient outputs, loop aliases and durable one-acceptance recovery.
- [x] Repair the reproduced optimized IR edge-attribute load spelling
  (`core.load_edge_attr`) through the existing load encoder.

Focused native gates pass **three new tests** plus all **six existing pathfinding
unit tests**, including exhaustive four-node simple-path checks. The new Python
suite has **47 cases**; the full combined final checkpoint follows separately.
The neighboring facade suite adds one explicit transient-output case (57 total).
Native algorithms remain in Rust; no path computation is added to Python or FFI.

[Executable contract and limits](../../../../docs/api/builder-multi-source-paths.md).
Unreachable rows are absent, not infinite or zero. Saving partial results does
not clear older properties on absent rows. Weighted distances retain f64 rounding
and accumulated-cost error behavior. No persistent indexing, automatic run history,
production-scale guarantee or completion of the broader frontend parent is claimed.
