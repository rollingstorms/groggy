# Builder component labels — 2026-12-06

Finite completion in existing 30.1 / AR7.8 / AR7.11 / 34.2. Master inventory stays
**218 checked / 50 open / 268 total**.

- [x] Connect `graph_ops.connected_components()` to existing native BFS/Tarjan
  kernels through a sealed selected-topology read stage.
- [x] Expose explicit undirected/weak/strong modes with existing undirected default.
- [x] Return i64 labels ordered by smallest actual component node ID, agreeing
  with immutable component views even when Tarjan discovery order differs.
- [x] Preserve sparse IDs, selected edge instances, parallel/self edges, isolated
  nodes, empty maps and old immutable views.
- [x] Preserve ordinary/atomic and transient/persistent behavior, legacy/IR,
  optimization settings, nested loops and one-acceptance durable recovery.
- [x] Check cancellation and controls before replacing the prior output.

Native focused suite: **two passed**, including direct comparison with canonical
immutable component views, cancellation and invalid-mode checks. Python suite has
**56 cases** covering the facade routes above; combined final qualification is
recorded in this slice's final checkpoint. Native graph algorithms remain in
Rust; Python only plans/translates, with no business logic added to FFI.

[Executable API contract](../../../../docs/api/builder-component-labels.md).
Labels are local computation results, not persistent component identities. The
canonical fewer-than-u32::MAX-node bound remains. CSR preparation, sorting and
owned result allocation are real costs; no scale or performance guarantee is
claimed. Grouping, subgraph/multi-source facades, convergence, strategy and
compilation retain their existing scope.
