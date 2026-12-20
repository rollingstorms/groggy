# Mask-selected graph builder values — 2026-12-07

## Completed component under 30.1

- [x] Public `graph_ops.subgraph(mask, source=...)` returns a distinct
  `GraphValueHandle`; explicit `.emit(name)` returns native immutable GraphView
  outputs. It does not return a sampler array or owned writable graph.
- [x] Native ordinary invocation capture (`graph.capture`), numeric node-mask
  selection (`graph.select_mask`) and existing graph emission preserve selected
  edge instances, direction, sparse IDs, loops/parallels, exact properties and
  independent captured lifetimes.
- [x] Explicit `capture(staged=True)` reuses the established persistent-atomic
  pending capture. Defaults exclude unpublished changes; source captures remain
  immutable. Provisional node/edge selection is covered without publishing twice.
- [x] Share native mask validation with nearest-source paths: validate even
  zero-valued foreign keys, reject duplicate column IDs and nonnumeric/nonbinary
  values, treat absent keys as excluded. No FFI business logic or Python row loop.
- [x] Preserve statement order until the numeric optimizer represents capture
  effects/graph-valued liveness; recognize explicit graph emissions as outputs.
- [x] Wrong/foreign handles and message-block calls reject before stage recording.
- [x] Three new native tests, eight existing typed/path tests, 115 Python cases
  across the new facade and existing typed/staged/path suites; two executable
  examples. Local targeted checks passed after rebuilding the extension.

[API contract and examples](../../../../docs/api/builder-mask-subgraphs.md).
New tests: `tests/builder_mask_graph_values.rs`,
`tests/test_builder_mask_graph_values.py`. Shared implementation remains in
`typed_values.rs` and `read_scope.rs`; the path mask caller reuses the validator.

## Remaining and qualification boundary

This finishes the fifth of the nine facade gaps inventoried after the edge work.
The four remaining are grouped values, actual convergence, effective global
strategy and the pass-through compilation decorator. Broader public/alternate
plans, custom/streaming effects and persistent cache/run-recording policies retain
existing parent scope. No master row is added or declared complete here; counts
remain 218 checked / 50 open. This commit records targeted tests, not final broad
qualification or production performance guarantees. The final combined slice
will record those separately. Graph/table/algorithm features already existing in
the engine are not being counted as newly implemented.
