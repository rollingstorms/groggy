# Builder neighbor-ID lists — 2026-12-06

Finite completion under existing 30.1 / AR7.8 / AR7.11 / 34.2. Inventory remains
**218 checked / 50 open / 268 total**; no new master row.

- [x] Replace the public `graph_ops.neighbors()` unsupported guard.
- [x] Implement a sealed native read step using canonical selected CSR, without
  graph computation in Python/FFI or a temporary writable graph.
- [x] Preserve actual IDs, selected edge occurrences, sorted lists, parallel
  edges, self loops, graph direction and explicit in/out/undirected traversal.
- [x] Add explicit unique-neighbor lists, with occurrence-preserving defaults.
- [x] Validate source map/column membership and controls before replacing output;
  preserve prior output on wrong kind, out-of-scope IDs or cancellation.
- [x] Retain legacy/IR lowering, loop aliases, atomic rollback, durable recovery
  and empty-list/map behavior.

Focused gates: **three native tests / 57 Python tests passed** after rebuilding
the in-tree extension. The initial Python run used the wrong namespace
(`builder.graph` is a method; the namespace is `builder.graph_ops`); tests and
new executable documentation use the actual namespace. Native tests additionally
exercise subset maps, column storage, invalid direct specs and cancellation.
Full combined native/wheel qualification follows the final production checkpoint.

[API semantics and executable example](../../../../docs/api/builder-neighbor-ids.md).
This is a topology read producing owned i64 lists; explicit saves use existing
attachment publication. No persistent index/cache, convergence or compilation
policy is changed. CSR construction/sorting and output allocations remain real
costs; no speed or production budget claim is made.
