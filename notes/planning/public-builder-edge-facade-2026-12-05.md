# Public builder edge values and saves — 2026-12-05

A finite implementation component inside existing 30.1 / 09.4b.2 / 19.2 / AR7.8 /
AR7.11, with documentation under 34.2. No new master rows: **218 checked / 50 open
/ 268 total**. This follows the completed stage-identity/storage slice.

## Completed component checklist

- [x] Replace `GraphHandle.edges(default)`'s unconditional unsupported error with
  delegation to `AlgorithmBuilder.init_edges(default)`.
- [x] Lower legacy/IR initialization to registered `core.init_edges`.
- [x] Replace `AttrOps.save_edge(name, values)`'s unsupported error with the shared
  native `core.attach_edge_attr` path; reject foreign builder handles before
  recording a step.
- [x] Preserve ordinary/atomic modes, transient versus persistent behavior and
  exact selected edge instances, including parallel edges and self edges.
- [x] Preserve large i64, f64, bool, null, text and integer-vector values/types.
- [x] Verify save/load statement order, wrong-kind atomic rollback, nested loops
  and one-acceptance durable recovery.

Implementation: **f1b1c132**. The new suite has **110 cases**; the focused group
including stage identity and direct attachment times passes **193** cases.
Native kernels and FFI are unchanged. Python records/translates operations and
returns handles; it does not compute or iterate edge values.

[Executable API example and clock/ownership limits](../../docs/api/builder-attachment-times.md#public-edge-value-builder-methods).
Explicit attachment timestamps retain the existing direct native step API; these
facades use existing default batch-clock behavior. Persistent calls need not
retain extra transient profile columns. Ordinary loops handle operations not
encoded by the register compiler. No new cache, automatic history for reads,
algorithm domain or sparse/numerical policy is introduced.

## Concrete remaining frontend boundaries

This is a targeted inventory of explicit placeholders/fallbacks in the public
builder facade, not a complete audit of every method or execution route. These
are existing 30.1 scope, not newly added roadmap requirements. A guarded facade
also does not imply its underlying standalone/native graph feature is absent.

| Facade | Current behavior | Remaining work in existing scope |
| --- | --- | --- |
| `AttrOps.groupby` | Raises `NotImplementedError`. | Define/translate grouped typed values and actual aggregations. |
| `GraphOps.neighbors` | Raises `NotImplementedError`. | Connect its documented neighbor-ID-list result to canonical adjacency/scopes. |
| `GraphOps.subgraph` | Raises `NotImplementedError`. | Connect mask-selected immutable graph values to existing captured graph execution. |
| `GraphOps.connected_components` | Raises `NotImplementedError`. | Connect the wrapper to the implemented component kernels, preserving direction/selection/result contracts. |
| `GraphOps.shortest_paths` | Raises `NotImplementedError`. | Define/lower its documented source-mask/multi-source distance result and weight handles. |
| `VarHandle.__or__` | Raises `NotImplementedError`; its message predates native element-wise max. | Verify intended mask domains and lower to shared logical/value kernels. |
| `IterOps.until_converged` | Warns and returns a fixed-iteration loop; it does not check convergence. | Implement an actual checked native convergence criterion/control flow. |
| `IterOps.strategy` | Validates `sync`/`async`, then records no behavior. | Connect strategy selection to actual execution semantics or define explicit unsupported behavior. |
| `compiled` decorator | Documented pass-through; no JIT compilation. | Retain its explicit current limitation until a real compilation contract is implemented. |

The deprecated `CoreOps.neighbor_agg`, `collect_neighbor_values` and
`neighbor_mode_update` methods delegate to working graph operations; their
warnings are not evidence that those native operations are unimplemented.
Custom/streaming effects, wider alternate plans, persistent caching and service
contracts retain their already-recorded separate scope. This inventory does not
change any placeholder/fallback policy by itself.

## Local qualification

The exact f1b1c132 wheel passes **4,543 maintained Python tests / 317 executable
examples**, one skip and 23 established warnings. All **500 production sources /
62 packaged Python/stub files** match pinned bytes. The new test file passes
black/isort; changed Python files accept Python 3.8 syntax.
[Local receipt](../benchmarks/edge-facade-local-qualification-2026-12-05.json),
[wheel receipt](../benchmarks/edge-facade-wheel-qualification-2026-12-05.json).

Native gate logs retain **1,787 passing tests**, ten doctests and 53 established
ignored cases, strict Clippy, root formatting and separate serial recovery.
All 438 Rust sources and included mutation documentation are byte-identical to
those completed local gates. Final CI runs fresh native gates. The preceding
[stage/edge matrix](stage-identity-edge-insertion-2026-12-05.md#final-compatibility-qualification)
qualifies 1287f12b only; this follow-up requires its own platform qualification.
No performance claim is made for these facade methods. Earlier timing controls
retain their own pinned source/artifact boundaries. No package is published.
