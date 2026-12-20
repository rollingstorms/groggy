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

[Executable API example and clock/ownership limits](../../../../docs/api/builder-attachment-times.md#public-edge-value-builder-methods).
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
| `AttrOps.groupby` | Completed 2026-12-07: immutable scalar label bindings and node-aligned native aggregates. | [Grouped values](builder-grouped-values-2026-12-07.md), sharing canonical table grouping/reductions. |
| `GraphOps.neighbors` | Completed 2026-12-06 through canonical selected CSR. | [Neighbor-ID closeout](builder-neighbor-ids-2026-12-06.md), with occurrence/unique and direction semantics. |
| `GraphOps.subgraph` | Completed 2026-12-07: mask-selected immutable graph values with explicit emission and capture policy. | [Mask graph closeout](builder-mask-graphs-2026-12-07.md); staged sources remain explicit and persistent-atomic. |
| `GraphOps.connected_components` | Completed 2026-12-06 through canonical BFS/Tarjan kernels. | [Component-label closeout](builder-component-labels-2026-12-06.md), with local deterministic labels and explicit modes. |
| `GraphOps.shortest_paths` | Completed 2026-12-06 through shared selected BFS/Dijkstra. | [Multi-source closeout](builder-multi-source-paths-2026-12-06.md), with numeric masks, optional edge maps and reachable-only distances. |
| `VarHandle.__or__` | Completed 2026-12-06: numeric-mask maximum through the existing native kernel. | [Follow-up results](builder-mask-union-2026-12-06.md); broader parent scope remains open. |
| `IterOps.until_converged` | Completed 2026-12-07 for ordinary native bodies: checked absolute stopping criterion and hard limit. | [Convergence closeout](builder-convergence-2026-12-07.md); explicit register-plan convergence remains guarded. |
| `IterOps.strategy` | Completed 2026-12-07: per-builder synchronous/ordered default for subsequent message contexts. | [Strategy selection](builder-update-strategy-2026-12-07.md); explicit block options override, both modes serial. |
| `compiled` decorator | Owner-deferred until machine-code JIT; currently pass-through. | Native-register-first implementation declined; see `builder-compiled-contract-2026-12-07.md`. |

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
[Local receipt](../../../benchmarks/history/2026-12/edge-facade-local-qualification-2026-12-05.json),
[wheel receipt](../../../benchmarks/history/2026-12/edge-facade-wheel-qualification-2026-12-05.json).

Native gate logs retain **1,787 passing tests**, ten doctests and 53 established
ignored cases, strict Clippy, root formatting and separate serial recovery.
All 438 Rust sources and included mutation documentation are byte-identical to
those completed local gates. Final CI runs fresh native gates. The preceding
[stage/edge matrix](stage-identity-edge-insertion-2026-12-05.md#final-compatibility-qualification)
qualifies 1287f12b only; [final-source run 47598265646](https://github.com/rollingstorms/groggy/actions/runs/47598265646)
passes all **21 required jobs / 19 wheels**, source rebuilding and **500 production
source comparisons**, at workflow head 20607df8, source-equivalent to f1b1c132.
[Verified CI receipt](../../../benchmarks/history/2026-12/edge-facade-ci-qualification-2026-12-05.json).
Fresh CI native gates pass. Only Linux CPython 3.12 runs the full maintained
Python/docs suite; other wheels run ownership/application checks. Publication
is skipped.
No performance claim is made for these facade methods. Earlier timing controls
retain their own pinned source/artifact boundaries. No package is published.

## Code context for review

- [GraphHandle and value handles](../../../../python-groggy/python/groggy/builder/varhandle.py)
  delegate edge initialization to the builder.
- [AlgorithmBuilder](../../../../python-groggy/python/groggy/builder/algorithm_builder.py)
  allocates an ordinary typed IR/legacy stage and returns its variable handle.
- [Attribute facade](../../../../python-groggy/python/groggy/builder/traits/attr.py)
  records edge attachment; [shared encoding](../../../../python-groggy/python/groggy/builder/legacy_compat.py)
  produces registered native specifications for algorithms, loops and samplers.
- [Native initialization](../../../../src/algorithms/steps/init.rs) creates the edge
  values; [native attachments](../../../../src/algorithms/steps/attributes.rs) own kind,
  target and publication behavior through the existing execution scope.
- Remaining explicit facade boundaries are in
  [GraphOps](../../../../python-groggy/python/groggy/builder/traits/graph.py),
  [IterOps](../../../../python-groggy/python/groggy/builder/traits/iter.py),
  [VarHandle](../../../../python-groggy/python/groggy/builder/varhandle.py), and
  [decorators](../../../../python-groggy/python/groggy/builder/decorators.py).
