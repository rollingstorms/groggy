# Path output and scalar builder compatibility — 2026-12-05

Implements bounded work inside existing 01.2 / 19.2 / 28.16 / 29.3 / 30.1 /
34.2 / AR7.7 / AR7.8 / AR7.11. No new stable checklist rows or broad parent
closeout. Master inventory remains **218 checked / 50 open / 268 total**,
with 41 expanded-release rows and nine deferred rows.

## Finished implementation

- [x] Default shortest-path inplace output is integer zero-based path order.
- [x] Explicit cumulative-weight output uses the same selected edge instances.
- [x] Native same-state output preparation and one bulk property publication.
- [x] Immutable old/returned values, no-path/error behavior and manual mode.
- [x] Scalar arithmetic shares native step and register kernels.
- [x] Remove Python arithmetic from constant folding; preserve the pass name.
- [x] Builder-mode/type/error tests and executable API documentation.
- [x] Combined-source qualification and bounded timing controls.
- [x] Final-source platform qualification.

## Path outputs

Source **4d5bffe5** implements the owner's path-order decision. Python
`Graph.shortest_path(..., inplace=True)` writes `path_order`. Explicit
`inplace_output="cumulative_weight"` writes f64 `path_cumulative_weight`;
`attr_name` overrides either default. A chosen path with weights 2, 5 and 1 has
node values 0, 2, 7 and 8. Without a weight attribute, edges count as one;
missing named weights also count as one. Mode validation occurs before search.
Valid modes attach nothing unless inplace is true. Existing positional calls
retain their arguments; the new mode is keyword-only.

Rust `Graph::shortest_path_with_node_values` prepares owned rows and the ordered
Path under one stable pool/state borrow. It does not publish. The FFI translates
the mode and passes one complete column to the existing bulk setter. Returned
Subgraphs capture the post-write state. Earlier views stay immutable; later
weight/property edits do not change captured values. Node-ID iteration remains
membership iteration, not path order. No path publishes nothing; a trivial path
writes zero. Search/output errors preserve existing properties and history.
Manual owners retain their explicit publication policy.

This adds O(P) optional work/storage for P path nodes, plus P-1 selected weight
reads for cumulative output. Existing search preparation, hop-limit and overflow
contracts remain unchanged. No persistent cache or speed improvement is claimed.
The same source removes obsolete traversal Rustdoc claims about parallelism,
memory limits, BFS costs and component implementation. Reserved configuration
fields remain compatible and explicitly unenforced.

The path-only source passes **1,781 Rust / 4,311 packaged Python / 313 examples**,
strict Clippy, serial recovery and **500 source / 62 packaged-file** comparisons.
[Local receipt](../../../benchmarks/history/2026-12/path-node-output-local-qualification-2026-12-05.json)
and [wheel receipt](../../../benchmarks/history/2026-12/path-node-output-wheel-qualification-2026-12-05.json).
That evidence is separate from the later scalar implementation.

## Scalar arithmetic

Source **72e28be5** repairs a reproduced mismatch: two constants added and then
broadcast into a graph column worked with optimization, but failed without it.
Python evaluated the constants with host operators; Rust add/sub/mul/div rejected
two scalar operands. Python operators also disagreed on booleans, text/numeric
operations and i64 overflow.

The existing BinaryArithmeticStep now accepts scalar pairs for every registered
binary operation and retains its scalar result kind. Ordinary and register
execution share that step and the existing typed arithmetic kernels. Native
integer arithmetic stays exact within i64 and preserves the existing f64 overflow
promotion policy; division remains f64 with zero-divisor rejection. Text addition
concatenates, while incompatible logical values reject. This does not add a new
universal finite-result policy to the older arithmetic operators.

The constant_fold pass name remains accepted but does no host arithmetic. A future
compile-time evaluator must share native semantics; no second evaluator is added.
This can shift work from compilation to execution, so costs are measured below.
Atomic builders retain their existing ordered program. Durable execution still
requires an atomic builder; ordinary durable programs remain explicitly guarded.

Two native tests cover ordinary/register values, errors and unchanged prior
outputs. 88 new Python cases cover IR/legacy, optimization settings, ordinary and
atomic memory execution, supported atomic durable execution, exact result types,
old views, recovery and unchanged journals. The focused group passes **221 tests**.
Contracts: [path outputs](../../../../docs/api/pathfinding-validation.md) and
[scalar math](../../../../docs/api/builder-elementary-math.md).

## Qualification and performance

The combined source passes **1,783 Rust tests** across 252 suite result rows,
53 established ignored cases and ten passing doctests; strict all-target Clippy,
root formatting and serial checkpoint-process recovery. The exact rebuilt wheel
passes **4,399 maintained Python tests**, one skip, 23 established warnings and
**314 executable examples**. All **500 production sources / 62 packaged Python
and stub files** match pinned source/artifact bytes. New test/benchmark files,
optimizer and stub parse as Python 3.8; new tests/helper pass black/isort checks.
No pre-commit tool/config is present. Unrelated notebook/documentation edits are
preserved. [Combined local receipt](../../../benchmarks/history/2026-12/scalar-arithmetic-local-qualification-2026-12-05.json)
and [wheel receipt](../../../benchmarks/history/2026-12/scalar-arithmetic-wheel-qualification-2026-12-05.json).

The [timing receipt](../../../benchmarks/history/2026-12/scalar-arithmetic-performance-2026-12-05.json)
retains the helper, wheel/source pins, every warmup and all **80 measured samples**.
The valid control builds optimized scalar-add chains, broadcasts the result and
publishes one bulk column. Fresh graph construction and assertions are excluded;
build/run/combined times are retained separately. Two warmups/five samples,
1k/10k nodes, one/100 scalar additions and opposite artifact orders:

| Nodes / additions | Forward before → after, ms | Reverse before → after, ms |
| --- | ---: | ---: |
| 1,000 / 1 | 2.404 → 2.227 | 2.383 → 2.269 |
| 1,000 / 100 | 8.332 → 8.240 | 7.302 → 9.622 |
| 10,000 / 1 | 22.422 → 22.382 | 21.984 → 21.224 |
| 10,000 / 100 | 27.284 → 28.486 | 25.503 → 26.022 |

Median combined ratios span **0.93–1.32x**. Runtime evaluation can cost more;
this is not a universal speed/no-regression, memory, statistical-confidence or
production-scale claim. The machine was otherwise unisolated. Unoptimized
failures and invalid logical inputs are correctness fixes without a valid old
execution baseline. No extra persistent cache is introduced.

[Final-source platform run 47523763474](https://github.com/rollingstorms/groggy/actions/runs/47523763474) passes **21 required jobs /
19 wheels**, the source rebuild and all **500 production-source comparisons**.
Workflow head ae5f983b has identical production bytes to source 72e28be5.
[Verified CI receipt](../../../benchmarks/history/2026-12/scalar-arithmetic-ci-qualification-2026-12-05.json). Only Linux CPython 3.12 runs the
maintained full Python/docs suites; other wheels run ownership/application gates.
Publication is skipped. The prior matrix remains tied to source 33f87541.
No tag, merge or package publication is part of this slice.

The property-value guide also corrects stale claims that ordinary Python
selections read live values and that complete retained archives remain unbuilt.
Its three existing examples pass; production bytes and example count are unchanged.
The owner path-output decision is recorded in the workbook and appendix.

## Remaining existing priorities

Broader publication/alternate-plan compatibility, raw-history/CSR and ID reader
domains, property/schema/provenance contracts, A14.1 naming/cache choices and A15
workload/budget choices remain open in their existing rows. This finite repair
does not restart the finished traversal option inventory or certify every public
optimizer pass, numerical domain, service or scale target.
