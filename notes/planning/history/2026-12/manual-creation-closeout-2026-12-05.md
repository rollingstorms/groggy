# Shared ordinary creation batches — 2026-12-05

Finite consolidation inside existing 05.3 / 09.4 / 09.4b.2 / AR3 / AR5 / AR7.11,
with measured costs under 32.2 and release documentation under 34.2. No new stable
rows; no blanket mutation-parent closeout. Inventory remains **218 checked /
50 open / 268 total**, with 41 expanded-release rows and nine deferred rows.

## Component checklist

- [x] Share native node/edge creation-row lowering between writers and manual APIs.
- [x] Prepare complete manual row operations before shared storage execution.
- [x] Group ordinary node-row creation in the native ordinary module.
- [x] Preserve pending edits, IDs/order/kinds, publication modes and retained recovery.
- [x] Preserve failed-input state, columns and allocation high-water marks.
- [x] Skip unused change-key membership work when no explicit timestamp overrides exist.
- [x] Final combined-source qualification and matched timing controls.
- [x] Final-source platform qualification.

## Implementation

**b7d7a094** moves row-to-column/reference lowering into GraphBatch constructors
used by the existing writer and ordinary manual row APIs. Manual node/edge rows
use one whole-operation preparation and the existing prepared storage executor.
Plain manual node-count insertion shares that staging adapter. Public method
names/signatures and explicit publication modes stay stable. Node-row creation
moves from the large Graph coordinator file into the ordinary API module.

Existing preflight already protected rejected row input; this is consolidation
of its authority, not a newly demonstrated partial-write bug. Manual pending work
stays pending and survives later successful/rejected rows. No version or clock is
assigned before explicit manual acceptance. Publishing graphs and explicit
writers still accept once per bulk call. Row order determines new IDs; loops and
parallel edge instances, semantic kind normalization, explicit Null, f64 values,
old immutable views and retained archive recovery keep their existing behavior.
Empty calls remain no-ops. Foreign/inactive endpoints, malformed values and
managed property writes reject without consumed IDs or valid-row prefixes.

The first correct consolidation added 8–22% on the matched public manual bulk
controls. Investigation found preparation constructing/cloning every ChangeKey
for an explicit-time membership set even when the override list was empty.
**1765e7f8** builds that set only when explicit overrides are supplied. Explicit
operation timestamp validation and batch/default effective-time semantics are
unchanged. Existing publication-time tests cover overridden/unrelated/duplicate
keys; the complete combined suites are qualified below.

## Evidence and cost boundaries

Two native and six Python cases exercise ordinary publishing/manual modes,
dirty manual working state, original row IDs, semantic kinds, parallel/self
edges, failed rows, old captures and full archive recovery. The focused Python
group including the preceding path/scalar repairs passes 106 tests.
The initial b7d7a094 source passes **1,785 Rust / 4,405 packaged Python /
315 examples**, strict Clippy, serial recovery and all **500 source /
62 packaged-file** comparisons. Its initial receipts are retained separately;
they do not qualify the later optimization by implication.

Final source **1765e7f8** passes **1,785 Rust tests**, ten doctests and 53
established ignored cases across 253 suite result rows; strict all-target Clippy,
root formatting and serial checkpoint-process recovery. Its exact wheel passes
**4,405 maintained Python tests**, one skip, 23 established warnings and
**315 executable examples**. All **500 production sources / 62 packaged Python
and stub files** match pinned bytes. New test/helper files pass black/isort and
Python 3.8 syntax checks. Focused creation/explicit-clock/attachment-time tests
pass **70 cases** after optimization. No pre-commit tool/config is present.
[Final local receipt](../../../benchmarks/history/2026-12/manual-creation-local-qualification-2026-12-05.json)
and [wheel receipt](../../../benchmarks/history/2026-12/manual-creation-wheel-qualification-2026-12-05.json).
[Initial local receipt](../../../benchmarks/history/2026-12/manual-creation-initial-local-qualification-2026-12-05.json)
and [initial wheel receipt](../../../benchmarks/history/2026-12/manual-creation-initial-wheel-qualification-2026-12-05.json)
retain their distinct source/artifact boundary.

The [timing receipt](../../../benchmarks/history/2026-12/manual-creation-performance-2026-12-05.json)
pins the helper, wheels/sources and all **160 measured samples**, including the
initial cost increase. Each phase uses two warmups/five samples per case, 1k/10k
rows, two properties per row, node/edge creation and opposite artifact orders.
Graph/input construction and assertions are excluded; the complete public call
includes input translation, preparation, storage and returned IDs. Final medians:

| Rows / kind | Forward before → after, ms | Reverse before → after, ms |
| --- | ---: | ---: |
| 1,000 / nodes | 1.409 → 1.392 | 1.461 → 1.313 |
| 1,000 / edges | 1.733 → 1.682 | 1.680 → 1.695 |
| 10,000 / nodes | 14.958 → 14.409 | 14.887 → 14.225 |
| 10,000 / edges | 17.279 → 18.031 | 15.390 → 17.738 |

Final ratios span **0.90–1.15x**, with improved node controls and mixed edge
controls. The machine was otherwise unisolated; this does not establish a
universal speedup/no-regression or a production budget. Publishing/explicit-clock
performance and allocation peaks are outside these manual controls.
[Final-source platform run 47527530459](https://github.com/rollingstorms/groggy/actions/runs/47527530459) passes all **21 required jobs /
19 wheels**, source rebuild and **500 production-source comparisons**. Workflow
head 676306f8 has identical production bytes to 1765e7f8.
[Verified CI receipt](../../../benchmarks/history/2026-12/manual-creation-ci-qualification-2026-12-05.json). Only Linux CPython 3.12 runs the
maintained full Python/docs suites; other wheels run ownership/application gates.
Publication is skipped.
No per-entity FFI loop or new persistent cache is introduced. Lowering scans
supplied rows/properties; shared preparation also sorts property names and checks
target/value domains. Default-clock membership scratch is skipped.
Explicit overrides retain their existing membership preparation. These are
bounded public bulk-call timings, not allocator/RSS or universal speed claims.

## Remaining existing work

The prepared storage executor still calls checked edge insertion after batch
preparation. The final edge controls include that repeated endpoint validation
alongside other preparation/translation costs; no isolated cause or universal
regression is inferred from the timings. Trusted storage-insertion consolidation
is a possible follow-up within the existing AR3/32.2 scope.

Native plain/manual and other legacy mutation routes, broader alternate/custom
execution, property/schema/provenance contracts and A14.1/A15 decisions remain
in their existing parents. This component does not certify every raw mutation
route or service behavior. The earlier path/scalar source is fully qualified in
[path and scalar closeout](path-output-scalar-closeout-2026-12-05.md); its matrix
is not reused as evidence for this changed production source. No release, tag,
merge or package publication is part of the work.
