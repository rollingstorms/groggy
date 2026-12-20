# Checked visualization readers — 2026-12-08

Bounded implementation under **01.2 / 02.2 / 19.2 / 28.15 / AR1 / AR7.11**.
No new master row or implied completion of the broader reader/visualization parents.

## Component checklist

- [x] Reject stale nodes/edges and endpoint-incomplete native selections.
- [x] Share current property-reference validation and preserve frozen source rows.
- [x] Add immediately fallible constructors without removing compatibility signatures.
- [x] Retain compatibility capture errors; reject output/server side effects.
- [x] Retire duplicate subgraph layout implementations and deep payload cloning.
- [x] Share stable snapshot identity; retain the legacy table columns and bounded windows.
- [x] Honor circular start angle in the shared adapter.
- [x] Replace Python accessor temporary graph creation and ID/property loss.
- [x] Preserve node-only and edge-endpoint-only accessor scopes; release the GIL for owned projection.
- [x] Finish final-source native, artifact/Python/docs and lint qualification.
- [x] Record matched requested-allocation/timing controls.
- [x] Finish fresh platform qualification.

## Implementation

`SubgraphDataSource` is now a compatibility wrapper around `GraphDataSource`.
It captures selected current rows under one owner guard or borrows selected frozen
rows. Current attribute reads use Graph's checked property-reference readers.
`GraphDataSource::from_entities` rejects endpoint-incomplete selections. No edge
instance is discarded and no failed property read becomes an empty attribute map.
A missing property map on an existing frozen entity still means no properties.

The shared payload replaces the legacy separate vectors and duplicate layout
implementations. Shared layout execution now borrows immutable nodes/edges rather
than cloning their complete property payloads before numerical placement. Force-directed requests reach the real existing kernel instead
of a circular substitute; hierarchical requests use the existing shared simple
placement. Circular start angles now rotate the shared kernel output. Canonical
origin/spacing replace legacy subgraph-specific offsets. No full hierarchy solver
or complete layout-control validation is claimed.

New `try_` constructors return capture errors immediately. Existing constructors,
Graph/Subgraph `.viz()` and the trait signatures remain. Compatibility failures
retain the error in an immutable failed capture and expose no partial rows.
`DataSource::validate` has a default successful implementation for existing custom
sources. VizModule render/static/interactive, realtime snapshot/control and streaming
server startup call it before side effects. Direct consumers of infallible rows or
metadata must validate explicitly; zero rows alone do not establish success.

Python node/edge accessor visualization no longer constructs a new graph or allocates
replacement IDs. It captures the owner's immutable view and calls the native
node-only or exact edge-selection constructor. Node pictures include isolated
selected nodes and no edges; edge pictures include only selected edge instances and
their endpoints. Node/edge properties, parallel IDs and source direction survive.
Owned projection/preparation releases the GIL; owner capture retains its guard.
Frozen GraphDataSource construction now clones only the selected property rows,
avoiding an intermediate selected GraphSnapshot copy.

## Regression coverage

Eight external native tests cover invalid membership, original identity, typed
values, parallel edges/loops, compact weights, frozen owner changes, thread transfer,
clone identity, bounded/overflow-safe windows, shared force/grid/hierarchical/circular
layouts, explicit circular angle and node-only reserved property names. One native
unit test corrupts node and edge value indices, verifying checked constructors and
legacy graph rendering reject. Output tests verify all VizModule backends, static
file creation, realtime snapshot and server startup reject invalid captures.

Six Python tests cover unconstrained and constrained node/edge browser snapshots,
original IDs/properties, immutable payloads after owner mutation and stale constraints.
The first run exposed an unwanted isolated node in unconstrained edge pictures;
that route now explicitly selects edge endpoints. The initial run is not credited
as final qualification. Browser transport sanitizes attributes to strings and its
GraphMeta does not expose direction; native GraphMetadata direction is checked
separately. These existing transport limits remain under **19.2 / 28.15**.

See the [public contract](../../../../docs/api/checked-visualization-readers.md).
Source **63f89e26** passes **1,832 native tests / 5,151 unpacked-wheel Python tests /
333 executable documentation blocks**, strict all-target Clippy, root formatting and
separate serial SIGKILL recovery. All **505 production sources / 63 packaged Python
and stub files** match pinned source/artifact bytes. Python 3.8 grammar accepts the
new regression and changed maintained gate. Existing 53 ignored native cases, one
Python skip, 52 established validation warnings and two untouched FFI warnings remain.
[Local receipt](../../../benchmarks/history/2026-12/visualization-readers-local-qualification-2026-12-08.json),
[wheel receipt](../../../benchmarks/history/2026-12/visualization-readers-wheel-qualification-2026-12-08.json).
The earlier full gates predate the final borrowed-layout change and are not used as
its qualification. The first wheel build attempt lacked an interpreter selection;
only the subsequent explicit in-tree interpreter build is qualified.

## Matched native controls

[All samples and executable/helper identities](../../../benchmarks/history/2026-12/visualization-readers-controls-2026-12-08.json)
compare baseline **b2590c1b** with **63f89e26** using identical instrumentation,
benchmark target and copied local dependency lock. The archived baseline adds only
that helper/target; core release artifacts are explicitly cleaned before switching
sources. Two orders cover 1k/10k-node chains, 0/64-wide vectors and live/frozen
selection captures plus 100-operation clone/drop loops. There are **320 measured
observations / 128 warmup observations**, comprising 160 measured captures and
16,000 measured clone/drop operations. All known builds/tests finished first; the
host was otherwise unisolated.

At 10k nodes / width 64, frozen requested allocation volume falls **25,757,562 →
12,552,920 bytes**, and peak additional requested bytes **21,269,250 → 11,912,960**.
All new clone/drop observations allocate **zero requested bytes/calls**. Baseline
100-clone loops request 1,030,879,200 bytes and take about 230–239 ms; new loops
request zero and take about 1.0–1.1 microseconds for the entire loop. This is an
amortized instrumented control, not a single-call latency guarantee.

Live capture has a trade-off: volume falls **16,090,706 → 13,952,920 bytes**, but
peak rises **11,545,746 → 11,912,960** and allocation calls **60,027 → 140,007**.
Paired medians are **10.44/11.09 ms baseline versus 10.84/12.00 ms new**. Frozen
medians are **15.38/13.77 ms baseline versus 11.70/13.40 ms new**. Canonical string
identity, metadata and validation differ from the old adapter; do not claim equal
capabilities or universal acceleration. Requested bytes exclude allocator overhead
and RSS. Python/browser/server/layout execution and production budgets are outside
these controls.

## Platform status

Fresh [manual qualification 48093764816](https://github.com/rollingstorms/groggy/actions/runs/48093764816)
passes all **21 required jobs / 19 wheels / 505 source comparisons** for **63f89e26**.
The [verified receipt](../../../benchmarks/history/2026-12/visualization-readers-ci-qualification-2026-12-08.json)
checks native gates, source rebuilding and skipped publication. It does not qualify
the subsequent native table follow-up. The prior exporter
source separately passed all 21 jobs / 19 wheels / 505 source comparisons in run
47959305376; that receipt does not qualify this changed runtime.

## Remaining scope

General liveness/API conformance, other visualization controls/solvers, transport
error presentation, production workloads/budgets and broader coordinator/schema/
provenance work remain under their existing rows. No new production throughput or
memory guarantee is introduced. The master remains **218 checked / 50 open / 268
total**, including 41 expanded-release rows and nine deferred. Unreleased.

## Follow-up: direct native table presentation

The next bounded component uses the new DataSource validation hook on the three
native table adapters, preserving their own rectangular/presentation interface.
The explicit checked table-to-GraphDataSource converter already rejected malformed
identity, but direct VizModule table factories previously bypassed it. Duplicate IDs,
invalid structural cell types and dangling bundle endpoints could render as valid.

- [x] Share borrowed structural ID decoding and rectangular column checks.
- [x] Reject duplicate node/edge IDs and bundle endpoints outside the node component.
- [x] Preserve advisory policy, native table windows, labels and valid loops/parallel edges.
- [x] Reuse the node identity set; do not clone property payloads for validation.
- [x] Add four external regressions, including invalid structural cells and direct rendering.
- [x] Record final-source full native/artifact/Python/docs/lint gates.
- [x] Record structural validation costs independently of vector payload width.
- [ ] Finish platform qualification of the follow-up source.

`GraphTable::validate()` retains its policy/report API. The rendering contract is
`DataSource::validate(&table)`, called by output/server entry points. No additional
master row or broader parent closeout.

Follow-up source **4ad56edd** passes **1,836 native / 5,151 unpacked-wheel Python /
333 executable documentation examples**, strict all-target Clippy, formatting and
separate serial crash recovery. All **505 production sources / 63 packaged files**
match pinned source/artifact bytes. There are no further Python source changes;
the maintained regression/gate retain Python 3.8 grammar. Existing skips/warnings
remain unchanged. [Local receipt](../../../benchmarks/history/2026-12/native-table-visualization-local-qualification-2026-12-08.json),
[wheel receipt](../../../benchmarks/history/2026-12/native-table-visualization-wheel-qualification-2026-12-08.json).

[Structural controls](../../../benchmarks/history/2026-12/native-table-visualization-controls-2026-12-08.json)
record two repeats, 120 measured calls and 48 warmups across 1k/10k-node tables,
three source kinds and 0/256-wide node vector properties. For each fixed row count
and kind, requested allocation calls/volume/peak match exactly across vector widths.
At 10k rows, node/edge checks each request 294,980 bytes and bundle checks 589,960.
Observed median spans are about 0.45–0.72 ms nodes, 0.47–0.63 ms edges and 1.17–2.02 ms
bundles. The check scans structural IDs and allocates identity sets; it does not
clone property payloads. Fixture/sample serialization is excluded; counter effects,
allocator overhead/RSS, render/server/Python costs and production latency budgets
are not certified. All known builds/tests finished before measurement; the host
was otherwise unisolated. No historical speedup or constant-time claim.

Fresh [manual qualification 48099762416](https://github.com/rollingstorms/groggy/actions/runs/48099762416)
is queued/running for **4ad56edd**. Publication is not requested. The preceding
63f89e26 platform receipt qualifies that earlier component only.
