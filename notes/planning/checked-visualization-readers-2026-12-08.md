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
- [ ] Finish final-source native, artifact/Python/docs and lint qualification.
- [ ] Record matched requested-allocation/timing controls.
- [ ] Finish fresh platform qualification.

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

See the [public contract](../../docs/api/checked-visualization-readers.md).
Final source and qualification receipts will be recorded after gates finish.

## Remaining scope

General liveness/API conformance, other visualization controls/solvers, transport
error presentation, production workloads/budgets and broader coordinator/schema/
provenance work remain under their existing rows. No new production throughput or
memory guarantee is introduced. The master remains **218 checked / 50 open / 268
total**, including 41 expanded-release rows and nine deferred. Unreleased.
