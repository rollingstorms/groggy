# Checked graph export readers — 2026-12-07

Bounded implementation inside **01.2 / 02.2 / 19.2 / AR1 / AR5 / AR7.11**.
No new master row; broad reader/API/interop certification stays open.

## Completed component checklist

- [x] Reproduce connected Subgraph export silently omitting a stale selected edge.
- [x] Reuse canonical selected-scope validation for current exports.
- [x] Share graph/live-subgraph/frozen-subgraph export construction in Rust.
- [x] Reuse checked property-index/liveness reads with borrowed value conversion.
- [x] Avoid cloning selected snapshots and vector payloads just to convert values.
- [x] Skip property reads/conversion when explicitly excluded.
- [x] Retire the Python hard-coded property list, broad exception swallowing and native-method replacement.
- [x] Preserve source direction by default and every parallel edge occurrence.
- [x] Install reserved property names as data, not destination method arguments.
- [x] Verify immutable captures, corrupt value indices, invalid membership and optional dependency errors.
- [x] Run final-source native, unpacked-wheel Python and executable-doc checks.
- [x] Record matched old/new requested-allocation and timing controls.
- [x] Finish the fresh platform qualification for this source.

## Reproduced and repaired

A connected selection containing one removed edge previously returned a successful
export with zero edges while claiming `subgraph_edge_count=1`. Frozen export also
made an owned selected snapshot, cloning large values before formatting them.
Separately, importing the Python convenience module overwrote the native Graph
method with a second implementation that read only a fixed property-name list,
defaulted directed sources to undirected output and suppressed edge exceptions.

The Python facade now delegates to the native exporter. Graph and selected sources
share one Rust constructor, with deterministic original-ID row order. Live sources
validate membership through the existing GraphSpace authority; both current readers
and exports use the same checked retained-value lookup. The new mapped-row helper
converts borrowed values into owned output rather than first cloning AttrValues.
Frozen sources borrow their captured properties directly. No graph/history/index
capture or new retained cache is introduced by export.

`NetworkXExportOptions` keeps direction override, property projection and prefixing
in Rust. `include_attributes=False` skips value reads and formatting. Python FFI
marshals options and the owned output. Parallel endpoint pairs choose multigraph
storage after direction projection, preserving edge occurrences. Properties are
installed through destination dictionaries, avoiding argument-name collisions.
The existing Rust payload structs and conversion entry points remain available.

## Compatibility and remaining scope

Omitted direction now preserves the source, correcting the convenience default;
callers wanting undirected output explicitly pass `directed=False`. Arbitrary
property names are now included, so the Python convenience route may produce
more data than its former fixed-name subset. No Python old/new speed claim is
made for those unequal outputs. Scalar/null/f64 representation remains native;
complex values retain the existing textual encoding and compressed fallback.
Destination multiedge keys are generated, not original Groggy edge IDs. No lossless
archive/import/history-format claim follows. Direct GraphView Python export is
not added; the covered immutable route is a captured Subgraph.

## Regression and local qualification

Source **483a6d03** adds six external Rust regressions, one corruption/projection
unit regression and nineteen Python recording-sink/missing-dependency cases.
The recording sink exercises actual FFI marshalling without using another graph
library for analysis. Final gates pass **1,823 native / 5,145 unpacked-wheel Python /
332 executable documentation blocks**, strict all-target Clippy, root formatting
and separate serial SIGKILL checkpoint recovery. All **505 production sources /
63 packaged Python/stub files** match pinned source/artifact bytes. Four changed
Python/stub/gate files accept Python 3.8 grammar. Existing 53 ignored native cases,
one Python skip, 52 Python warnings and two untouched FFI warnings remain explicit.

The optional destination package is absent locally: both guarded documentation
blocks execute source operations but conditionally skip destination construction.
The maintained Linux platform job installs that package and must qualify those
real calls. The first docs run exposed this environment dependency; it was not
credited as successful qualification. No package was installed as a workaround.
[Local receipt](../../../benchmarks/history/2026-12/checked-export-local-qualification-2026-12-07.json),
[wheel receipt](../../../benchmarks/history/2026-12/checked-export-wheel-qualification-2026-12-07.json).

## Matched native allocation controls

[Every sample and binary/helper identity](../../../benchmarks/history/2026-12/checked-export-controls-2026-12-07.json)
compares prior source **717fe71a** with **483a6d03**. Both builds use identical
benchmark instrumentation, target declaration and copied local dependency lock.
Two orders cover 1k/10k-node directed chains, empty/256-wide vector properties and
live graph/live selection/frozen selection exports: **240 measured calls/samples,
96 warmup calls**. Setup, captures, assertions and output drops are outside timing.
All known local builds/tests were stopped; the host was otherwise unisolated.

At 10k nodes with 256-wide vectors, frozen exports reduce requested allocation
volume from **70,827,253 to 47,232,361 bytes**, allocation calls from **150,038 to
130,037**, and peak additional requested bytes from about **25.65 MB to 24.79 MB**.
Paired medians are **104.1–104.8 ms old / 95.5–95.7 ms new**. Empty-vector frozen
controls show larger relative gains; live requested peaks remain roughly unchanged
or slightly higher. These are requested Rust bytes, not RSS/allocator overhead.
Counter instrumentation affects timing. Python destination construction and its
additional parallel-pair detection are outside these controls. No general latency,
production-scale or memory budget is established.

## Platform and master status

Fresh source qualification completed successfully on 2026-12-08 in
[run 47959305376](https://github.com/rollingstorms/groggy/actions/runs/47959305376).
It passes **21 required jobs / 19 wheels / 505 production source comparisons**,
including the real optional-package documentation calls on maintained Linux.
The [verified receipt](../../../benchmarks/history/2026-12/checked-export-ci-qualification-2026-12-08.json)
checks native gates, source rebuilding and skipped publication. This qualifies
**483a6d03**, not subsequent runtime edits.
The prior reader source ecd88b21 independently passes all **21 required jobs /
19 wheels / 505 source comparisons** in run 47955858218; its
[verified receipt](../../../benchmarks/history/2026-12/readers-ci-qualification-2026-12-07.json)
does not qualify the changed exporter. No release publication or main merge.
Master remains **218 checked / 50 open / 268 total**.
