# Groggy 0.6.0

**Published on [GitHub](https://github.com/rollingstorms/groggy/releases/tag/v0.6.0) and [PyPI](https://pypi.org/project/groggy/0.6.0/).** Start with the scope and migration
changes below. [Qualification status](RELEASE_STATUS.md) and the
[human-review packet](notes/planning/release-060-human-review-2026-12-18.md)
record qualification, publication and post-publication verification.

Earlier versions and unreleased drafts are indexed under
[historical releases](notes/releases/README.md).

## Scope

Groggy combines a Rust graph engine, immutable graph/table analysis, temporal
history and numerical operations behind a Python API. Implemented work
consolidates the core and changes several defaults from the 0.5 series. The full
original vision remains on the roadmap; the current release uses the bounded
supported surface and qualification gates above.

Both packaging entry points exclude macOS Finder metadata, and the artifact gate
rejects contaminated payloads.

Implemented capabilities, within their documented boundaries:

- Graph, neighborhood and related-entity reads retain their actual selected
  source. Composite readers propagate failed expansion. Native edge-to-subgraph
  conversion and ordinary node group expansion preserve captured/retained values,
  exact identity and specialized metadata; directed parallel lookup respects
  orientation. [Native conversion contract](docs/api/native-entity-conversions.md).

- Standalone atomic samplers support durable execution through the shared native
  executor/journal coordinator, validate outputs before acceptance and retain
  individual immutable sample pins. Supported worker computation releases the GIL.
- Exact-source geometry reuse now covers detached child frames, reducing repeated
  topology construction and allocation on measured singleton foreach fixtures.
  Weak cache keys retain no source payload; changed roots/topology revalidate all
  targets. Public-call controls and performance limits remain explicit.

- Checked bulk mutations and automatic Python mutation publication, with one
  delta per accepted batch and explicit effective timestamps or a batch clock.
- Retained-state and effective-time reads, explicit checkpoints, tracked restore,
  branches and three-way merge machinery.
- Immutable graph selections, pinned queries and read indexes, table source
  identity and explicit property writeback.
- Consolidated matrix/numeric foundations, f64 properties, temporal value types,
  and expanded graph and numerical algorithms.
- Retained archives and journaled durable storage with explicit recovery,
  checkpoint, compaction and purge operations.
- Classic BFS, DFS, Dijkstra and A* now consume pending selected topology and
  values through shared native read frames, preserving one outer acceptance.
- Classic PageRank, closeness and betweenness also share the pending input
  boundary, including staged weights/personalization and directed closeness.
- All six classic community wrappers now use the same selected pending boundary,
  preserving component modes, seeded labels and existing graph-type restrictions.
- Sequential root loops now stage supported topology with refreshed selected reads,
  global allocation positions and one acceptance; fixed child topology stays guarded.
- Direct node/map/column and edge builder attachments now accept explicit effective
  timestamps in atomic persistent runs and reject unsupported parameters.
- Selected retained lifecycle/window helpers now follow surviving pending IDs
  after topology changes; provisional IDs remain guarded against invented history.
- Accepted snapshot acquisition and node/edge retained diffs now compose after
  pending topology while keeping unpublished working state separate from history.
- Fixed child frames validate every node/edge attachment target before staging,
  publication or transient output, including full-owner history diff maps.
- Pending child captures share one accepted base and prepared topology, copy only
  frame values and revalidate changed targets, reducing measured repeated allocation.
- Pending subgraph producers and certified for-each bodies now use exact child
  selections, shared nested parsing and execution, and immutable emitted sources.
- Long atomic runs reclaim expired weak capture metadata and oversized registry
  capacity while preserving live earlier table attachment authority.
- Temporal value decay now accepts pending selected nodes/edges and ordered
  columns, preserving explicit input identity and one atomic acceptance.
- Flow-map update/residual primitives now use checked integer/finite arithmetic
  and compose with pending topology without rebinding explicit map IDs.
- Filters/order, numerical maps, fused/community primitives and sampling masks
  now compose after pending topology through shared selected readers.
- Supported durable step builders now include immutable sampling collections,
  recursive fixed foreach bodies, community helpers, numerical decay, edge-weight
  scaling, shortest/Yen/walk primitives and signed min/mean normalization, using
  sealed native kernels and one checked publication. Memory collection identities
  are preserved; workers carry owner-free graph views.
- All seven retained snapshot/diff/lifecycle/window step producers now run from
  immutable accepted history on durable workers, including certified loops and
  foreach. Pending writes remain separate; explicit history reads do not grant
  new write authority or invent provisional lifecycles.
- All 40 serialized loop instruction forms now lower to shared checked kernels,
  including typed edge registers and explicit edge-variable load/store. Node and
  edge IDs remain distinct; legacy node-shaped pointer projection rejects edge
  registers. Downstream exhaustive Rust `BatchInstruction` matches need arms for
  the two new edge-variable variants.
- The redundant batch arithmetic/graph interpreter and its private neighbor cache
  are removed; the public `BatchExecutor` facade remains. JIT stays disabled.
- Standalone samplers support `build_sampler(atomic=True)` through the shared
  builder coordinator, with final output validation before one publication and
  complete rollback. Python outputs stay immutable; explicit emission captures
  fresh pending values. The default non-atomic mode remains available.
- Typed pipeline values, atomic property programs and selected topology effects.
  Certified loads, initialization, arithmetic and attachments can follow staged
  topology using pending selected IDs and the same one-delta acceptance.
  Structural, neighbor, expression-transform and path primitives now read that
  pending source, including staged weights and revised endpoints. Explicit
  captured-table result attachments preserve source row identity and optional
  per-property effective times in that same atomic run. Certified nested compute
  loops and message-passing blocks share pending reads and typed bindings.
  Local atomic programs can stage node/edge additions and run 13 existing
  algorithms on immutable pending captures. Supported outer pipelines now share
  topology effects and accept once, including supported working-child topology.
  Unported/custom effects and remaining DSL/streaming work keep their explicitly
  documented boundaries.

See the [flat checklist](notes/planning/graph-engine-flat-checklist.md) for exact
completion boundaries and the [core workflow](docs/api/core-release-workflow.md)
for an executable example across the supported surfaces.

## Migration from the 0.5 series

**Default selections now keep their captured values after edits.** Refresh or
reselect deliberately when upgrading code that expected a held selection to stay
live. The [0.5.2 upgrade guide](docs/releases/upgrade-0.6.0.md) explains the tested
v2 table-bundle path, explicit direction and the limits of that evidence.

| Area | 0.6.0 direction | Application action |
| --- | --- | --- |
| Ordinary Python writes | Supported mutations publish checked changes automatically. | Remove commits used solely to make writes visible; retain intentional checkpoint labels. `Graph(manual=True)` is explicit compatibility. |
| `commit()` | An explicit checkpoint of an accepted state; pending manual writes have a documented compatibility path. | Do not assume each checkpoint creates another mutation version. |
| Selections | Default subgraph selections pin immutable state. | Refresh/reselect deliberately after a write. Connected compatibility is explicit. |
| Property floats | Ordinary Python floats and float vectors use f64. | Existing f32 values retain their original precision; widening cannot recover lost bits. |
| Restoration | `restore_state(..., mode="switch" or "tracked")` makes intent explicit. | Choose a reference switch or one new tracked restoration delta; supply a retained target state. |
| Time | Effective timestamps describe accepted changes; reads create no history. | Supply Unix microseconds explicitly when using domain time. Recorded cutoffs are optional explicit read inputs. |
| Persistence | Active export and recoverable retained storage have different scope. | Use documented retained archives/journal APIs for history. Do not treat active JSON as a full backup. |
| Indexes | Immutable, transient read objects. | Build/rebuild explicitly after changes or reopening; required unavailable indexes fail rather than silently scanning. |

Version metadata now derives from the binding crate, and `groggy.__version__`
reports the loaded extension version. Both Cargo crates must advance together.
The standard Maturin backend builds distributions without importing the extension
or regenerating stubs during the build. Stub updates are an explicit maintainer
step; checked-in stubs and the typing marker are included in the wheel.

The `docs` extra now installs the maintained MkDocs stack in both packaging
entry points. Distribution metadata points to the canonical documentation site
and reflects the qualified CPython interpreter family; it does not advertise
a qualified PyPy build. Base runtime dependencies remain unchanged.

The release targets CPython 3.8–3.12 (macOS arm64: 3.9–3.12). Both package
entry points now declare `>=3.8,<3.13`, matching the current PyO3 0.20.3 build
limit. The nested build no longer forces its experimental forward-compatibility
bypass. Supporting newer interpreters requires a separate dependency upgrade and
qualification; it is not implied by a successful local 3.9 build.

### Explicit numerical controls

Normalization/standardization apply defaults only to omitted epsilon/method
controls. Explicit wrong types or invalid numeric controls reject during factory
preparation, including zero-iteration nested bodies. Clip aliases keep valid
primary precedence, validate every explicit value, and reject nonfinite computed
outputs before replacing results. Conventional outward-unbounded clip defaults
remain valid. Construction can therefore reject earlier than execution.

### Native selected read compatibility

Native edge-to-subgraph conversions now return immutable selected sources with
checked explicit writeback. Node group expansion reads the retained revision,
recognizes the canonical property and preserves its historical alias. Use the
existing explicit execution-scope constructors when live behavior is intended.
GraphEntity.captured_view is additive with a default of None; graph_ref remains
an owner/legacy handle and must not substitute for a captured read source.
See [native conversions](docs/api/native-entity-conversions.md).

### Native intermediate compatibility

`StepValue::GraphViewArray` is an additive Rust enum variant for immutable portable
collections. Exhaustive Rust matches must include it. The memory adapter retains
`SubgraphArray`, including pass-through source pins and subgraph identity; existing
Python exports and graph/journal formats are unchanged. Supported native foreach
bodies prepare sealed children; owner callbacks and the standalone sampler facade
keep their documented compatibility boundaries. See [durable pipeline contracts](docs/api/durable-pipelines.md).

## Boundaries and open risks

- Live Graph and connected owner access remains creator-thread bound. Native
  finalization is now safe on any thread, including cyclic GC and release after
  the creator exits. Detached immutable GraphView remains the supported worker
  read interface; this does not add concurrent writable graph access. See
  [Python owner lifetimes](docs/api/python-owner-lifetimes.md), including the
  required migration for explicit native Rust handle types.
- Multi-client service scheduling/isolation and writer coordination are explicitly
  deferred beyond 0.6.0. Embedded creator-thread and file-lock guarantees remain
  the supported concurrency boundary.
- One installed schema policy and explicit compatible migrations have their
  [supported contract](docs/api/schema-migration.md). Branch-specific schemas,
  arbitrary older-format upgrades, wider recovery corpora and large-history
  memory/latency work remain follow-up work. This does not promise arbitrary
  retained-file migration or power-loss safety on every platform.
- Exact vector retrieval, lexical ranking and hybrid retrieval remain planned.
  Storing a vector property does not imply an implemented search engine.
- The compiled decorator remains deferred for machine-code JIT. Existing native
  register-plan execution does not imply that decorator is a machine-code compiler.
- Supported implementation is not a promise of numerical/graph parity across
  every operation, workload size or external library.

## Qualification

Use the current [release status](RELEASE_STATUS.md) for executed checks and open
gates. Local qualification does not certify the full platform matrix. No release
tag, upload or publication is implied by changing the development version.
Use the [release runbook](docs/api/release-qualification.md) for artifact-backed
tests, source rebuilds and the publication boundary.


### Native numerical buffer ownership correction

Native `SharedBuffer::view_for_backend(Native)` now returns an owned read snapshot;
its slices remain stable after source writes/drop. Use `data()`/`data_mut()` lock
guards for live zero-copy access. Explicit same-size snapshot refresh copies values;
snapshot writeback and unavailable backend transfers reject. Custom numeric buffer
allocation initializes valid typed zeros rather than assuming all-zero bytes are
valid. See [memory ownership](docs/api/matrix-memory-ownership.md) for native
compatibility details. Python APIs and graph storage formats are unchanged.


## Dictionary display consolidation

Historical `groggy.display` array/matrix/table classes and functions now use native
layout, selection, width, clipping and dtype policies. Python retains its object
spelling, significant/fixed float formatting, booleans and terminal detection;
existing typed `core`/`viz::display` aliases and themes stay compatible.

`configure_display` now affects newly created dictionary formatters. Explicit
arguments win and existing instances retain settings. Normal defaults are
preserved; `None` requests the default. Invalid settings reject before publishing
new defaults. This configuration does not reconfigure independent typed/HTML
displays. `max_width` is not a hard line-width ceiling.

Corrected behavior: tiny-prefix source indices, real versus synthetic ellipses,
truncated tail dtype headers, a single bounded date ellipsis, native UTF-8 clipping
and matrix row limits. Native dictionary translation preserves boolean/numeric
categories and does not turn nonfinite values into zero. Visible Python table
cells alone are formatted, so hidden objects' `str` callbacks are no longer run.
Native workers own their text/configuration and release the GIL; Python callbacks
retain it. Unpaired surrogate text rejects instead of being silently replaced.
Private old Python row/border builders are removed; public imports remain.

Costs are measured rather than assumed: small inputs can retain bridge overhead
and higher Python traced peaks, while the large-table fixture avoids whole-input
stringification. These are bounded display measurements, not graph-query/RSS or
production guarantees. See [display contract](docs/api/display-foundation.md) and
[closeout evidence](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/display-closeout-2026-11-18.md).


## Explicit support and incomplete scope

The [capability matrix](docs/api/capability-matrix.md) publishes Rust/Python
support, applicable persistence, correctness evidence and limits for 50 feature
families, all 105 declared Python exports and every stable checklist row.
Partial, native-only, unsupported and deferred functionality is labeled explicitly;
exported names and historical method-count reports are not completion evidence.
The matrix is pinned to its recorded runtime; later source changes do not inherit
that qualification automatically. Original unfinished scope remains on the roadmap.

## Additional implementation detail

## Shared retained-source collection

Archive preparation now collects nested source documents once across all retained
roots, preserving dependency/first-occurrence order and old-reader compatibility.
The one-root journal route shares that collector. [Regression, scoped nested
measurements and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/shared-source-walk-2026-12-18.md).

## Streamed frozen-source identity

Frozen-source identity hashing now streams its canonical legacy JSON through a
fixed 8 KB output buffer, preserving existing content IDs and old-reader
compatibility while removing the whole-group JSON tree/byte buffer. Snapshot,
single-property and archive buffers remain. [Changes, scoped measurements and
qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/source-identity-streaming-2026-12-18.md).

## Frozen-source payloads and retained workload corpus

Frozen source documents now use the same typed portable codec as pool/history
payloads. Existing content IDs, old readers, public APIs and storage versions are
preserved. The six-case corpus covers deeper histories, vector/text properties
and shared frozen sources. [Matched allocation gains, small-call observations and compatibility](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/frozen-source-typed-values-2026-12-18.md)
retain all workload/platform bounds; no general speed/RAM budget is claimed.

## Typed portable archive payloads

Pool/history archive payloads now use the shared typed value codec directly,
removing complete intermediate JSON trees while preserving portable tags,
versions, frozen source identity and full prepublication restore validation.
Old and new readers interoperate; strict malformed/unselected-value rejection
remains. [Measured memory reductions, compatibility and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-typed-values-2026-12-17.md)
retain workload bounds and all performance observations.

## Archive validation allocation cleanup

Archive preparation releases its validation snapshot before constructing detached
storage/history documents. Recovery compares existing ordered publication keys
without cloning a disposable second tree. Full semantic and prepublication
restore validation remain intact, with no API or format change.
[Matched measurements and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-validation-memory-2026-12-17.md)
retain modest requested-peak savings and mixed whole-process memory outcomes.

## Ordered typed loop bindings

Compiled aliases now capture values in statement order, preserving exact integers,
scalar/edge/node domains and immutable values through later source redefinitions.
The compiler no longer postpones copies until the end of the body. Supported edge
calculations and both legacy/IR binary spellings share checked native kernels.
Loop validation recognizes executed named exports without exposing temporary
registers. New serialized `load_value` / `store_value` instructions extend the
inventory to 40; exhaustive Rust `BatchInstruction` matches need corresponding
arms. Graph publication and storage formats are unchanged. Edge/opaque pointer
projection remains refused; numeric column projection retains selected node order.


Newly allocated edges can be revised inside the same native atomic operation.
Their birth endpoints and later revisions retain separate history and timestamps;
immutable captures, indexes, archive/journal recovery and ordinary net diffs keep
consistent meanings. This completes the native scoped topology component under
canonical batch domains. [Qualification and API limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/provisional-edge-revisions-2026-12-03.md).
The [endpoint lookup follow-up](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/endpoint-payload-lookups-2026-12-03.md)
records matched creation controls and the additional cost of retained revisions.

Selected provisional entities can now be removed inside native atomic root/child
programs, retaining their IDs, lifecycle clocks and immutable output pins. Shared
history rejects same-publication death before birth and correctly orders transient
edge creation/removal at one timestamp. Canonical conflicting assignments and
invalid endpoint/removal combinations still reject; [scope and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/provisional-removal-2026-12-03.md).

Append-only pending geometry now extends after validation and preserves retained readers through copy-on-write, reducing repeated reconstruction in child creation. Destructive/source/root changes retain full rebuilding; [matched controls and limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/append-geometry-2026-12-03.md) are recorded.

Native child loops/foreach now stage creation, accepted-entity removal and endpoint
revisions through one checked publication. Working membership follows original
surviving inputs plus subtree creations; immutable outputs keep prior captures,
and invalidating a later child's required input rolls back the operation. See
[scope, qualification and measured limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/working-child-topology-2026-12-03.md).

Automatic batch fusion now preserves runtime integer arithmetic instead of silently rounding through float-only fused kernels. Proven float fusion remains available; shape guards and in-place use tracking prevent unsafe substitutions. See [verification and bounded controls](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/typed-batch-fusion-2026-12-02.md).

Status: published. The [owner-approved 0.6.0 / 0.6.1 split](notes/planning/release-split-2026-12-15.md)
is the current release allocation: a dependable implemented core and finite
supported-path gates for 0.6.0; compatible hardening, wider coverage and internal/
performance work for 0.6.1. Larger new capabilities remain later-feature work.
The [earlier expanded target](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/release-060-expanded-scope-2026-11-15.md)
remains historical planning context; completing every original-vision parent is
no longer a 0.6.0 prerequisite. Known supported-path defects still block release.
