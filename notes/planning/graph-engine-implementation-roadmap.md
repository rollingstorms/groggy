# Groggy graph engine implementation roadmap

## Shared archive dependency collection — 2026-12-18

[Shared source dependency collection](history/2026-12/shared-source-walk-2026-12-18.md) is complete
at d6959170: one document per unique source across sorted roots, preserving
legacy dependency/first-occurrence order and full restore validation. The overlap/
diamond regression, old/new readers, 24 matched nested-source processes and fresh
native/Python/platform qualification pass. Native 1,972 / Python 5,463 / examples
347 and 21 required jobs / 19 wheels qualify this exact source. This resolves the
previous repeated-root traversal boundary, not the broader snapshot/buffer/scale
parents. Stable 268 IDs/titles/states and 228/40 inventory, allocation 22/6/1/11,
remain unchanged. No new API, format, gate, row or feature deferral.

## Streamed source identity — 2026-12-18

[The whole-group identity-buffer component](history/2026-12/source-identity-streaming-2026-12-18.md)
is complete at ba425a26, with exact legacy bytes, old/new reader controls,
matched 1k/10k memory observations and current corpus/nested/journal baselines.
Full native, packaged local and all 21 required platform jobs / 19 wheels pass;
downloaded source matches all 510 production files.
Owned snapshots, per-property JSON and archive buffers, wider nested workloads
and budgets remain in existing 32.1 / 32.2 / AR6 / AR7 scope. All 268 stable
IDs/titles/states and 228/40 inventory, allocation 22/6/1/11, remain unchanged.
This completes a finite component, not the broader parent rows; no new release
gate, master row, deferral, API or storage version is introduced.

Status: **staged implementation plan; compare each item against the [current-state review](../architecture/current-state-review-2026-10-19.md) and the [decision record](history/2026-10/graph-engine-design-responses-2026-10-20.md).** This list originally overstated missing foundations. Many core types, APIs, and architectural choices already exist. Each item should begin by identifying what Groggy already implements; the work is to repair a demonstrated mismatch or add a clearly needed capability, not redesign settled foundations.

## Current release boundary — owner approved 2026-12-15

The [0.6.0 / 0.6.1 split](release-split-2026-12-15.md) is authoritative for release
allocation. **0.6.0: dependable implemented core and finite supported-path gates;
0.6.1: compatible hardening, broader coverage and internal/performance work.**
Larger new capabilities remain later-feature work; the previously deferred 11 rows
are not automatically assigned to 0.6.1. Known defects in supported behavior still
block 0.6.0 regardless of a parent's follow-up target.

Inventory stays **228 checked /40 open /268 stable rows**: **22 open rows span
bounded 0.6.0 gates and follow-up work; six primarily target 0.6.1; one targets a
later feature release; 11 retain their previous unscheduled deferral**. No checkbox
is completed by changing release allocation. Passing a bounded release gate does
not close its broader original-vision row.

The initial 2026-12-15 forecast was **20–35 remaining agent-hours for 0.6.0 (about 28)** and **another 30–50 for 0.6.1**,
with moderate-to-low confidence, frozen supported scope and explicit contingency.
CI waiting can extend elapsed time. The release-split record contains the exact
row mapping, gate exits and estimate breakdown. Earlier dated checkpoints below
retain their historical counts/scope; their 29-row or expanded-release closure
requirements no longer govern 0.6.0.

The [flat implementation checklist](graph-engine-flat-checklist.md) breaks these items into individually checkable slices, including completed foundations, remaining core work, deferred integrations, and architecture changes.

The owner's first-pass answers, accepted recommendations, and remaining open choices are recorded in the [2026-10-20 design responses](history/2026-10/graph-engine-design-responses-2026-10-20.md). The companion [open-questions appendix](open-questions-appendix-2026-10-20.md) collects remaining choices as A01-A17, with provisional suggestions and the staged roadmap references.

Groggy's original vision is a Rust graph engine with a Python API, separate topology and columnar properties, tracked changes, connected graph and table views, and graph analytics. See [Origins & Design](../../docs/concepts/origins.md), [Design Decisions](../../docs/appendices/design-decisions.md), and the [temporal extensions plan](temporal-extensions-plan.md).

The concrete integration target is [Graphiti](https://github.com/getzep/graphiti/blob/main/README.md): Graphiti produces episodes, entities, facts, provenance, time fields, and embeddings; Groggy stores and queries them. This plan does not assume Groggy performs Graphiti's LLM extraction. Graphiti's [driver interface](https://github.com/getzep/graphiti/blob/main/graphiti_core/driver/driver.py) defines the eventual backend compatibility target.

The stages describe related work, with Graphiti-specific integration and retrieval deferred until the Groggy core is finished. Each item may call for verification, repair, completion, or a new capability. Item numbers remain continuous so individual work items are easy to reference. The owner's "number 25" in the later flat list means the Graphiti ingest adapter, numbered 20 here; its "number 27" means lexical search, numbered 22 here. The related Graphiti driver is numbered 25 here.

## Retained workload/source components qualified — 2026-12-18

The [six-case retained corpus](history/2026-12/retained-archive-corpus-2026-12-18.md) now covers
up to 128 revisions, 256-wide vectors/1,024-byte text, a hub and shared immutable
foreign sources. All 24 before and 24 after observations pass. [Typed frozen-source payloads](history/2026-12/frozen-source-typed-values-2026-12-18.md)
then remove whole intermediate JSON value trees from retained source documents,
using the shared codec while preserving old content IDs/readers. Twelve matched
controls show requested save/recovery peak reductions of 40.3%/47.7%; twelve
one-node public-Python controls retain modestly higher medians/overlapping ranges.
Exact b6742b0f qualifies at 1,970 native / 5,463 Python / 347 examples and all
21 required jobs / 19 wheels. This completes those bounded 10.4/32.1/32.2/AR6/AR7
components, not their broader parents. All 268 IDs/titles/states, 228/40 inventory
and 22/6/1/11 allocation remain unchanged. No new API, version, feature deferral,
master row, release gate or universal production budget.

## Typed archive payload component qualified — 2026-12-17

Pool/history documents now share the native typed portable codec instead of
retaining complete intermediate JSON trees. [Finite component and
qualification](history/2026-12/archive-typed-values-2026-12-17.md) include old/new reader
interoperability, strict unselected-value corruption controls, 32 paired
10k/100k runs and separate million-scale controls. Requested 100k save/recovery
peaks fall 35.2%/53.3%, with lower process RSS in those runs. Native 1,967 /
Python 5,463 / docs 347 and 21 required jobs / 19 wheels qualify exact bf8cff6a.
This completes that bounded 10.4 / 32.2 / AR6 / AR7 component, not its broad
parents. All 268 IDs/titles/states and 228/40 inventory, allocation 22/6/1/11,
remain intact. No new API, format version, feature deferral or production-budget
promise.

## Archive allocation component — 2026-12-17

Existing 10.4 / 32.2 / AR6 hardening now removes two disposable validation
copies. The [paired report and qualification](history/2026-12/archive-validation-memory-2026-12-17.md) records fewer allocation calls/volume, modest save
requested-peak reduction, unchanged recovery peak and mixed whole-process RSS.
Fresh exact-source qualification passes for the changed source, including the
standard full CI native suite and local Mac focused/Python gates; no older
result is credited to it. This completes that bounded component, with no new
stable rows, release gates, API/format changes or broader scale closure.
Original 228/40/268 inventory and 22/6/1/11 allocation remain intact. The prior
baseline's consumed temporal-plan explanation is corrected without replacing
measured data.

## Bounded 0.6.0 release gates qualified — 2026-12-16

The supported read, mutation/execution/ownership and storage/workflow inventories
now have finite exits, with current source-qualified documentation/artifacts.
[Current release status](../../RELEASE_STATUS.md) links all four gates. Native
entity conversion, directed parallel lookup and ordinary node retained-group
expansion are repaired and compatibility logic is consolidated. The shared
application fixture computes query/index/table/path/matrix results after topology
changes, tracked restoration and archive/journal close/reopen.

Runtime dc5447d5 passes **1,962 native / 5,463 packaged Python / 347 examples**,
strict Clippy/fmt, serial recovery and **21 required platform jobs / 19 wheels**.
Alternate packaging passes 36 workflow/ownership cases. The existing directed-
ring benchmark is rerun at 1k/10k/100k with 15 observations; measured costs and
limits are retained in the [storage exit](release-storage-inventory-2026-12-16.md).

Master remains **228 checked / 40 open / 268 rows**, allocation 22/6/1/11. These
are bounded release-gate exits, not newly checked original-vision parents. The
approved 0.6.1 hardening/consolidation and later-feature scope remains intact.
Next: review the source-qualified candidate and final release action; no tag,
upload or package publication is implied. Any new runtime change reopens its
relevant qualification. Earlier dated scope/estimate blocks remain historical.

## Composite-reader component completed — verified 2026-12-16

Meta related-entity reads now propagate failed expansion instead of returning a
successful neighbor prefix. Both wrappers recognize compact legacy integer group
references; hierarchical fallback no longer filters away construction errors.
Seven new cases preserve pinned contents, foreign-source identity/write rejection,
legacy large IDs, absent/live neighbors and ordered live edge endpoints.
[Exact-source closeout and remaining gate](history/2026-12/composite-entity-reads-2026-12-15.md).

Runtime 0fe26eda passes **1,954 native / 5,463 packaged Python / 347 examples**,
strict Clippy/fmt, serial recovery and **21 required platform jobs / 19 wheels**.
This closes the named composite-reader component, not the entire supported-read
gate. Next: reconcile a finite supported-read inventory with existing contracts
and conformance evidence, then supported mutation/execution acceptance paths.
Master remains **228 checked / 40 open / 268 rows**, allocation 22/6/1/11;
no new stable rows, policy decisions or feature deferrals.

## Four related-entity adapters implemented — 2026-12-15

The first named component of the approved 0.6.0 split is implemented: base
Subgraph returns its selected nodes; component/filtered/neighborhood conversions
share canonical captured entity reads, preserve explicit live behavior and retain
checked scalar writes. Source-aware membership rejects foreign integer-ID
collisions and unqualified-owner inference. Seven baseline failures are repaired;
ten integration cases and one legacy-history unit control cover the boundary.
[Implementation, exact-source qualification and remaining gate](history/2026-12/related-entity-reads-2026-12-15.md).

Master remains **228 checked / 40 open / 268 rows**, allocated 22/6/1/11. This completes the
four-adapter component, not the full supported-read gate or its broad parent rows.
Next bounded review: composite meta/hierarchical reader error propagation; then
the supported mutation/execution inventory. No new rows, feature deferrals or
owner-policy changes.

## Graph neighborhood sampler component completed — 2026-12-15

Existing **02.2 /03.2** now has checked frozen Graph.neighborhood /
multi_neighborhood /k_hop_neighborhood /unified_neighborhood and raw sampler
adapters. Receiver capture avoids mutable-owner reborrows; canonical GraphView
traversal replaces duplicate BFS/induced-edge loops. Whole-seed preflight, direct
IDs/metadata/order/duplicates/zero-hop/counters and actual shared-owner writes are
preserved. Python retains the native pin directly.
[Finite exit, qualification, costs and remaining scope](history/2026-12/neighborhood-sampler-reads-2026-12-15.md).

Exact243c9f0c passes **1,936 native /5,463 packaged Python /347 examples**,
strict Clippy/fmt and serial recovery; **21 platform jobs /19 wheels** pass.
Downloaded source matches509 production files and packaged Python matches63 files.
Three native timing reports retain616 observations, including first versus
repeated captured-source queries. Bounds and all samples remain in the closeout.

Master remains **228 checked /40 open /268 stable rows;29 release-scope /11 deferred**.
This completes the four-helper/raw-sampler component recorded as next in the
preceding closeout. Broader alternate/specialized conversions, raw history and
reader-domain certification remain open; no new rows or feature deferrals.


## Native entity traversal adapter component — 2026-12-15

Existing **02.2 / 03.2** now share checked canonical/compatibility node helpers:
active source/target validation, shared owner reads and frozen selected outputs.
Neighborhood metadata/IDs and existing path kernel/ties/target order/duplicates remain;
one weak-cached immutable source serves each path batch. Four reproduced regressions
are repaired, plus handle compatibility and the executable Rust example.
[Contract, source-qualified gates, costs and remaining scope](history/2026-12/entity-traversal-reads-2026-12-15.md).

Exact 61b2edd5 passes **1,929 native /5,456 packaged Python /346 examples**,
strict Clippy/fmt and serial recovery; **21 platform jobs /19 wheels** pass.
Downloaded sdist matches509 production files; packaged Python matches63 files.
The closeout retains receipts and full cold-versus-retained-source measurements.

Master remains **228 checked /40 open /268 stable rows;29 release-scope /11 deferred**.
This completes the finite node-helper component. Low-level samplers, alternate
entity conversions and broader reader/liveness/direction certification remain in
the existing parents. No new stable rows, policy decisions or feature deferrals.


## Latest measured numerical component — 2026-12-14

Existing 29.6/29.26 now has [native callback wire/metadata copy reduction](history/2026-12/matrix-callback-wire-2026-12-14.md)
at 7b8383c4, with 1,924 native/5,456 packaged Python/346 maintained examples, strict
Clippy/fmt, serial recovery and 509 production/63 packaged-file matches passing.
Native allocation, real Python callbacks and apply-to-list controls retain all
cases and remaining costs. Parent performance/workload/peak/SIMD gates remain
open; reader/pipeline/storage/conformance priorities keep their global order.
Master 228 checked/40 open,29 release-scope/11 deferred; no new rows or deferrals.

## Current execution direction — 2026-12-14

**29.3 current arrays, 29.4 current matrix operations and 29.5 current factor/
derivative contracts are complete** within their source-qualified finite exits.
The latest [decomposition closeout](history/2026-12/matrix-decomposition-closeout-2026-12-14.md)
at 2b6f63fe passes 1,921 native, 5,454 packaged Python and 346 maintained examples,
strict Clippy/fmt, serial recovery and 509 production/63 packaged-file matches.
Unsupported tracked solvers reject before numerical work; explicit detachment
preserves original bindings/gradients. Existing factor derivatives compose within
their documented domains. Cross-platform qualification remains separately pinned.

Inventory **228 checked /40 open;29 release-scope /11 deferred**. Next finite numerical
priority is existing 29.6/29.26's [measured callback/wire copy-cost target](history/2026-12/matrix-callback-performance-followup-2026-12-14.md),
without changing shape, precision, ownership or tracking contracts. Broader
workload/peak-memory/SIMD/GIL budgets retain 29.6/29.26 and 32.1/32.2. No new stable
rows or feature deferrals. Earlier execution checkpoints below are historical.

## Earlier execution checkpoint — 2026-12-13

The owner requested progress through major milestones. **07.4, 07.3, 08.3,
17.1, 17.2, 09.4 and 32.3 are complete** within their documented finite exits.
The latest [32.3 analytics closeout](history/2026-12/captured-read-indexes-2026-12-13.md) at
**4c2a7de5** combines the existing 55-case numerical corpus with captured-read and
complete native graph-kernel allocation/timing controls, public reference checks,
and a measured lazy-index repair. All **1,875 native / 5,342 packaged Python tests /
341 examples / 21 qualification jobs / 19 wheels** pass; publication is skipped.
Observed public call reductions about 31–46% apply only to the loaded synthetic
fixtures; first-use and warm-row costs are explicit. The preceding
[regression investigation](algorithm-regression-investigation-2026-12-13.md) and
[09.4 ordinary mutation closeout](history/2026-12/ordinary-mutation-closeout-2026-12-13.md) retain
their exact historical sources and boundaries.

Current inventory: **225 checked / 43 open**, including **32 release-scope and
11 deferred**. No new rows, unrequested deferrals or retired original features.
32.1 still owns representative workload/budget choices; 32.2 still owns broader
ingest/history/recovery scaling. Next finite priority is existing **10.4 optional
durable request-ID receipts**, already approved under A16.2. Additional widths,
branch schemas, broad broadcasting and service deployment stay deferred per the
[owner scope decisions](release-scope-decisions-2026-12-08.md).
Earlier checkpoints below are historical.

**Schema decision and deferral (2026-12-08, A07.1 / 08.3):** Keep one installed
graph-wide schema policy governing all working branches for 0.6.0. Use explicit
compatible migration stages and keep historical states readable. **Branch-specific
schema policies are deferred beyond 0.6.0**, retained as future work rather than
a release blocker. Switching to an incompatible branch still requires explicitly
installing a compatible policy. The finite 08.3 enforcement review is now complete; see
[schema evolution exit](history/2026-12/schema-evolution-exit-2026-12-08.md).

## Earlier checkpoint — 2026-11-18 (historical)

The [capability matrix](../../docs/api/capability-matrix.md) publishes 50 feature
families, all 105 declared Python exports and coverage of all 268 stable checklist
rows. Rust/Python availability, applicable persistence, native/Python evidence,
limits and unfinished scope are separate fields; method existence is not proof.

**217 checked / 51 open**, with **42 open expanded-release rows and nine deferred**.
AR7.6 (display foundation) and 34.1 (capability publication) close existing rows;
no original feature is retired and no checklist rows are added. Broader API,
service, execution, numerical/scale and documentation work remains explicitly open.
The pinned runtime is cfc5628c; the linked receipt records its qualification.

Earlier checkpoints and publication descriptions below are historical. In
particular, ordinary mutations now publish by default and explicit restoration
requires a chosen mode; old manual-default/TODO text is not the current contract.
Use current matrix/decision/API contracts where dated implementation notes differ.

## Earlier checkpoint — 2026-10-26 (historical)

The flat checklist has **205 checked / 63 open entries**, including overlapping
parents. Effective reconstruction (16.2), property history/unsets (11.2), exact
owned snapshots (12.2) and branch lifecycle (14.1) are complete within their stated
contracts. Certified outer pipelines/import baselines complete components of
09.4b.2. Explicit history pruning and full owner-domain purge close core retention
15.1/15.2/06.3. Rewiring/reversals and merge planning are next; raw native
escapes/defaults and wider storage platform/migration/scale work remain. Full retained archive/import (10.3) is complete; explicit locked
Unix recovery baselines and journal replacement complete part of 10.4. Graphiti remains deferred. See
[the current priority slice record](history/2026-10/priority-slices-2026-10-26.md) for commits,
verification, measured costs and the fixed next-work inventory.

## Publication foundations already implemented

1. **Completed on this branch:** the existing `set_node_attrs`, `set_edge_attrs`, and column setter paths collect all inactive or unknown IDs and duplicate assignments before writing, with attribute and input positions in the error. Duplicate assignments are rejected as an implementation choice pending owner review. Vectorized pool writes and current Rust/Python entry points remain in use. Python conversion errors now aggregate with read-only Rust preflight diagnostics before rejected calls return.
2. **Explicit batch API implemented in Rust and Python:** `GraphBatch` combines node/edge insertion, property updates, and removals. It validates semantic errors against the proposed resulting state before calling existing bulk writers. This establishes all-or-nothing behavior for rejected input in a single-process graph; crash-safe rollback and durable publication belong to the storage milestone.
3. **Batch publication implemented; legacy migration pending:** `apply_batch` checks the expected state and publishes one typed delta and state on success. Existing `commit`/`checkout` and direct mutation methods remain callable with their current manual-commit behavior. Route those direct methods through one-operation batches only with a compatible transition and explicit tests.
4. Optional schema enforcement now checks the complete proposed batch result before allocation, using the same rules as explicit auditing. It validates new and unchanged surviving entities, combines label/property changes, and excludes explicit/incident removals. Ordinary Graph policy is per call/session; the checked writer publishes direct/bulk methods, and DurableGraph persists an installed policy.
5. Rust and Python tests now cover multiple semantic errors with zero writes, stale-state rejection, one successful state publication, and an unchanged older snapshot. Journal failure injection now covers write, sync, rollback and sync-before-memory boundaries; future secondary indexes still need equivalent checks.

## Architecture refactor thread (cross-stage)

These are changes to the *existing* engine's internal responsibilities, not a replacement engine or a new prerequisite contract. Make each change behind the current Rust and Python APIs. Record current behavior with focused conformance tests first, distinguish intentional behavior changes from structural refactors, and measure hot paths before and after. The companion design workbook prompts decisions on ownership, view lifetime, and history representation before implementation.

- **AR1 — One authority for active topology (items 1–3, 18, 28).** `GraphSpace` owns live node and edge membership; `GraphPool` owns allocated slots and columnar values. Route public reads, indexes, views, and algorithms through the same active-state check. Retain tombstones or stored slots where history needs them, without treating allocation as liveness.
- **AR2 — One adjacency and direction policy (items 3–4, 21, 28).** Build a narrow internal topology read interface over the existing topology machinery. It must return edge IDs and endpoints consistently for directed and undirected graphs, parallel edges, self-loops, and historical snapshots. Remove algorithm-local choices about reverse edges. Avoid virtual dispatch on hot paths unless benchmarks justify it.
- **AR3 — One coordinated mutation and typed change record (items 5, 9, 11–15).** A successful mutation updates live state and records the actual before and after values, identity, and topology change together. Commits, diffs, reset/revert, and snapshot reconstruction consume that record. Establish failure and rollback behavior before exposing transactions; do not infer history later from column offsets or placeholder strings.
- **AR4 — Explicit view and table ownership (items 12, 26–27).** Implement the accepted pinned, immutable view semantics: a later parent mutation does not change an older view. A write routed through a view checks its expected version and returns a new view or conflict. Decide whether graph tables are borrowed views or materialized results where current code and documentation disagree. Preserve existing public methods through a compatible migration.
- **AR5 — A smaller coordinator and thin adapters (items 19, 21, 25, 30).** Keep `Graph` as the stable public facade while moving mutation coordination, topology reads, history, and table conversion into cohesive internal components. Keep FFI limited to translation, and put Graphiti episode, provenance, UUID, and temporal mapping in an adapter above the core. Split crates or files only where this yields a real responsibility boundary.
- **AR6 — Honest persistence boundary (items 10, 20, 25, 33–34).** Decide whether Groggy is an in-memory engine with export or Graphiti's durable system of record. If durable, persist snapshots and the typed change record with versioned recovery and migration. Keep existing export functions distinct from a transactional storage guarantee, and make incomplete or no-op public operations explicit rather than silently succeeding.

## Current completion order — 2026-10-22

Module consolidation is now implementation work in flat-checklist **AR7.1–AR7.11**,
with the inventory complete and module moves still open. Preserve the original
34 roadmap items and existing functionality/imports. Start with matrix and shared
array/numeric foundations, close the numerical gates, then entity/view ownership,
exact state/history/time, durable lifecycle, query/table/algorithm/pipeline surfaces
and the core release/service gates. Verification runs throughout; Graphiti-specific
integration remains behind the core milestone and stays on the full roadmap.

The [finish priorities](roadmap-finish-priorities-2026-10-22.md) map checklist IDs to
dependencies and specific workbook questions. Module moves and already-decided
correctness work can proceed while the owner completes the workbook. Blank
answers do not settle new mutation, temporal, merge, purge or service policy.

## Stage 1 — Verify and repair core invariants

Preserve Groggy's established graph model and make its behavior consistent across public APIs. The one-node, zero-edge graph is the smallest meaningful graph; an empty `Graph` is also supported as a construction state. This stage tests and repairs implementation against the existing contract.

1. **Verified baseline on this branch — codify the existing engine contract.** The focused Rust and Python conformance checks cover empty construction, default and explicit direction, and the one-node, zero-edge minimum. The [contract baseline](engine-contract-conformance.md) records established rules and routes known gaps to their later items. Extend the suite as each contract area is repaired rather than treating this baseline as proof that all APIs already conform.
2. **Core live-state read audit completed on this branch.** `GraphSpace` membership gates graph attribute and topology reads, including `incident_edges`; node/edge entity handles and subgraph attribute helpers now route through checked `Graph` reads instead of retained pool slots. Focused Rust and Python checks cover removed entities. Low-level `GraphPool` inspection remains separate from a live graph view; algorithm-specific traversal and direction issues remain in items 3 and 28.
3. **Core direction paths repaired on this branch.** Edge lookup/filtering, BFS/DFS, shortest path, all paths, adjacency matrices, and pathfinding CSR cache now apply graph direction. Focused Rust and Python checks include a one-way edge and an undirected control. Algorithm-specific definitions, including weak/strong components, remain under item 28; parallel-edge path identity remains under item 4.
4. **Edge instance identity verified on this branch.** Parallel edges and self-loops retain distinct stable IDs across storage and recorded snapshots. Shortest path now returns the edge instance selected by its weight, and all simple paths retain parallel edge instances rather than reconstructing an arbitrary edge afterward. Rust and Python checks cover these rules. Explicit edge relationship types belong to item 8; endpoint rewiring belongs to item 13.
5. **Mutation validation repaired on this branch.** Creation parses properties and checks reserved node fields before allocating IDs. Bulk property writes and removals reject inactive, unknown, and duplicate targets before writing. Conversion and semantic errors aggregate across decodable rows and columns, retaining original input positions. Rust/Python tests verify rejected calls preserve state and IDs. Zero-count Rust node allocation now returns an empty list without changing IDs or activating nodes; the pool also handles zero explicitly. External-ID uniqueness, schema, and automatic publication follow in items 6, 8, and 9. See the [conformance record](engine-contract-conformance.md).
6. **Managed external identities implemented on this branch.** Rust/Python node and edge upserts preserve IDs, reject conflicts before allocation, and make identical payloads a no-op. One namespace spans entity kinds, groups and retained branches. Renames/removal retain reservations; snapshots read pinned identities. Legacy UID mappings reject ambiguity. See the [identity API](../../docs/api/external-identity.md). Durable reservations and purge remain items 10 and 15.
7. **Complete the 0.6.0 property model — current types and value-change semantics complete; additional widths deferred.** Row 07.4 now verifies all 23 current variants through typed node/edge replacements, null/absence/unsets, exact upsert identity, recorded/effective history, retained archive, journal replay, backup and explicit compaction. Malformed compact/compressed/JSON inputs reject before mutation. F64 defaults and native UTC instant/date/duration are implemented. Row 07.3 is complete within the owner-approved current numeric-width scope and qualified portability exit; additional unsigned/other widths are deferred beyond 0.6.0. See [07.4 closeout](history/2026-12/value-change-semantics-exit-2026-12-08.md); active JSON export remains narrower than retained graph storage.
8. **Semantic kinds and explicit schema audit implemented; enforcement open.** Multiple versioned node labels remain independent of base/meta storage identity; edges carry an optional named relationship type. Shape checks run before checked creation, bulk updates, upserts and mixed batches. Optional schema auditing reports required/nullable/type violations for every matching label/type without mutating state. See [kinds/schema API](../../docs/api/kinds-schema.md). Item 9 adds schema-controlled batch publication; graph-wide enforcement still needs a compatible checked direct-write path; schema policy versioning and ontology migration remain open.

## Stage 2 — Durable writes and graph history

Make changes atomic and persistent, then complete the Git-like history promised by the original design.

9. **Implement atomic write batches and transactions.** Rust/Python `GraphBatch` now publishes one in-memory state for a validated mixed write using existing bulk paths. Optional Rust/Python schema-controlled publication now checks the whole proposed resulting state before allocation, including unchanged survivors and implicit edge removals. On ordinary Graph, policy remains per call/session; DurableGraph can install a persistent global policy. A checked `writer` session now publishes direct/bulk operations through batches while retaining legacy APIs. Automatic publications carry engine-recorded time, batch effective-time defaults and validated per-change overrides. Mixed batches and checked upserts now coordinate managed identity columns/reservations with publication. The checked publication milestone now includes synced durable journal/replay, global installed-schema enforcement and expected-head checks. Legacy manual mutation remains explicitly separate; pooled/meta mutations and service concurrency remain outside this checked surface. Publication records deltas and one engine-assigned recorded time for the batch.
10. **Build durable storage and recovery.** Version 2 active graph export now preserves inline logical property types and rejects unsupported pooled references; it is not a complete engine backup. DurableGraph now provides a versioned checksummed CBOR journal preserving checked inline writes, allocation counters/reservations, schema revisions, configuration, branches, typed history and original clocks. Restart, partial records, corruption, subprocess exit and injected I/O failures are tested in Rust/Python. Full-journal backups now use a verified synced temporary file and publish without overwriting; they reopen with the ordinary recovery path. Stored membership and backing pool data now survive deactivation, reset and branch switches; pooled/meta serialization is still rejected. Remaining: durable subgraph/meta contents, importing existing graphs, periodic checkpoints, compaction, format upgrades and bounded recovery. See [storage guarantees/limits](../../docs/api/durable-storage.md).
11. **Complete property history.** The first slice made commits resolve typed node and edge values and added tests for historical reads. Finish coalescing, deletion, unset/null distinctions, effective and recorded times, and all supported value types before treating the history contract as complete.
12. **Make snapshots and state switching exact.** The first slice preserved direction and ID allocation across snapshots and branch switches. Retained subgraph membership, endpoints and old column indices now survive state switching because the selected space is rebuilt without replacing the pool. Missing meta referents reject before allocation; detached snapshot materialization rejects absent backing references. Extend reconstruction to all configuration and portable/pinned referents, bound repeated-switch column allocation, and verify state-pinned reads independently of the working head. See [retained subgraphs](../../docs/api/retained-subgraphs.md). Treat an explicit `commit` as a requested immutable checkpoint of the current published state after a compatible migration; automatic batch versions and deltas remain the source for reconstruction between checkpoints.
13. **Complete diff, revert, and reset semantics.** `reset_hard` restores the recorded state and preserves allocated IDs. Rust and Python `diff_commits` now compare reconstructed states in either direction, including typed property before/after values and topology, with deterministic ordering. Endpoint revisions and explicit tracked/reference restoration are complete; see the 2026-10-27 exit receipts. Explicit retention/purge remain separate operations.
14. **Branches and merges.** Checked native/Python/durable three-way publication, exact typed conflict resolution, first-parent clocks and two retained parents are complete within the documented domain; see `merge-publication-exit-review-2026-10-27.md`.
15. **Define retention and garbage collection.** Preserve referenced commits and provenance while allowing compaction of unreachable history. History-only reachability collection, exact raw-column compaction and optional orphan-value reclamation are implemented, including verified durable replacement (`pool-compaction-2026-10-26.md`). Explicit previewable purge now reclaims orphan entities/groups/names with complete retained owner-domain closure, permanent ID intervals, sparse endpoint reclamation and verified durable replacement (`retained-purge-2026-10-26.md`). Broader platform/scale/scheduling remains in its original scope.

## Stage 3 — Temporal knowledge graph ingest

Complete Groggy's temporal and provenance primitives. The Graphiti-specific ingest adapter at item 20 is deferred until the core graph, history, view, table, query, and analytics work is finished.

16. **Add effective time separately from recorded time.** Graphiti facts have valid and invalid times, and property changes also need an effective timestamp. Use an explicit per-change time when supplied, otherwise the batch's publication clock; the engine separately records when the batch was accepted. Reconstruct a branch-scoped graph view for “what was true at T”, using the latest published version on that branch at view creation. Apply a `recorded_by=U` cutoff only when the caller explicitly requests “what did we know by U?”; the resulting view remains pinned. This uses the same immutable view and graph-to-table interface as a present-state selection; derived subgraphs and tables inherit the state/time pins. The current `snapshot_at_timestamp` selects only a whole-second commit timestamp across all commits and is insufficient for these reads.
17. **Model episodes and provenance directly.** Store raw episode identity and content, the entities and facts derived from it, and links back to the source. Invalidate or supersede facts without erasing their evidence.
18. **Extend primary and secondary indexes.** Item 6 adds an allocation-lifetime external-ID index with active-state/group checks; historical identity lookup currently scans snapshot properties. Explicit immutable secondary indexes now cover selected/global label, edge type, endpoint/incidence/degree, property equality and exact numeric/temporal ranges. A11.1 owner decision (2026-10-27): keep secondary indexes transient and rebuild explicitly for changed or reopened state; no persisted definitions or automatic maintenance/recovery. Captures preserve correctness across update/deletion, branch switches, effective history and recovery. EffectiveTimeIndex adds indexed effective-time events, structural activation and exact property-value/absence intervals with explicit recorded cutoffs. GroupMembershipIndex completes retained source membership, nested links and direct/recursive selected root reverse references. The fixed 18.2 family inventory is complete; see `secondary-indexes-exit-review-2026-10-28.md`. Owner capture/build and finite pattern integration are complete in 21.1; broader legacy query migration remains 21.2. Allocation reservations retain their durable item 10 contract. See `captured-query-indexes-2026-10-27.md`.
19. **Expose one coherent Python API.** Mirror the Rust contract for IDs, transactions, queries, temporal reads, properties, and errors. Verify the built Python extension end to end; passing Rust tests does not establish Python behavior.
20. **Deferred — build a Graphiti data adapter.** After the Groggy core is finished, prove a round trip for Graphiti episodes, entities, facts, embeddings, attributes, UUIDs, group IDs, provenance, and time fields. Re-ingesting the same episode must be idempotent; invalidating a fact must preserve its history.

## Stage 4 — Queries, retrieval, and Graphiti driver

Finish Groggy's native graph query layer. Lexical, embedding, and hybrid retrieval at items 22–24 are deferred until the vector/matrix core is correct and the broader Groggy core is finished. The Graphiti driver at item 25 follows the deferred ingest adapter.

21. **Create a usable graph query layer.** Provide indexed node and edge selection, directed pattern matching, bounded traversal, property filters, temporal filters, ordering, and pagination. Define results independently of internal storage layout.
22. **Deferred — add full-text search.** After the core, index retained text such as episode content, entity names and summaries, and fact text; support ranked keyword retrieval and group filtering.
23. **Deferred — add embedding search.** After the vector/matrix library is correct and measured, store embeddings with dimensions and model metadata, support nearest-neighbor search, and keep search indexes synchronized with updates and persistence. This is distinct from completing the core vector library.
24. **Deferred — combine retrieval modes.** After the core, merge keyword, vector, temporal, and graph-neighborhood results with inspectable scores. Graphiti's search relies on this combination.
25. **Deferred — implement a Graphiti storage driver.** After the core and ingest adapter, implement Graphiti's required query, session, transaction, indexing, graph-operation, and search behavior. Serve operations natively where possible and implement the required query behavior for remaining calls; run Graphiti ingest and search flows against it.

## Stage 5 — Connected computing and analytics

Complete Groggy's broader structural-computing vision on top of a correct graph core.

26. **Make connected views trustworthy.** Implement the agreed immutable, state-pinned view contract. Current subgraphs can retain IDs while reading live parent values; audit and migrate those paths. Writes routed through a view must check its expected version and return a new view or conflict.
27. **Complete graph-to-table and table-to-graph operations.** Preserve the structural-computing vision: columnar filtering, joins, aggregations, bulk updates, and conversions should remain connected to graph identity and history rather than becoming disconnected copies.
28. **Correct core traversal and graph algorithms.** Validate start and end nodes, respect direction and active state, handle weights correctly, and reject unsupported inputs. Core BFS/DFS/path methods now reject inactive/unknown starts and endpoints. Checked Dijkstra paths reject invalid weights, decode compact integers, preserve reverse/parallel minimum distances, and retain tiny improvements. Algorithm/pipeline Dijkstra and weighted closeness share validation; f32 result overflow rejects before persistence. A* now shares weight/selection validation, rejects ambiguous markers and invalid/inconsistent heuristics, and preserves tiny improvements. Node betweenness now validates strictly positive weights, preserves shortest edge-instance multiplicity, fixes directed raw scaling, and rejects numerical overflow. Girvan–Newman now validates its undirected/positive-length domain, removes individual edge instances, and scores every visited partition against original topology, including the final allowed removal. Louvain/Leiden local moves now use actual modularity resolution, retain loops/parallel instances, and validate undirected/live selections and parameters. Leiden seeded ordering is repeatable without global RNG changes. Louvain now executes bounded multilevel aggregation with count-weighted coarse edges/loops, original-ID projection and objective-preservation checks; registry/Python defaults allow ten levels, with explicit one-level mode preserved. Leiden now runs bounded fast moves, constrained stochastic refinement and refined aggregation while carrying the broader partition into each quotient; connected output, preserved objective and visit bounds are tested. Scalar Python algorithm configuration now preserves f64 precision. Infomap now evaluates the two-level map equation with recorded uniform-node teleportation, bounded stationary flow, real seeded trials and independent entropy checks; hierarchical Infomap/acceleration remain open. LPA now uses immutable interned label values, real neighbor votes, explicit tie/direction rules, local seeded order, checked controls/live selections and nonpersistent component output, with exhaustive small-graph references. Connected components now uses consistent weak/undirected and strong direction policies, validates before cache reads, supports cancellation and verifies iterative kernels against exhaustive reachability. PageRank now honors undirected reversal and personalized dangling mass, checks controls/personalization/live selections, preserves explicit bounded-approximation diagnostics and returns nonpersistent f64 scores, with exhaustive small-graph linear-solve references. Closeness now handles undirected traversal consistently, exposes outgoing/incoming and harmonic/classic normalized/raw options, validates strictly positive lengths, preserves cache direction and returns nonpersistent f64 rows; exhaustive Floyd-Warshall references cover all supported variants. BFS/DFS wrappers now validate a unique selected presence marker and live/closed inputs, support cancellation, return exact nonpersistent integer rows and define deterministic DFS order independently of shared CSR history. Dijkstra now also validates one source marker before cache access, checks cancellation in heap traversal/before output and returns ordered nonpersistent f64 distances; exhaustive all-source zero-weight multigraph references cover its wrapper. A* now also returns exact nonpersistent path rows and f64 cost diagnostics, validates state/weights before cache reads and honors cancellation for trivial paths; exhaustive endpoint-pair references cover the follow-up. PCA now shares one checked matrix/visualization caller with scaled preprocessing/scatter, explicit singleton/constant behavior, retained labels and a thin Python projection method; analytic/NumPy SVD geometry checks cover its supported domain. Spectral now accumulates loop/parallel adjacency, preserves isolate zero modes, rejects directed input, separates threshold from normalization and enforces component-null-space/dimension rules with sorted native/Python row identity. Native operator and NumPy eigenpair references cover the slice. Flat layout now uses every real active edge with checked row identity and a native finite-difference-tested objective/gradient solver, replacing fabricated/truncated edges, detached gradients and placeholder forces/clipping. A thin Python method returns owned coordinates. Composite interleaving now alternates all child columns in checked chunks, with row-ID alignment, shape/control validation and stable weighted-average accumulation; the factory and thin Python matrix combiner share one native component. N-dimensional energy/force-directed layout now uses actual all-edge spring/all-pair repulsion energy and analytic gradients, checked controls/identity, owned warm starts, seeded factory initialization and bounded monotonic backtracking; independent derivative/topology tests replace placeholders. Dense t-SNE now fits entropy-calibrated symmetric affinities and normalized Student-t probabilities, applies exaggeration to attraction rather than learning rate, and checks analytic gradients/seeded row-preserving output with bounded descent. The native UMAP-inspired solver now checks exact neighbors and sample budgets, uses local distance weights and balanced derivatives, and preserves seeded owned identity with bounded finite step acceptance; its documented neighbor/spring model does not claim full UMAP fuzzy-set/cross-entropy equivalence. Realtime flat preprocessing now propagates failures through the owned matrix helper with row labels and strict supplied controls, and unknown layout names reject instead of broadcasting success. WebSocket layout acknowledgements now reflect actual engine completion/failure rather than premature success. Layout-change requests now prepare all fallible computation and timestamp work before publishing configuration, controllers, caches, animation and coordinates; failures preserve prior state and queues, while successful switches retain queued property/structural changes and emit a coherent envelope. Embedding/projection controls now also stage candidate configuration and computation before publication; string embedding requests reject unknown/ignored controls and acknowledge actual execution. Quality-only updates explicitly reject the previous no-op behavior. Other visualization/step-caller audits, quality computation, remaining realtime controls/visual error presentation and composite child-seed policy, plus external/stochastic/scale verification remain open. See [realtime layout errors](../../docs/api/realtime-layout-errors.md). See [UMAP-inspired projection](../../docs/api/umap-inspired-projection.md). See [t-SNE projection](../../docs/api/tsne-projection.md). See [energy embedding](../../docs/api/energy-embedding.md). See [composite embedding](../../docs/api/composite-embedding.md). See [flat layout](../../docs/api/flat-embedding.md). See [spectral embedding](../../docs/api/spectral-embedding.md). See [PCA projection](../../docs/api/pca-projection.md). See [Dijkstra wrapper](../../docs/api/dijkstra.md). See [BFS/DFS](../../docs/api/bfs-dfs.md). See [closeness](../../docs/api/closeness.md). See [PageRank](../../docs/api/pagerank.md). See [connected components](../../docs/api/connected-components.md). See [label propagation](../../docs/api/label-propagation.md). See [Infomap domains and limits](../../docs/api/infomap.md). See [community modularity](../../docs/api/community-modularity.md). See [pathfinding validation](../../docs/api/pathfinding-validation.md).
29. **Complete and optimize Groggy's vector and matrix libraries.** Keep the existing API design rather than pursuing NumPy syntax parity. Current arrays 29.3 and matrix operations 29.4 meet their finite provided-method/type/shape exits: checked arithmetic, reductions, dense/CSR storage, indexing/identity, real factors, general real-input complex results, solve/refinement/conditioning and PCA/spectral consumers have implemented native authority and independent regressions. [Matrix closeout](history/2026-12/matrix-direct-closeout-2026-12-14.md) retains exact gates and measured callback/transfer costs. Current 29.5 also meets its finite real factor/derivative exit, with unsupported tracked solvers explicitly rejected and original gradients preserved. Existing 29.6/29.26 owns production workloads, allocations/peak memory, SIMD and GIL/copy costs. Broader broadcasting/additional widths remain owner-deferred; original features are not retired.
30. **Finish the algorithm builder around corrected primitives.** Support repeatable graph and table pipelines, typed intermediate results, cancellation, and historical inputs. This fulfills the analytics vision after underlying computations are dependable.

## Stage 6 — Verification and operations

Prove compatibility and reliability at realistic scale, then document actual capabilities.

31. **Run differential and failure testing.** Compare core graph, query, and temporal behavior with Neo4j and graph-algorithm results with NetworkX on shared, clearly defined fixtures. Test restart and failed mid-batch writes. Defer Graphiti corpus comparisons, including duplicate episode ingest and search, until the adapter and driver are implemented.
32. **Measure and optimize the intended workload.** Benchmark ingestion throughput, indexed lookup, temporal reads, neighborhood expansion, vector/array and dense/sparse matrix operations at realistic sizes. Add hybrid-search benchmarks after that feature is implemented. Use results to improve memory layout, indexing, compaction, and concurrency.
33. **Finish operational tools.** Provide migration/version checks, backups and restore, integrity checks, observability, and clear limits for graph size, concurrent writers, and recovery time.
34. **Publish an honest capability matrix.** Mark features implemented only when their Rust API, Python API, persistence, and correctness tests meet the contract. Update old roadmap completion claims accordingly.

The near-term milestone is a coherent Groggy core: reliable writes, temporal reconstruction, immutable connected views and tables, native graph queries, corrected graph algorithms, and capable vector/matrix libraries, with persistence, reference-result comparisons, and failure testing. After that, items 20 and 22–25 provide Graphiti ingest, retrieval, and backing-database milestones. The remaining operations and scale work establishes production readiness.

Numerical item 29.10 completes the existing NumArray linear percentile path using shared typed kernels and explicit IEEE/rank behavior. Correlation is repaired in 29.11; arithmetic, ArrayArray and measured acceleration remain open.

Numerical item 29.11 completes the existing NumArray Pearson correlation path with typed centering, independent scaling and compensated normalized moments. It uses two O(N) scratch columns; benchmarking and other correlation surfaces remain open. ArrayArray and arithmetic operators are next under 29.3.

Numerical item 29.12 repairs checked matrix add/subtract and Python arithmetic with native scalar kernels, exact-zero divisor validation and preserved positional labels/empty shapes. Legacy Rust operator result-type migration, broader numerical overflow rules, NumArray expansion and ArrayArray remain open.

Numerical item 29.13 repairs ArrayArray f64 kernels and centralizes legacy attribute projection/multi-aggregation in Rust, preserving named keys. Table scalar floats remain f32; finite narrowing overflow now errors. Exact grouped i64 statistics, lossless f64 table storage, other grouped-table implementations and throughput remain open.

Numerical item 29.14 removes silent fallbacks from borrowed/owned Rust matrix +, - and * by returning GraphResult. Named methods and Python syntax keep their checked APIs. Product output sizing and positional row/column identity are checked; downstream Rust callers must handle the intentionally changed associated Output type. Integer overflow, stable dot products and other matrix operations remain open.

Numerical item 29.15 repairs GraphMatrix floating dot products with exact finite f64 accumulation and one rounding; f32 narrows afterward. Native/rational Python tests and matching dev profiles delimit the slice. Linear solves/inverse, integer/custom arithmetic, sparse/lower-level routines, remaining decompositions and production throughput still require work.

Numerical item 29.16 repairs dense floating solve/inverse using direct row-equilibrated partial-pivot elimination. Multiple RHS, source/coordinate identity, scale-aware behavior and explicit domain/range errors have native and rational Python coverage. Condition estimates/refinement, integer arithmetic, remaining indexing/reductions, sparse/complex solvers and remaining decompositions still require work.

Numerical item 29.17 checks built-in integer GraphMatrix add/subtract/Hadamard overflow and matrix-product i128 accumulation/output conversion. Arbitrary precision, other integer backends, exact grouped integer reductions and remaining matrix/sparse/decomposition/conditioning work remain open.

Numerical item 29.18 repairs integer-only ArrayArray sum/mean/std precision through typed native reductions for both single and multi aggregation. Explicit float projection, mixed-type working limits and f32 materialization remain documented; other grouped-table paths and storage widening are separate.

Numerical item 29.19 repairs owned column/2D selection, raw Python slicing/masks, logical reshape and transpose with explicit validation, identity and empty-shape behavior. Remaining reductions, lower-level views/lazy/sparse paths and general decomposition/performance work remain open.

Numerical item 29.20 establishes canonical CSR construction/access/update/clone and native/Python checked-consumer correctness, with dense output semantics. Efficient sparse kernels, sparse factorizations, lower-level backend coverage and production-scale evidence still remain under 29.4/29.6.

Numerical item 29.21 introduces a checked i128 fast path for integral-valued floating dots, retaining exact transitions to reference bins. Matching dev profiles measure integral and fractional-control workloads; this does not close release-scale throughput, generic fractional acceleration, allocation accounting, SIMD or GIL work.

Numerical finish status after 29.15–29.21: floating dot accuracy, direct floating solves/inverse, checked built-in integer arithmetic, typed grouped integer statistics, owned indexing/transforms, canonical CSR basics and an initial measured dot fast path have concrete slices. The six broad areas are not complete. Flat items 29.22–29.26 explicitly retain remaining reductions, conditioning/real factorizations, general complex eigen/gradients, efficient sparse kernels and production performance gates; parent items 29.3–29.6 remain open.

Numerical item 29.22 repairs GraphMatrix global/axis/trace and legacy column reductions, with typed stable kernels, checked Rust results, explicit IEEE/empty behavior and preserved sample/population conventions. Remaining work is now 29.23–29.26 plus lower-level/neural reduction consistency and production performance; the parent numerical categories remain open.

Numerical item 29.27 repairs real QR with bounded economy Householder factors and checked scale/domain/identity behavior. Wide shapes migrate to m×k and k×n. Cholesky/LU/determinant/rank/conditioning/refinement and least-squares work still remain under 29.23.

Numerical item 29.28 repairs finite real Cholesky using scaled relative symmetry checks, accurate residuals and explicit positive-definite/range/dtype validation. LU/determinant/rank/condition/refinement/least-squares work remains under 29.23.

Numerical item 29.29 repairs finite real LU and determinant/slogdet with partial pivoting, singular/empty support, checked factor range/identity and bounded cubic work. Rank, condition estimation, residual/refinement and least squares remain under 29.23; complex/sparse variants and production performance remain separate.

Numerical item 29.30 repairs rectangular/scale-aware numerical rank and adds an independent normalized 2-norm condition estimate with native/Python APIs and singular-spectrum references. Residual reporting/refinement and least squares are the remaining 29.23 solver slices.

### Item 29.31 — Solve diagnostics and refinement, 2026-10-21
Add owned native SolveReport and thin Python tuple without changing solve/inverse. Report a normwise backward-error estimate against original coefficients using exact-dot rounded residuals and log norms; it is not a forward-error/certified guarantee. Bound correction attempts to 16 and accept only strict improvement after output-dtype rounding, preserving coordinate identity and explicit range failures. Repeated dense refactorization is deliberate initial scope; factor reuse, sparse refinement and performance remain open. See docs/api/matrix-solve-refined.md.

### Item 29.32 — Remove hidden SVD truncation, 2026-10-21
Follow-up inspection found a spectral floor in the underlying SVD that overrode the explicit numerical-rank cutoff and could report infinite condition for a diagonal matrix with a resolved tiny singular value. Rotate nonzero columns and retain computed nonzero norms instead. Preserve bounded convergence/basis errors rather than invent missing directions. Add diagonal tests through 1e-300 alongside existing decomposition references. Finite-precision rank uncertainty remains explicit.

### Item 29.33 — Real minimum-norm least squares, 2026-10-21
Use the bounded in-house real SVD to solve rectangular/rank-deficient multiple-RHS systems, retaining components above an explicit relative cutoff (default shared with numerical rank). Normalize finite floating coefficients/RHS, use accurate dot projections/reconstruction and preserve owned unknown/RHS identity. Reject shape/dtype/cutoff/convergence/working-range failures. Empty/zero systems return the minimum-norm zero result. Dense full factors and repeated allocation remain explicit costs; sparse/thin optimization, gradients and release throughput remain open. This finishes the bounded real factorization/diagnostic list in 29.23, while 29.24–29.26 remain open. See docs/api/matrix-least-squares.md.

### Item 29.34 — Dedicated complex eigen result, 2026-10-21
Implement the caller-selected separate result with f64 real/imaginary eigenvalues and owned real/imaginary eigenvector matrices, retaining the real symmetric API. General finite real-input eigenpairs use in-house bounded shifted complex Householder QR/full similarities, local deflation, independently scaled trailing shifts, triangular back substitution and residual/basis checks. Reject defective/unresolved bases, convergence and range failures explicitly. This dense reference does not claim Hessenberg/implicit-QR performance, balancing, complex input, certified forward bounds or gradients. Decomposition differentiation and sparse/performance work remain open under 29.24–29.26. See docs/api/matrix-complex-eigen.md.

### Item 29.35 — Explicit Cholesky derivatives, 2026-10-21
Add native/Python cholesky_jvp and cholesky_vjp using owned outputs and shared scaled triangular/dot kernels. Define symmetric tangents and symmetric Frobenius cotangents explicitly: an off-diagonal pair contributes twice the returned entry. Upper-factor cotangents are irrelevant but must be finite. Preserve forward SPD/domain validation, dtype/coordinate identity and explicit working-range errors. Independent central differences and adjoint checks cover the math; tape integration, other decomposition derivatives and cached/blocked/sparse/performance work remain open. See docs/api/matrix-cholesky-derivatives.md.

### Item 29.36 — Cholesky automatic tape integration, 2026-10-21
Track checked forward Cholesky factors and add native Operation::Cholesky forward/backward delegation to the same factor and symmetric Frobenius pullback. The current backward seeds ones and clears prior gradients; explicit VJP remains available for arbitrary cotangents. Validate the bound input snapshot against values used for the tracked forward and reject stale values until explicit disable/rebind. Later source mutation leaves the completed forward snapshot stable. Native/Python chained, repeated, empty/f32, finite-difference and stale/post-forward mutation tests cover this operation. Broader tape ownership, mutation, branch merging, general grad metadata/locking and other decomposition gradients remain separate. See docs/api/matrix-cholesky-derivatives.md.

### Item 29.37 — Symmetric eigen and thin SVD derivatives
Implement native/thin Python eigen_jvp/eigen_vjp and svd_jvp/svd_vjp with separated-spectrum/full-rank policies, accurate dot operations, checked normalized rescaling and symmetric Frobenius input gradients. Thin SVD output excludes arbitrary full null-space completions. These explicit calls own outputs; automatic routes and complex derivatives remain in the numerical completion queue. Full locked offline native suite and 269 rebuilt Python numerical regressions passed; focused Clippy passed excluding the existing sort/match categories. See docs/api/matrix-spectral-derivatives.md and notes/planning/numerical-completion-pass.md.

### Item 29.38 — QR/LU derivative kernels
Add explicit qr_jvp/qr_vjp and lu_jvp/lu_vjp with checked analytic kernels and triangular solves. QR requires a resolved leading block and locally stable Householder signs; LU holds permutations fixed and rejects unresolved pivot ties/rank loss. Ignore structurally fixed cotangents only after finite validation. Native full suites and 280 rebuilt Python numerical regressions passed; focused Clippy passed excluding existing sort/match categories. Automatic output routes and performance remain in the completion pass. See docs/api/matrix-triangular-derivatives.md.

### Item 29.39 — Checked lower matrix/backend kernels
Extract the shared typed Product reference, align GraphMatrix.matmul/multiply and lower UnifiedMatrix arithmetic/reductions/logical materialization, and validate raw backend slices/concrete types before pointer casts. i128's historical Int64 dtype tag is not a valid raw memory layout; typed matrix kernels continue supporting it while raw wrappers reject. Native GEMM/element outputs are prepared before publication, and malformed dense strides return errors. Full locked offline native suites and 280 rebuilt Python numerical regressions passed; focused Clippy passed excluding existing sort/match categories. This repairs correctness/safety and makes no throughput claim; optimized sparse/vector/remaining routine and performance work continues. See docs/api/matrix-checked-backend.md.

### Item 29.40 — Sparse-native operations
Add canonical CSR arithmetic/products, mixed finite products, transpose, repeated selections, reshape, scalar mapping and explicit owned conversions. Preserve logical IEEE nonfinite interactions using full traversal when required; canonical sparse zeros normalize to implicit positive zero. Remove dense copies from sum/extrema and correct the legacy dense() alias to actually materialize dense storage. Full locked offline native suites and 284 rebuilt Python numerical regressions passed; added scalar/reshape/signed-zero fixtures passed (four native sparse-operation tests and five Python sparse-operation tests). Focused Clippy passed excluding existing sort/match categories. Sparse solve/factors, remaining statistics and production performance remain open. See docs/api/matrix-sparse-operations.md.

### Item 29.41 — Sparse factorization and solve kernels
Implement sparse row-map/column-adjacency partial-pivot LU and right-looking positive-definite Cholesky with numerical fill-in, canonical sparse factors, accurate triangular solves and sparse sign-log determinants. LU retains unscaled working values; solves equilibrate rows like the dense reference, preserving independently tiny/huge representable rows. Save-state comparison for tracked CSR Cholesky avoids dense input copies. Dense RHS/output, generic gradient and remaining spectral/QR materialization costs remain explicit. Full locked offline native suites and 298 rebuilt Python numerical regressions passed; focused Clippy passed excluding existing sort/match categories. See docs/api/matrix-sparse-factors.md.

### Item 29.42 — Native typed vector operations and conversions
Add checked dtype-preserving vector arithmetic and accurate typed dots, f64 true division, stable norms, native mixed integer/float comparisons, first-occurrence typed unique and explicit exact/rounding policies. Move constructor/to_type conversion math out of FFI; retain nearest-integer rounding for explicit conversions but reject wrapping/saturation/finite floating narrowing overflow. Native NumArray statistics now support NumericType with retained integer hints; native matrix casts preserve labels/CSR. Matrix-bound reshape checks precision and scalar reads avoid repeated full-vector copies. Full locked offline native suites and 305 rebuilt Python numerical regressions passed; focused Clippy passed excluding existing sort/match categories. Further matrix/statistical, automatic-gradient and release/GIL gates remain in the pass. See docs/api/numarray-arithmetic.md.

### Item 29.43 — Checked matrix statistics and sparse reductions
Replace overflow-prone entrywise norms and lower typed residual squares with stable shared kernels; retain exact integer axis means, reject rounded upper-bound integer casts, validate logical layouts and propagate NaNs. Compute CSR means/axis statistics from stored entries plus analytic zero groups, including a single transpose for column reductions. Native full locked offline suites, three dedicated native fixtures and 310 rebuilt Python numerical regressions passed; focused Clippy passed with the existing sort/match categories excluded. Broader helper APIs, automatic gradients and release/GIL gates remain open. See docs/api/matrix-statistics.md.

### Item 29.44 — Checked numerical helper operations
Remove silent zero substitutions from lower math functions, preserve floating IEEE domains, reject integer abs overflow and retain NaNs through ReLU. Add fallible owned maps, CSR-aware maps/reshape/slice/concatenation, checked helper shape allocations, prepared in-place writes, owned materialization and metadata-preserving GraphMatrix split/concatenate. Full locked offline native suites and 312 rebuilt Python numerical regressions passed; focused Clippy passed excluding existing sort/match categories. Generic callback zip materialization, remaining neural/autodiff and release/GIL gates remain explicit. See docs/api/matrix-helper-operations.md.

### Item 29.45 — Seeded factor output automatic differentiation
Add finite shape-checked backward_with_gradient, factor-output tape routes for QR/LU/symmetric eigen/thin SVD, matrix-valued eigen/singular values, saved-input checks and gradient label preservation. Keep existing value lists owned; reject tracked rectangular full SVD and unsupported general complex eigen derivatives explicitly. Explicit joint VJPs remain the route for multi-output loss pullbacks; independent tape calls replace prior gradients. Full locked offline native suites and 319 rebuilt Python numerical tests passed, including independent weighted spectral finite differences; focused Clippy passed excluding existing sort/match categories. Universal arithmetic tape composition and release/GIL gates remain open. See docs/api/matrix-factor-autodiff.md.

### Item 29.46 — Owned numerical GIL boundary
Add checked Send numerical snapshots preserving CSR/labels while excluding graph references and tapes; reconstruct owned matrices on the receiving side. Thin FFI marshalling releases GIL for untracked heavy products, solves, factors, diagnostics and explicit decomposition derivatives. Tracked matrix inputs retain the owning tape/GIL path. Full locked offline native suites and 324 rebuilt Python numerical regressions passed, including independent-thread progress during dense products/QR/Cholesky and sparse Cholesky; focused Clippy passed excluding existing sort/match categories. Copy overhead and production throughput remain measured gates, and generic reductions/backward do not yet release GIL. See docs/api/matrix-numerical-threads.md.

### Item 29.47 — Release numerical corpus and measured bulk-kernel improvements
Add a repeatable 20-case optimized numerical corpus with seven samples, allocator requests/additional-live-heap peaks and checked result receipts. Route dense GraphMatrix products/reduction materialization through shared bulk kernels and replace sequential hypot norms with scaled accurate squares. Recorded roughly 1.85x fractional products, 9.16x integer products, 1.40x norms and 2.01x dense transfer-roundtrip+sum improvement for these cases, with explicit extra product scratch and instrumented/noisy timing limitations. Preserve the contended receipt separately. Full locked offline native suites and 324 rebuilt Python numerical regressions passed; focused library/benchmark Clippy passed excluding existing sort/match categories. Full strict Clippy still reports eight preexisting errors. Production size sweeps/SIMD/general tape gates remain open. See notes/benchmarks/numerical-completion-2026-10-22.md.

### Item 29.48 — Checked attribute, ID and fancy-index bridges
Move attribute inference/promotion and exact positional conversions into Rust, eliminate i64::MIN inference overflow, reject native IDs outside signed array range and propagate errors through graph/subgraph/table/accessor wrappers. BaseArray conversions now use native checked rounding/exact policies and reject nulls/non-numeric values instead of inserting zeros or discarding length; preserve existing bool/int64/float64 promotion and aliases. Integral floating NumArray positions remain accepted; fractional/nonfinite/range failures reject while bool masks remain masks. Full locked offline native suites and 357 rebuilt Python numerical/array compatibility tests passed; focused Clippy passed excluding existing sort/match categories. General arithmetic tape composition and broader production gates remain open. See docs/api/numarray-arithmetic.md.

### Item 29.49 — Matrix powers and correct noncommuting gradients
Replace linear repeated multiplication with checked exponentiation by squaring and replace the incorrect elementwise matrix-power backward rule with recursive matrix Frechet JVP/VJP. Retain sparse identity/results, positional labels, saved-input checks, zero/empty behavior and explicit nonfloating derivative errors; add native/Python power_jvp/power_vjp and untracked GIL routing. Full locked offline native suites, focused final boundary checks and 364 rebuilt Python numerical/array tests passed, including independent powers/finite differences/adjoints and u32::MAX sparse identity. Focused Clippy passed excluding existing sort/match categories. General arithmetic tape composition remains open. See docs/api/matrix-powers.md.

### Item 29.50 — True economy SVD and bounded rectangular consumers
Share bounded Jacobi rotations across full/economy modes, completing only k requested thin columns. Add svd_thin, retain full svd, and route tracked SVD, explicit thin derivatives, numerical spectrum/rank/condition and minimum-norm least squares through actual economy factors with thin indexing/labels. Full locked offline native suites, large rectangular native fixtures and 376 rebuilt Python numerical/array regressions passed; focused library/benchmark Clippy passed excluding existing sort/match categories. Idle release receipts compare 512x4 full/thin factors (306.05ms/0.514ms, 4.19MB/53.6KB additional peak heap) and 10,000x4 consumers around 1.0–1.12MB heap. These instrumented shape-specific results do not certify sparse spectral work or universal performance. See docs/api/matrix-economy-svd.md.

### Item 29.51 — Unified public mathematical/scalar/comparison routes
Add a shared typed fallible map for dense/logical/CSR storage and reuse it for casts, native boolean comparison masks and checked public math/scalar methods. Remove Python abs/comparison loops and the scalar_multiply placeholder, preserving floating mask output compatibility and large-integer scalar precision. Tile/repeat now use checked selections, retain labels/CSR/empty dimensions and reject size overflow. Full locked offline native suites and 382 rebuilt Python numerical/array regressions passed; focused Clippy passed excluding existing sort/match categories. Graph numerical transforms, general tape composition and broader release gates remain open. See docs/api/matrix-helper-operations.md.

### Item 29.52 — Correct graph-matrix operators and native bridge
Use checked typed row degrees and sparse diagonals, correct generalized normalization powers, expose explicit normalized-adjacency/true normalized-Laplacian/transition methods, and repair high-level normalized Laplacian and transition routes. Preserve the parameterized legacy adjacency formula/default under its old name, document isolate/directed/row-degree/range policies, require explicit gradient detachment for unsupported row-degree pullbacks, and remove redundant alias reconstruction that lost labels/storage. Transition normalization scales rows before summing to handle overflowing finite raw degrees. Full locked offline native suites and 424 rebuilt Python numerical/array/graph-matrix compatibility tests passed; focused Clippy passed excluding existing sort/match categories. Graph adjacency construction/storage selection, array slice normalization and general arithmetic tape composition remain open. See docs/api/graph-matrix-transforms.md.

### Item 29.53 — Shared checked slice bounds and extreme steps
Normalize raw optional array/matrix range bounds once against actual dimension lengths, clamp negative offsets correctly, preserve omitted reverse bounds and use i128 positions/precomputed checked result counts to avoid signed step overflow. Marshal Python slice fields directly, expose shared zero-step validation and remove an unused duplicate normalization helper. Matrix row reads no longer materialize unrelated full columns. Full locked offline native suites and 437 rebuilt Python numerical/array/graph-matrix regressions passed, including 8,400 independent Python-list slice combinations; focused Clippy passed excluding existing sort/match categories. Slice fields retain the explicit native i64 input bound. See docs/api/array-slicing.md.

### Item 29.54 — Checked graph-to-matrix construction
Share one native CSR builder across dense/sparse adjacency exports; sum parallel edge instances accurately with checked integer narrowing, count undirected loops once, validate IDs/endpoints, preserve canonical full-graph coordinates and explicit node order, and propagate scoped weight errors. Honor storage format and reject unsupported raw-ID coordinates. View exports use selected edges and produce owned numerical snapshots; live parent semantics remain explicit. Rectangular row-ID labels now match shape. Full locked offline native suites, focused Clippy (excluding existing sort/match categories) and 439 rebuilt Python numerical/array regressions passed, including 10,000-node CSR and independent edge-selection/cancellation fixtures. See docs/api/graph-matrix-construction.md.

### Item 29.55 — Scoped feature export and numerical boundaries
Resolve feature values through GraphSpace indices rather than latest pool values; sort columns, retain node row IDs and legacy zero imputation, validate references/shape/allocation and preserve typed integers. Explicit attribute conversion now checks integer range/nonfinite values and finite f32 overflow while retaining text/null/truncation policy. Dense fill validates all logical addresses before writes and preserves padding; CSR fill is supported with explicit full-storage cost for nonzero values. Full locked offline native suites, focused Clippy (excluding existing sort/match categories) and 440 rebuilt Python regressions passed. Branch-switch, large integer, overflow and padded/invalid-layout fixtures cover the repaired boundaries. See docs/api/matrix-feature-conversion.md.

### Item 29.56 — Compose matrix arithmetic and factor tapes
Use unique computation IDs and validated tape unions to preserve shared ancestors across cloned sibling expressions and independent inputs. Track matrix add/subtract/Hadamard/product/transpose, dense/CSR conversions, scalar arithmetic and abs/exp/log/sqrt; propagate repeated-input contributions and check finite floating values/saved bindings. Repair forward traversal past unrelated later IDs and add identity/transpose/scale/math pullbacks with explicit singular-domain errors. Full locked offline native suites, focused Clippy (excluding existing sort/match categories) and 446 rebuilt Python regressions passed. Independent NumPy finite differences cover a joint U/S/Vt loss; QR reconstruction, cloned branches, sparse/repeated operands and stale bindings have native/Python fixtures. Value reductions, unsupported transforms/activations and concurrent shared backward are not certified. See docs/api/matrix-arithmetic-autodiff.md.

### Item 29.57 — Explicit sparse numerical materialization policy
Bound implicit CSR input materialization for dense numerical consumers to 1,048,576 logical cells, exposing the limit natively and requiring explicit to_dense() opt-in above it. Retain small sparse spectral behavior and sparse-native coefficient solve/factor routes; validate logical input storage through bulk extraction and checked reservation. Full locked offline native suites, focused Clippy (excluding existing sort/match categories) and 447 rebuilt Python regressions passed, including early large-CSR spectral rejection and unaffected 4096-square sparse solve/Cholesky. This input guard is not a total-memory/fill or iterative sparse spectral guarantee. See docs/api/matrix-sparse-materialization.md.

### Item 29.58 — Checked constructors and shared matrix/array conversion
Add checked zero/one/identity/storage wrappers including label allocation, remove fallback 1x1 substitutions, and retain legacy infallible signatures with explicit failure panic. Python uses checked constructors and rejects unsupported dtype claims instead of ignoring them. Unify numeric factory/column/BaseArray/flattened conversion through native exact policies; preserve compact integers, reject missing/nonnumeric/inexact cells, support empty row-major shapes, and check attribute export narrowing with an exact option. Full locked offline native suites, focused Clippy (excluding existing sort/match categories) and 454 rebuilt Python regressions passed. Native overflow/metadata/attribute and Python factory/shape/dtype/precision fixtures cover these boundaries. Feature export retains its separately documented imputation. See docs/api/matrix-constructor-boundaries.md.

### Item 29.59 — Replay scalar primals and deterministic tape execution
Store scalar shifts/divisors as actual forward operations rather than derivative-only identity/reciprocal nodes. Pull scalar division gradients back by direct division so representable results survive reciprocal overflow. Use deterministic node-ID topological ordering, reject missing dependencies before publishing operation nodes and route matrix-product contributions through shared repeated-input accumulation. Full locked offline native suites, focused Clippy (excluding existing sort/match categories) and 455 rebuilt Python regressions passed. Native replay/ordering/dependency and native/Python subnormal-cotangent fixtures cover the repairs. See docs/api/matrix-arithmetic-autodiff.md.

### Proposed module consolidation — 2026-10-22

User proposes one matrix module replacing the matrix/advanced_matrix split.
The review identifies arrays, entity handles, graph-view ownership, display,
query/execution, shared state/change records and table boundaries as related
candidates, with distinct concepts retained. See
`module-consolidation-review-2026-10-22.md` for evidence and migration order.
This is a proposal, not a completed refactor or approval of every candidate.

### AR7.2 — Canonical matrix implementation completed

Move the advanced storage/backend/arithmetic/neural implementations and adjacency
helpers into storage::matrix; generic autodiff has a direct matrix module. Legacy
advanced_matrix, storage adjacency and neural autodiff imports are re-exports of
the same types. Preserve GraphMatrix/UnifiedMatrix/owned-transfer responsibilities
and Python APIs; migrate maintained callers. Full locked offline native suites,
legacy type/trait/nested-import compatibility fixtures, focused Clippy (excluding
existing sort/match categories) and 455 rebuilt Python regressions passed. Rebuilt
25-case release corpus and idle rerun agree with every prior workload checksum at
1e-13 tolerance. Receipt: benches/numerical_matrix_consolidation_2026-10-22.json.
This is an ownership migration, not a new speedup or broad numerical completion.

### AR7.3 — Canonical array storage and shared numeric foundation completed

Make legacy BaseArray a dtype/name compatibility adapter over the generic shared
column, with explicit copy-on-write bridges and common selection/ID/reduction
paths. Shared storage::numeric owns scalar dtypes, conversion/comparison/norm
policies, reductions and accurate/checked accumulation, independent of array or
matrix ownership. Old paths remain aliases; matrix error adapters preserve errors.
Repair dropped invalid selection positions, truncated masks, slice overflow and
ID narrowing while preserving valid input and legacy slice conventions. Full
locked offline native suites, compatibility fixtures, focused Clippy (excluding
existing sort/match categories) and 455 rebuilt Python regressions passed. All 25
optimized idle-run workload checksums match the pre-migration receipt at 1e-13;
raw receipt is benches/numerical_array_foundation_2026-10-22.json. Broader numerical
performance gates and remaining module/view tasks stay open.

### Item 29.60 — Expanded release baseline and strict core gates

Extend the corpus from 25 to 44 cases, retaining original checksums, finite result
receipts and allocation/time samples. Cover dense through 512-square, million-value
vectors/dispatch, banded sparse fill/mixed products and 100k-square sparse-native
operations. Full locked offline native suites, 455 rebuilt Python regressions and
strict all-target core Clippy pass after behavior-preserving sort/match/test lint
cleanup. Record dispatch as reference (not SIMD acceleration), non-universal heap
measurement and unresolved production budgets. The finite closeout finding list
names remaining attribute/table, activation/tracking and sparse expansion repairs
under 29.61–29.63; broad parents remain open. See the numerical expanded benchmark
note and numerical-closeout-findings-2026-10-22.md.

### Item 29.63 — Shared sparse expansion and nonfinite fallback policy

Use one public implicit-dense cell limit for spectral input conversion, nonzero
CSR map images and nonfinite CSR scale/product scans. Guard sparse operands before
mixed nonfinite products can flatten them; retain explicit dense opt-in, small
IEEE results and large sparse zero-preserving maps. Full locked offline native
suites, strict all-target core Clippy and 462 rebuilt Python regressions pass,
including 10k-square early-error and just-over-limit explicit opt-in fixtures.
Sparse kernel parent 29.25 closes within the documented native domain and measured
coverage; arbitrary fill or production-memory guarantees are not implied.

## 2026-10-23 — atomic compound meta/collapse publication (09.4b.2a)

Modern plans and legacy collapse routes now stage node aggregations, retained
membership, boundary edges and optional removals before accepting one version.
Rejected calls consume no entity IDs or stored group contents. Directed boundary
orientation, deterministic aggregation, parallel copying, strict/default handling
and standalone staged meta-edge helpers are covered. Manual mode remains deferred.
See `atomic-meta-composition-2026-10-23.md` and the API example for evidence/limits.
Native compatibility, algorithm/table boundaries and portable pool state remain
open; 09.4b.2b records real contraction/custom identity/explicit-selector gaps.

## 2026-10-23 — explicit mixed table writeback (09.4b.2c / 27.2a)

Implements A10's one-batch update direction with `GraphTable.update_graph`:
explicit one-to-one row-ID mappings, selected property columns, expected-state
and mapped-endpoint checks, and one checked native publication. Ambiguous join
rows, invalid/inactive targets and late property errors reject before mutation.
Null is explicit, omitted columns stay unchanged, and clock defaults/explicit
times are shared by the batch. Source graph/pin propagation is not inferred;
27.1, connected table views, legacy materialization, native compatibility and
whole-pipeline boundaries remain open. See `table-writeback-2026-10-23.md`.

## 2026-10-23 — whole-input subgraph write validation (09.4b.2d / 05.3a)

Native subgraph node bulk/column setters now preserve all supplied rows for the
owner validator. Inactive/unknown/duplicate targets reject the complete write,
including both algorithm attachment representations. Native all-edge convenience
writes stage one column, producing one accepted version with no per-edge partial
publication. Manual compatibility and valid empty operations keep their existing
behavior. See `subgraph-write-validation-2026-10-23.md`; broader native migration,
pipeline boundaries and legacy table materialization remain open.

## 2026-10-24 — checked table materialization (09.4b.2e / 27.2b)

Table-to-graph conversion now prepares all rows/properties in one native batch,
returns one clean publishing state, remaps row IDs/reference arrays and registers
managed external IDs. Invalid/dangling rows, kind errors, identity conflicts and
missing pooled/meta contents reject instead of logging losses or creating base
fallbacks. Null edge-ID assignment is checked and shared with the explicit helper.
Direction is selectable with the undirected default retained. Portable pool/history
recovery and connected source pins remain open. See `table-materialization-2026-10-24.md`.

## 2026-10-24 — nonpersistent builder attachment (09.4b.2f / 30.1a)

Native node/edge attachment and smoothing now honor persist=False and expose
owned typed output columns without changing graph properties, pending mutations
or versions. Canonical target/kind validation and per-attachment cancellation
remain active. Both map/column routes use one native boundary; the FFI only
translates results. Persistent multi-step atomicity and the accepted default
migration remain open. See `transient-builder-outputs-2026-10-24.md`.

## 2026-10-24 — atomic property builder boundary (09.4b.2g / 30.1b)

Explicit build(atomic=True) stages supported property writes, serves later loads
from staged values, and publishes one checked mixed batch after success. Ordinary
errors/cancellation discard the buffer; stale/dirty heads reject; empty writes
publish nothing. Unsupported steps reject before execution. Atomic builds preserve
original order by bypassing the current effect-unaware IR optimizer. This adds no
whole graph clone or FFI graph logic. Existing defaults and broader step/pipeline
migration remain open. See `atomic-builder-properties-2026-10-24.md`.

### Atomic nested property loops — 2026-10-24

Implemented 09.4b.2h: recursively certified loop descendants share the outer
property staging context, see earlier iteration writes and accept once. A later
error discards all iterations; empty/zero-iteration bodies remain checked and
cancellation is checked between child steps and iterations. Alternate batch plans
reject until their executor honors staging. This follows existing workbook
authority; remaining step families and automatic atomic defaults stay open.
Details: `atomic-builder-loops-2026-10-24.md`.

### Atomic fused kernels and message-pass blocks — 2026-10-24

Implemented 09.4b.2i under the existing staged property contract. Certified fused
kernels and ordered supported message-pass blocks compose with nested loops and
accept once. Block options now honor the JSON payload, direction uses selected
CSR, and arithmetic overflow/zero division return errors. Streaming/unordered/
placeholder-where blocks reject before atomic execution. Legacy where condition
semantics remain an explicit 30.1/AR7.8 repair; effect-aware optimization, alternate
batch plans, remaining families and atomic defaults stay open. Verification:
940 native tests, 1,112 root Python tests, 39 doc examples and strict Clippy;
four release ring workload receipts. See `atomic-builder-blocks-2026-10-24.md`.

### Conditional message-pass execution — 2026-10-24

Implemented 09.4b.2j: compare and three-input where now honor the existing builder
comparison/mask contract inside ordered message-pass blocks. Malformed arities
and operators reject before execution; selected-value errors discard the outer
atomic run. This supersedes the previous placeholder-where gap. Existing numeric
tolerance is preserved; synchronous/unordered execution, remaining step families,
effect-aware optimization and atomic defaults remain parent work. Details and
verification: `atomic-builder-conditionals-2026-10-24.md`.

### Synchronous message passing — 2026-10-24

Implemented 09.4b.2k: ordered=False now evaluates every node against fixed block
input and installs buffered outputs after success. This is serial Jacobi, distinct
from ordered Gauss-Seidel, and works in ordinary and atomic builders. Types, column
order, selected topology and outer staging remain consistent. Later-node failures
leave source variables intact and atomic runs discard prefix writes. Synchronous
block semantics are no longer open; streaming and remaining unsupported families,
optimizer effects and defaults remain parent work. Details and verification:
`synchronous-message-pass-2026-10-24.md`.

### Atomic degree and incident-weight steps — 2026-10-24

Implemented 09.4b.2l: node_degree, weighted_degree and edge_weight_sum now compose
with atomic staging and nested loops. Weighted paths share one overlay-aware
validated kernel; malformed/nonfinite values and sum overflow error. Degree
retains its directional/loop convention, uses one edge pass and rejects invalid
source variables. Weighted total incidence retains double self-loop contribution.
Triangle/k-core certification and remaining execution-boundary parent work stay
open. Details, compatibility changes and evidence:
`atomic-structural-builder-steps-2026-10-24.md`.

### Undirected triangle and k-core steps — 2026-10-24

Implemented 09.4b.2m: distinct-node triangle counting ignores loop/parallel-edge
artifacts; queue-based k-core peeling retains the established multiedge/once-per-
loop degree convention. Both support atomic staging, scoped IDs, cancellation and
empty graphs. Negative k rejects. Directed calls explicitly reject until separate
definitions are implemented; prior directed behavior was inconsistent. This
supersedes the undirected triangle/k-core migration gap, while directed support
and remaining execution-boundary parent work remain open. Details and evidence:
`atomic-triangle-core-steps-2026-10-24.md`.

### Atomic property filtering and ordering — 2026-10-24

Implemented 09.4b.2n: node/edge predicate filtering, property sorting and top-k now
support staged reads and atomic loops. Predicate payload decoding and range
validation are repaired; read errors propagate. Sorting uses exact numeric order,
ID ties, null/absent-last behavior and explicit incomparable-domain/NaN rejection.
Sparse masks and rank-map outputs are preserved. Statistical/neighbor aggregation
review remains next; other execution-boundary parent work stays open. Details,
compatibility notes and evidence: `atomic-filtering-builder-steps-2026-10-24.md`.

### Combined aggregation builder bundle — 2026-10-24

Owner requested approximately 3x larger slices. This batch completes 09.4b.2o–2q
together: shared checked statistical reductions and public scalar methods; stable
mode/entropy and owned histogram vectors; all five checked standalone neighbor
reducers with direction/weight lowering parity. Histogram bin/node identity aliasing
and an invalid optimizer output-scaling rewrite are repaired. Histogram-containing
programs retain ordered observable outputs until optimizer effects support them.
Message-pass weighted/non-sum requests reject explicitly; broader execution parents
remain partial. Verified with 953 native tests, 1,312 root Python tests, 48 doc
examples, strict Clippy and 28 release workloads. Details and compatibility changes:
`atomic-aggregation-builder-bundle-2026-10-24.md`.

### Combined expression/transformation bundle — 2026-10-24

Completed 09.4b.2r–2t together at the requested larger cadence: checked expression
operators/literals and Python parsing parity; staged property reads and private
async source overlays; deterministic selected neighbor label updates and checked
sparse copies. Native callback errors propagate, but opaque callbacks remain
uncertified. Preserve the public ExprContext shape and the distinct incidence
versus unique-neighbor APIs. Scalar maps/copies avoid edge scans; async maps copy
only their source column. Remaining community/sampling/temporal/path certification,
optimizer effects, native escapes/default compatibility and outer transaction
parents stay open. See `atomic-transformation-builder-bundle-2026-10-24.md` and
`../../docs/api/builder-transformations.md` for details, compatibility changes,
costs and verification evidence.

### Combined mask sampling bundle — 2026-10-24

Completed 09.4b.2u–2w together: node/edge count/fraction masks and map-key reservoir
sampling now support property-atomic builders and nested loops. Stable ID order,
local seeded RNGs, strict controls, selected identity/endpoint validation and
cancellation replace nondeterministic shared RNG state and unchecked paths.
Reservoir capacity is capped to available keys, including oversized k; zero/null
source values remain eligible. Existing sparse attachments do not clear previous
unsampled rows. Subgraph-producing sampling and whole sampler transactions remain
open, alongside community/temporal/path audits and broader execution parents.
See `atomic-sampling-builder-bundle-2026-10-24.md` and
`../../docs/api/builder-sampling.md` for contracts, costs and verification.

### Combined community helper bundle — 2026-10-24

Completed 09.4b.2x–2z: checked deterministic singleton/degree/random seeds;
synchronous selected label propagation with map/column parity; actual local
modularity move gains replacing the old edge-fraction proxy. Directed and
undirected objectives handle stored loops/parallel edges, strict integer partitions
and neighboring candidate communities; independent exhaustive fixtures recompute
the full objective after moves. Typed outputs, cancellation and atomic staging
compose through existing attachment/load paths. Broader execution, composer and
remaining sampling/temporal/path audits stay open. See
`atomic-community-builder-bundle-2026-10-24.md` and
`../../docs/api/builder-community.md` for contracts, costs and verification.

### Bounded subgraph sampler bundle — 2026-10-24

Completed 09.4b.2aa–2ac: ordered selected node/edge iteration; invocation-bounded
outgoing/undirected neighborhoods with direct map/array seed parity; consistent
induced emission across source types/modes. Selected edge omissions, parallel
edges and loops remain respected; foreign owners and malformed selectors reject.
Results are legacy owner-connected selectors, not pinned value snapshots. Nested
for-each stays uncertified; its already remaining child-effect/output audit is now
explicit 09.4b.2ad, including first-result truncation and explicit-empty handling.
This is an existing parent-work decomposition, not new scope. Verified with 969
native tests, 1,516 Python tests, 64 doc examples, strict Clippy and 12 release
workloads. See `bounded-subgraph-sampler-bundle-2026-10-24.md` and
`../../docs/api/builder-subgraph-sampling.md`.

### Checked nested sampler execution bundle — 2026-10-24

Completed the explicit open 09.4b.2ad and related 09.4b.2ae–2af: recursive child
capability checks, shared outer property staging, complete ordered child-array
flattening with explicit-empty semantics, validated item outputs and private owned
frames. Transient entity columns merge by ID across items/steps and prior rows;
non-column payloads retain per-item keys. Failure restores prior owned outputs
and target arrays while the outer atomic algorithm discards pending properties.
Standalone sampler transactions and pinned views remain separate open parents.
Verified with 975 native tests, 1,532 Python tests, 68 doc examples and strict
Clippy; release receipt covers 12 workloads. See
`atomic-foreach-sampler-bundle-2026-10-24.md` and
`../../docs/api/builder-foreach.md`.

### Checked path builder bundle — 2026-10-24

Completed 09.4b.2ag–2ai: shared checked selected/staged-weight topology for BFS/
Dijkstra maps, repaired loopless Yen node paths and isolated seeded per-edge walks.
Root exclusions, full f64 candidate ordering/deduplication, parallel minima versus
walk multiplicity, reverse traversal, missing/null distinctions and strict input/
overflow/cancellation handling are explicit. Native DFS references enumerate small
graph paths independently. Temporal steps remain next; broader execution/native
compatibility/source-pin and standalone sampler parents stay open. See
`atomic-path-builder-bundle-2026-10-24.md` and
`../../docs/api/builder-paths.md` for contracts, costs and gate/receipt evidence.


## Checked temporal builder continuation — 2026-10-24

Completed **09.4b.2aj–2al**: checked finite node/edge decay, ordered node-column
parity, and retained immutable snapshot selection with strict temporal factory
parameters. Existing helper implementations now have builder registry entries.
Decay uses explicit elapsed time and creates deltas only through attachments;
loading earlier staged properties follows the existing overlay. Retained snapshots
exclude those pending writes and do not create checkpoints or change the working
graph. Snapshot timestamps keep the existing whole-history acceptance epoch-second
selector (state-ID tie-break), not arbitrary effective-time reconstruction.

Other temporal steps remain uncertified: diff snapshot/source identity and
branch semantics, index provenance/lifecycle intervals, and window-value history
resolution need follow-up. Existing workbook decisions remain in force; no new
owner choice or approval gate is introduced. See
`checked-temporal-builder-bundle-2026-10-24.md` and
`../../docs/api/builder-temporal.md` for contracts, costs and verification.


## Retained diff completion and progress accounting — 2026-10-24

Completed the existing node/edge temporal diff family under **30.1 / AR7.8**:
real logical property records, stable added/removed/modified masks, immutable
snapshot provenance and checked atomic output construction. Full-owner retained
comparisons allow reverse/sibling states within one history; foreign history
instances and unrepresented endpoint rewiring reject explicitly. No new policy
question or checkbox row was added. The fixed eight-primitive temporal inventory
now has four complete/four remaining, reduced from two complete/six remaining.

The flat header's stale 158 count was corrected. The 189 checked/79 unchecked
inventory overlaps broad parents, children, deferred scope and architecture work;
it is not a burn-down count. Audit repairs now update existing requirements, with
new capabilities explicitly identified as scope additions. Full parent exit
criteria stay in force. See `roadmap-status-2026-10-24.md`,
`retained-temporal-diffs-2026-10-24.md` and
`../../docs/api/builder-temporal-diffs.md`.


## Temporal primitive family complete — 2026-10-24

Finished the four remaining existing helpers under **30.1 / AR7.8**:
window_aggregate, filter, mark_changed_nodes and window. They share owner/head-
checked first-parent retained indexes, actual sparse state records and activation
intervals. Aggregation counts property-change events, preserves literal text/null
and uses shared checked numeric reductions; lifecycle windows exclude deletion
and respect restoration gaps; change-type masks use exact delta membership.
Supplied stale/foreign/unscoped indexes reject rather than silently refresh.
Absent indexes remain ephemeral local read structures, with no cache/variable
side effect. Existing native signatures remain and explicit window bounds expose
these helpers through Python specs; no FFI business logic was added.

The fixed temporal inventory is now **8 complete / 0 remaining**, with no new
checklist rows. The broad pipeline, global index lifecycle and arbitrary effective-
time reconstruction parents are not redefined or falsely closed. Verified with
1,000 native tests, 1,695 Python tests, 81 documentation examples, strict Clippy
and 12 release workloads. See `temporal-window-completion-2026-10-24.md` and
`../../docs/api/builder-temporal-windows.md`.


## Composer semantics complete — 2026-10-24

Closed existing **09.4b.2b**, without adding checklist rows: preset defaults now
precede explicit overrides, domain kinds are labels on canonical meta nodes, and
explicit existing-meta selectors are available in Rust/Python. `contract_all`
implements actual external connectivity through the selected interior. The owner
chose **one edge per reachable external endpoint pair**. Attribute reduction uses
each distinct original corridor edge once, in edge-ID order; this is a documented
implementation contract, not a promise of flow-equivalent capacity. The summary
meta-node is isolated in contraction mode.

The checklist is **190 checked / 78 unchecked**, with overlapping parents still
open. Full gates: 1,006 native tests, 1,716 Python tests, 84 documentation examples
and strict Clippy. Ten bounded release workloads expose repeated edge scanning
during bulk source removal; that measured performance repair follows under
existing bulk/performance requirements. See `composer-completion-2026-10-24.md`
and `../../docs/api/composer-options.md`.


## Bulk cascade performance and cache correctness — 2026-10-25

Repaired existing **05.3 / 09.4b.2 / 32** requirements without a new checkbox row.
Cascade execution and effective-time preparation each scan active edges once per
batch, preserving distinct edges, retained history and explicit clock overrides.
Bulk space removal touches selected IDs directly; isolated-node membership changes
invalidate cached CSR. At 10k nodes, matched release medians improve about 15x for
preset/selector collapse and 10–11x for contraction, on the bounded chain fixture.
No general memory/scale guarantee is inferred. Full gates: 1,010 native, 1,720
Python, 84 documentation examples, strict Clippy. See `bulk-removal-2026-10-25.md`.
The fixed inventory remains **190 checked / 78 unchecked**; broad parents stay open.


## Prepared active graph copying — 2026-10-25

Continued existing **09.4b.2 / 05.3 / 07.4 / AR7.10**: manual and publishing
`add_graph` now share complete source validation and prepared bulk execution.
Removed the legacy per-row path that discarded errors. Typed NodeArray/EdgeArray
values remap to fresh destination IDs using one storage helper also used by table
materialization. Missing/inactive reference targets, pooled/meta data, managed
identities and corrupt source indices reject before writes or allocation. Empty
sources remain no-ops, manual targets retain pending changes, publishing targets
accept once, and destination direction remains unchanged.

Five native and ten Python regressions plus all existing gates pass: 1,015 native,
1,730 Python, 87 documentation examples and strict Clippy. Four bounded release
copy workloads record current costs without a speedup claim. See
`graph-copy-2026-10-25.md` and `../../docs/api/graph-copy.md`. Existing unchecked
parents remain open; no checklist row was added (190 checked / 78 unchecked).


## Prepared native meta-node creation — 2026-10-25

Existing **09.4b.2 / 05.3**: removed the separate manual allocation/rollback path
and no-op meta validator. Native create_meta_node prepares required properties
before execution in both policies, retains inactive group membership, rejects
invalid references without allocating IDs and preserves dirty-head boundaries.
Reference validation no longer clones whole member sets. Global get_meta_nodes
still scans active nodes. Six release cases cover groups up to 100k members;
1,017 native tests, 1,730 Python tests, 87 documentation examples and strict
Clippy pass. See `prepared-meta-creation-2026-10-25.md`. No checkbox row added;
existing parent work remains open (190 checked / 78 unchecked).


## Current property reader family complete — 2026-10-25

Existing **07.4 / 33.2 / AR5**: all twelve scalar, row, requested-row and aligned
column entry points (including compatibility aliases) share a focused native
reader module. Missing retained columns/indices now error rather than silently
become absent values. Existing active-ID versus aligned-column None policies,
request order/repeats and native null/absence remain unchanged. Bulk columns
resolve storage once; requested row projections avoid scanning unrelated columns.
The Graph coordinator loses 384 lines; no FFI business logic or API removal.

Three native corruption/scope/liveness tests, 1,020 total native tests, 1,730 Python
tests, 88 documentation examples and strict Clippy pass. Twelve optimized release
workloads record valid read costs without a speedup/FFI claim. See
`current-property-reads-2026-10-25.md`. This closes the fixed reader family, not
the broader integrity/consumer audit; inventory stays 190 checked / 78 unchecked.


## Checked pinned-view write slice — 2026-10-25

Closed original **26.2**, reducing the inventory to **191 checked / 77 unchecked**
without adding a checklist row. Current GraphView captures carry source history,
branch and accepted-head provenance through clones/selections/filters. Graph and
DurableGraph apply_view_batch prepare mixed writes against that pin, require every
existing mutation target/endpoint and deletion cascade to stay selected, then
publish one state and return a new immutable view. Returned data is constructed
and validated before publication. Earlier views keep their original values and
edge scope; no excluded parallel edges are induced into the result.

Schemas, managed identities and explicit/default change times use the existing
coordinator. Durable writes enforce installed plus per-call schemas and use the
existing append/sync/publication boundary. Recovery replays ordinary batch records;
old process pins cannot write to a reopened store. Dirty/standalone/unrecorded
snapshot captures are read-only; foreign, different-branch, stale and out-of-scope
requests reject before mutation/append. Raw untracked changes after capture reject;
native escapes made before capture remain outside the supported contract and
09.4b.2 remains open.

Ten native regressions (including 80 chained overlay/oracle comparisons), sixteen
Python cases, updated generated stubs, three executable examples and six release
workloads pass. Full gates: 1,030 native, 1,746 Python, 91 documentation examples,
strict Clippy and in-tree FFI build. The explicit refreshed-snapshot path owns full
current values/topology and is not an O(1) scalar writer. See
`pinned-view-writes-2026-10-25.md` and `../../docs/api/pinned-view-writes.md`.
Legacy connected Subgraph/table reads, table source provenance, portable group
contents and arbitrary effective-time reconstruction keep their original scope.


## Frozen graph-table source slice — 2026-10-25

Advanced existing **27.1 / 27.2 / AR7.10**. GraphView owned exports now carry shared
frozen source pins and immutable row-to-entity IDs through the native table
foundation, including the thread-transferable projection path used by Python.
Selections, filters, sorting and column projections preserve exact row identity
even after visible ID columns are dropped. Five generic joins keep source pins
but require explicit identity resolution before automatic source writeback.

BaseTable chosen-column and GraphTable mixed-column updates use the existing
checked view coordinator for Graph/DurableGraph, retain schema/time behavior, and
publish one delta. Forged structural IDs/endpoints, duplicate rows, wrong kinds,
independently captured bundles and stale/foreign/read-only sources reject. New
from_base_table adapters preserve provenance. Imports remain unbound; explicit
mapped writeback and independent materialization remain available. Empty slices
keep columns; repeated drop indices remove rows once.

Ten native regressions, thirteen Python cases, three executable examples and
release observations at 1k/10k nodes pass. Full baseline: 1,040 native, 1,759 Python,
94 documentation examples and strict Clippy. Source pins retain the full frozen
payload; selections share that allocation and own row-ID maps. See
`table-source-pins-2026-10-25.md` and `../../docs/api/table-source-pins.md`.
This finishes the explicit frozen export/base-row/generic-join/source-write family.
Specialized domain merges, TableArray adapters, broad join-key conformance and
legacy connected reads keep the existing parents partial; no new checkbox rows
were added and the inventory remains **191 checked / 77 unchecked**.


## 2026-10-25 — generic table join conformance (27 / AR7.10)

Closed the five-family generic join engine inventory using one Rust typed hash
planner and columnar materializer. Single/composite keys follow property identity;
null matches null, storage variants match and f32/f64 remain distinct. Stable
outer ordering and coalesced right-only shared keys replace arbitrary hash order
and lost keys. Generated-name collisions now reject rather than overwrite data.
Existing family naming and right-join swapped-left behavior remain explicit.
Python's existing multi-key syntax now executes and releases the GIL over native
work. Native TableArray positional joins delegate all five families. Frozen
source contexts remain immutable and joined rows require explicit write identity.

Evidence: `table-join-conformance-2026-10-25.md`, seven native regressions including
300 independent nested-loop comparisons, eight Python cases, 1,047 native /
1,767 root Python tests, 97 executable docs and strict all-target Clippy. Release
native receipt: `notes/benchmarks/table-joins-2026-10-25.json`; no matched speedup
or memory guarantee. Checklist remains 191 checked / 77 unchecked: no new rows.
The generic join family is complete; broad 27/AR7.10 remain partial for specialized
merges, grouping/set/conversion semantics and TableArray aggregation adapters.


## 2026-10-25 — stable typed table row operations (27 / AR7.10)

Closed the generic grouping/dedup/set/stack/concat inventory. One private Rust
row-key mechanism now serves joins, both group APIs, grouped aggregates and set
operations. Groups and distinct rows keep first-occurrence order. Canonical
property identity replaces debug/delimited strings. Group/dedup selections retain
exact source IDs; combinations/aggregates keep read-only source contexts.
Concat now preserves column order, pads shorter inputs, and rejects colliding
names. Stack preserves all rows with identical ordered schemas. Both native
combination methods now have thin Python adapters; affected BaseTable row/group
calls release the GIL. Grouped aggregation rejects output collisions and invalid
empty-input specs, and aggregation columns have deterministic order.

Evidence: `table-row-conformance-2026-10-25.md`, seven native regressions including
432 independent set/stack oracle comparisons, ten Python cases, 1,054 native /
1,777 root Python tests, 100 executable docs and strict all-target Clippy. Receipt:
`notes/benchmarks/table-rows-2026-10-25.json`; no matched speedup or memory guarantee.
Checklist remains 191 checked / 77 unchecked with no added rows. Specialized
GraphTable domain merges, TableArray aggregate/group-key policies and broader
conversion adapters remain open; generic joins and this row family are complete.


## 2026-10-25 — TableArray reductions and supplied-table flattening (27 / AR7.10)

Closed the existing collection reduction/group-key validation/flatten inventory.
A Rust coordinator now emits each key once, validates constant/consistent group
metadata, uses sorted explicit specs and checks collisions/missing/unknown specs.
Grouped collections emit one row per group; native/core ungrouped collections
reduce all observations, with correctly weighted means. Legacy Python constructor
per-table behavior remains; its columns= projection no longer acts as grouping.
Both Python wrappers and specialized node/edge adapters delegate numeric/logical
reductions to Rust with the GIL released. Edge group metadata now survives.
Flattening retains later-only columns, pads missing values, preserves zero-column
row counts and retains supplied source captures without guessed writeback IDs.

Evidence: `table-collection-conformance-2026-10-25.md`, seven native regressions,
twelve Python cases, 1,061 native / 1,789 root Python tests, 103 executable docs
and strict all-target Clippy. Receipt: `notes/benchmarks/table-collections-2026-10-25.json`.
Native kernel timings exclude the legacy bridge's BaseTable cloning cost; no
matched speedup, memory or FFI latency guarantee is claimed. Checklist stays
191 checked / 77 unchecked, with no new rows. Specialized merges and broader
collection ownership/conversion adapters remain open; this family is complete.


## 2026-10-25 — specialized graph-table merges (27 / AR7.10)

Closed all six existing GraphTable merge strategies and federated-domain naming.
One checked Rust plan replaces attribute-dropping, empty-output and cross-domain
fallback paths. Sparse IDs/endpoints and typed reference arrays use complete local
maps. Fail/keep/attribute/dense/auto-remap policies now have explicit stable row,
property and conflict behavior. Output retains source captures read-only, preserves
validation policies conservatively and checks surviving external identity.
Federated names are validated and emitted. Python merge/loading release the GIL.

Evidence: `graph-table-merge-conformance-2026-10-25.md`, ten native tests including
256 independent topology-oracle combinations, thirteen Python cases, 1,071 native /
1,802 root Python tests, 106 executable docs and strict all-target Clippy. Receipt:
`notes/benchmarks/graph-table-merge-2026-10-25.json`; no matched speedup or memory/
FFI latency claim. Checklist remains 191 checked / 77 unchecked, no new rows.
Specialized merges are complete; broader collection ownership/conversions stay
under existing 27/AR7.10, while pooled portability stays in 07.3/10.3/12.2.


## 2026-10-25 — collection ownership through empty results (27 / AR7.10)

Closed the supported empty grouping/selection/schema/callback/join ownership
inventory. A shared native context retains schema, observed roles, declared keys
and frozen source captures even when no tables remain. Projection/rename and
actual join column plans keep metadata coherent; invalid metadata cannot be
laundered by selecting nothing. Predicates execute once and Python callback
errors propagate. Native/core and legacy node/edge group adapters retain captures.

Rust compatibility: TableArray now has private context; direct struct literals
must use existing constructors. Public table/key fields and Python call shapes
remain. Native with_empty_source validates schema-only adapter metadata.

Evidence: `table-collection-ownership-2026-10-25.md`, eight native regressions,
ten Python cases, 1,079 native / 1,812 root Python tests, 109 executable docs and
strict all-target Clippy. Receipt: `notes/benchmarks/table-collection-context-2026-10-25.json`;
context preparation may scan cells, with no O(1), memory or FFI latency promise.
No new rows: 191 checked / 77 unchecked, including nine explicitly deferred and
14 overlapping architecture entries. Broader graph/table conversions and existing
legacy-view/portable-storage parents remain open; this ownership family is done.


### Native graph-table feature conversions — 2026-10-25

Closed both existing domain conversions and their three node dtype conveniences
under 27.1/AR7.10. One GraphTable-owned implementation fixes column-major data
being interpreted as row-major, preserves empty shapes and feature names, and
validates unique nonnegative integer row IDs. Physical row/feature order and
existing scalar conversion policies remain; errors identify the feature and row.
Outputs are independent numerical copies. No Python method or new module added.

Evidence: `graph-table-feature-conformance-2026-10-25.md`, five native regressions
(including 32 shapes in both domains), API contract `docs/api/graph-table-features.md`
and native 1k/10k/100k-row benchmark receipt. This completes the feature conversion
family; broader reshaping/bundle boundaries remain in the same parent. No new
checklist rows: 191 checked / 77 unchecked.


### Typed filters and checked reshapes — 2026-10-25

Closed node/edge typed equality filtering, stable generic pivot grouping,
checked melt schema/row counts, specialized pivot/melt identity validation and
the Python melt identifier adapter under 27.1/AR7.10. Existing positional Python
melt calls remain valid; `id_vars` is an optional keyword. General long layouts
use BaseTable; specialized outputs cannot discard or duplicate graph identity.

Evidence: `table-reshape-conformance-2026-10-25.md`. Gates: **1,090 native passed /
51 ignored; 1,819 root Python passed / 1 skipped; 112 executable docs passed;
strict all-target Clippy passed**. Current-cost receipt:
`notes/benchmarks/table-reshaping-2026-10-25.json`. No new checklist rows;
191 checked / 77 unchecked. Composite/bundle adapter scope remains open.


### Typed and verified standalone table bundles — 2026-10-25

Closed the existing save/load/validate/info/verify bundle family under
27.1/AR7.10. New v3 CBOR stores ordered logical inline values and policy using
the shared property codec, exact float bits, checked framing/checksum and atomic
synced replacement of one authoritative file. V2 CSV reads now verify historical
checksums, metadata, manifest and schema/counts; resave migrates to v3. FFI
persistence logic was replaced with native delegation and GIL release.

Pooled refs reject rather than becoming strings; source pins/history are detached,
not represented as portable. Legacy CSV cannot recover lost type information.
Topology validation and encoded integrity remain separate. Whole-table memory
cost and post-publication directory-sync reconciliation are documented.

Evidence: `graph-table-bundle-conformance-2026-10-25.md`; frozen v2 fixture;
8 native / 11 Python regression cases. Gate: **1,098 native passed / 51 ignored;
1,830 root Python passed / 1 skipped; 115 executable docs passed; strict
all-target Clippy passed**. Benchmark receipt:
`notes/benchmarks/graph-table-bundles-2026-10-25.json`. No new checklist rows;
191 checked / 77 unchecked. Composite adapters and separate full retained-pool,
history and storage lifecycle requirements remain open.


### Entity table adapters and 27.2 completion — 2026-10-25

Completed node/edge ID-mapped property attachment, typed structural readers,
linear tuple extraction, exact Python integer ID arrays and source-aware
attribute publication. Unknown/duplicate attribute IDs reject; malformed
structural reads no longer compact rows independently. Existing source capture,
head, schema and durable publication gates are reused.

27.2 is now checked: the immutable source-bound explicit table update contract
is complete, including Python mixed property updates with one delta and explicit
effective time. Remaining legacy live-view migration and composite conversions
stay in 26.1/27.1/AR7.10; full retained-pool portability keeps its original items.

Evidence: `entity-table-adapters-2026-10-25.md`; six native and thirteen Python
regressions. Gate: **1,104 native passed / 51 ignored; 1,843 root Python passed /
1 skipped; 118 executable docs passed; strict all-target Clippy passed**.
Receipt: `notes/benchmarks/entity-table-adapters-2026-10-25.json`.
No new checklist rows: **192 checked / 76 unchecked** after closing 27.2.


### Checked bulk table lookups and neighbor reads — 2026-10-25

Closed the existing native get_nodes/get_edges/neighbors adapter family under
27.1/AR7.10. Bulk identity lookup scans IDs once and copies selected first whole
rows; duplicate requests collapse and unknown IDs remain omitted. Structural
errors reject consistently. Neighbors scan borrowed endpoints once, preserving
the existing external-neighbor set semantics without copied edge tables/arrays.
No public API or graph direction/subsetting policy was added.

Evidence: `graph-table-bulk-reads-2026-10-25.md`; four native regressions, including
all 32 subsets of an independent looped/multiedge oracle. Gate: **1,108 native
passed / 51 ignored; 1,843 root Python passed / 1 skipped; 118 executable docs
passed; strict all-target Clippy passed**. Receipt:
`notes/benchmarks/graph-table-bulk-reads-2026-10-25.json`.
At 100k input rows with 100 requested IDs, current medians are 2.222 ms node
lookup, 2.345 ms edge lookup and 3.486 ms external neighbors; no matched speedup,
RSS or FFI claim. No new rows: **192 checked / 76 unchecked** after 27.2 closure.
Composite subsetting/routing and legacy view migration remain open. The induced
node-subset edge policy question remains unanswered; it was not silently applied.


### Legacy table output pin migration — 2026-10-25

Closed existing native/Python Graph, connected Subgraph and full/constrained
accessor table export paths under 26.1/27.1/AR7.10. All share pinned projection,
source row identity, stable selected IDs and explicit-null preservation. Mixed
exports share one capture; stale selections reject; dirty working captures stay
read-only. Removed separate FFI row-building logic. Legacy source objects remain
connected; GraphTable edge-retention policy is unchanged.

Evidence: `legacy-table-export-migration-2026-10-25.md`; 6 native / 12 Python cases.
Gate: **1,114 native passed / 51 ignored; 1,855 root Python passed / 1 skipped;
121 executable docs passed; strict all-target Clippy passed**. Fresh capture costs
are proportional to parent state; current capture/reuse measurements are in
`notes/benchmarks/table-export-capture-2026-10-25.json`. No COW, O(1), RSS or fixed
FFI budget claim. No new rows: **192 checked / 76 unchecked**. Broad legacy-view
and composite adapter exits remain open.


### Shared table schema validation — 2026-10-25

Closed ordered constructor, projection and column-growth invariants under
27.1/AR7.10. Every physical column must appear exactly once in an ordered schema;
projections reject duplicate/unknown requests; declared zero-row schemas cannot
be expanded by changing only one column. Truly empty initialization, sparse
from_columns padding and N-row zero-column projections retain their contracts.
Python node/edge projection delegates to native validation with GIL release.

Evidence: `table-schema-invariants-2026-10-25.md`; 6 native / 6 Python cases.
Gate: **1,120 native passed / 51 ignored; 1,861 root Python passed / 1 skipped;
124 executable docs passed; strict all-target Clippy passed**. These are O(schema
width) checks, without a new performance claim/kernel. No new rows: **192 checked /
76 unchecked**. Composite routing/subsetting and broad legacy migration remain.


### Composite routing and shared component metadata — 2026-10-25

Closed native sort/group/pivot/melt operand routing and GraphTable component
metadata sharing under 27.1/AR7.10. Edge melt now respects its identifier component
when values have shared names. Existing sort/reshape node preference and grouping
ambiguity rejection remain. Clones/groups share table/schema objects above the
already shared BaseArray value buffers; mutable access detaches metadata and
retains the existing column COW/replacement rules. Initial progress commentary
overstated prior value-copy costs; evidence/docs explicitly correct that claim.

Evidence: `graph-table-component-conformance-2026-10-25.md`; 6 routing / 5 sharing
native cases, including component and buffer pointer checks, independent edits
and source publication. Gate: **1,131 native passed / 51 ignored; 1,861 root Python
passed / 1 skipped; 127 executable docs passed; strict all-target Clippy passed**.
Receipt: `notes/benchmarks/graph-table-component-sharing-2026-10-25.json`.
Clone/drop timing is amortized over 10000 iterations to exceed clock resolution;
no matched speedup, RSS, whole-graph COW or FFI latency guarantee.

27.1 now has a fixed explicit remainder: node-subset edge policy; composite
metadata/rectangular Table interpretation; existing unsupported to_nodes/to_edges/
to_subgraphs converter contracts. These pre-existing facade contracts remain
within the original parent, not new checklist rows. Legacy object migration stays
in 26.1; full retained-pool/history portability remains separately tracked.
Inventory: **192 checked / 76 unchecked**, unchanged by adding no rows.

### Checked table visualization captures — 2026-10-25

Replaced all three Python table `.viz` graph-rebuilding loops with native checked
entity adaptation (27.1/AR7.10 and 28.15). Sparse/optimized IDs, parallel edges,
loops and typed properties retain their original identity; malformed/duplicate
IDs and dangling endpoints reject before server creation. No temporary graph,
new IDs or history are allocated. Direction is explicit natively; the existing
Python undirected default remains. Empty/oversized GraphDataSource windows are
safe. Evidence/API: `table-visualization-2026-10-25.md` and
`docs/api/table-visualization.md`; 7 native / 8 Python cases and 3 API examples.
Full gate: **1,138 native passed / 51 ignored; 1,869 root Python passed / 1 skipped;
130 executable docs passed; strict all-target Clippy passed**.

At 100k nodes, the current native direct capture median is about 80ms versus
798ms for checked graph materialization plus capture on the same dense fixture.
These are current alternatives, not a speedup against the old incorrect FFI
loop or an RSS/FFI/server guarantee. Receipt:
`notes/benchmarks/table-visualization-2026-10-25.json`.
Existing table DataSource compatibility readers and interactive_viz options,
converter ownership, node-subset and rectangular metadata contracts remain open.
Inventory remains **192 checked / 76 unchecked**; no new rows added.

### Shared immutable visualization captures — 2026-10-25

GraphDataSource clones now share their entire immutable payload and stable
process-local identity; counts derive from stored vectors and duplicate payload
helpers are consolidated. Python viewer server reuse now uses that identity,
replacing a temporary stack-address key that could alias separate captures.
Same accessor reuses its server; a fresh `.viz` accessor is a separate capture.

Evidence: `viz-snapshot-sharing-2026-10-25.md`; one pointer/last-owner test, four
native public-contract cases and one process-isolated Python real HTTP/websocket
server test (including sparse IDs in actual server snapshots). Gate: **1,143
native passed / 51 ignored; 1,870 root Python passed / 1 skipped; 130 executable
docs passed; strict all-target Clippy passed**. Matched native clone/drop at 100k
nodes: median 26.06ms before / 10ns after, amortized over 100 iterations with the
same benchmark source. Initial capture and owned payload exports still copy;
this is not a graph-capture/RSS/FFI/server latency claim. Receipts:
`notes/benchmarks/viz-snapshot-clone-{before,after}-2026-10-25.json`.
Existing 27.1/AR7.10/28.15 scope; **192 checked / 76 unchecked**, no new rows.

### Checked BaseTable entity conversions — 2026-10-25

Closed the existing native BaseTable converter family and exposed thin Python
`to_nodes(uid_key="node_id")` / `to_edges()` adapters (27.1/AR7.10). Custom node
keys now rename correctly; edge aliases use existing native normalization.
Complete identity/endpoint validation rejects malformed or duplicate IDs, while
parallel edges/self loops remain valid. Conversions create table components,
share column payloads, and allocate no graph entities or history.

Writable source binding survives only for the same captured kind/IDs/endpoints;
changed identity/kind/topology retains read-only source captures. Compatible
renames can publish one explicit source update. Import-oriented from_base_table
wrappers remain permissive. Evidence/API: `checked-table-conversions-2026-10-25.md`
and `docs/api/checked-table-conversions.md`; 7 native / 11 Python cases, 3 examples.
Gate: **1,150 native passed / 51 ignored; 1,881 root Python passed / 1 skipped;
133 executable docs passed; strict all-target Clippy passed**. Validation scans
identity columns; no speedup, RSS or FFI latency claim.

The fixed 27.1 remainder still names GraphTable node-subset policy, rectangular
metadata, and its unsupported graph-accessor/subgraph converter contracts.
Those are distinct from the now-complete BaseTable data-only adapters. No new
checklist rows; inventory remains **192 checked / 76 unchecked**.

### 12.3 exit review — explicit checkpoint requirement complete

Closed the original 12.3 parent after tracing native commit/checkpoint, writer,
Python default publication and durable annotation/replay through the existing
passing conformance suites. The former Partial status predated ordinary Python
default migration. Clean labels add no delta or state ID; dirty/manual commit
publishes once for compatibility; stale/dirty/schema failures and durable
rollback/recovery are covered. Evidence: `checkpoint-exit-review-2026-10-25.md`.

This is a status correction, not a new capability or a claim that native default
migration (09.4b.2), materialized recovery checkpoints/compaction (10.4), portable
pooled snapshots (12.2) or effective-time reconstruction (16.2) are complete.
Current gate remains 1,150 native / 1,881 root Python / 133 executable docs,
with 51 native ignored and one Python skip; strict all-target Clippy passed.
Inventory now **193 checked / 75 unchecked**, with no rows added or removed.

### GraphTable owner decisions implemented — 2026-10-25

Owner confirmed induced node subsets, separate component shapes/rectangular
operations through .nodes/.edges, and table-component to_nodes/to_edges aliases.
Implemented checked head/tail/slice and one-pass induced node grouping, exact row
provenance, separate native/Python shapes/schemas and independent component
wrappers. GraphTable no longer implements rectangular Table; native subsets are
fallible and Python raises standard errors. Existing aggregate counts remain
explicitly separate from shape. Also fixed BaseTable's end-versus-length slice
bug found by the new middle/reversed range cases.

Evidence/API: `graph-table-decisions-2026-10-25.md` and
`docs/api/graph-table-components.md`. Gate: **1,157 native passed / 51 ignored;
1,890 root Python passed / 1 skipped; 134 executable docs; strict all-target
Clippy passed**. Current 100k-node/100-group native cost about 31ms; receipt
`notes/benchmarks/graph-table-induced-groups-2026-10-25.json`. The earlier bundle
policy is a different workload; no matched speedup/RSS/FFI claim.

27.1 remaining inventory is now its unresolved to_subgraphs contract and native
legacy display/streaming schema integration. These are existing converter and
metadata boundaries, not new requirements. Broader 26.1/portable history remain
separate. Inventory **193 checked / 75 unchecked**, no new rows.

### Native GraphTable streaming projection and cache identity — 2026-10-25

Closed the remaining native table-schema integration boundary in 27.1/AR7.10.
A private graph_streaming adapter produces one explicitly tagged display
projection with component-prefixed columns, typed values and null padding;
headers/schema/width agree and windows span both components. Core shapes remain
separate. Clone-stable process-local presentation IDs refresh on derived outputs,
mutable component access, policy edits and explicit ID assignment, preventing
same-shaped branches from aliasing cached windows. No graph history is produced.

Evidence: `graph-table-streaming-2026-10-25.md`; four native cases. Full gate:
**1,161 native passed / 51 ignored; 1,890 root Python passed / 1 skipped;
134 executable docs; strict all-target Clippy passed**. Current induced-group
receipt: `notes/benchmarks/graph-table-streaming-identity-2026-10-25.json`;
100k-node/100-group median about 28.2ms, not a speedup/RSS/FFI claim.

The fixed 27.1 remainder is now **to_subgraphs grouping/ownership**, currently
awaiting the owner choice (explicit column groups / connected components /
deferral). Native legacy graph-data/layout adapters are unchanged and remain in
existing AR7.6/28.15 scope. Broader 26.1 and portable-history work remain separate.
Inventory **193 checked / 75 unchecked**, with no new rows.

### Native graph-table layouts preserve isolated nodes — 2026-10-25

Fixed the existing 28.15/AR7.6 compatibility layout adapter: using the complete
checked table capture retains isolated nodes, including a one-node graph, with
original IDs/order. Metadata no longer infers direction by reciprocal-edge
heuristics; the native table compatibility path defaults undirected and the
checked capture offers explicit direction. Removed the quadratic guess without
claiming all legacy graph readers, layout options or solver quality are certified.

Evidence: `graph-table-native-layout-2026-10-25.md`; two native cases. Full gate:
**1,163 native passed / 51 ignored; 1,890 root Python passed / 1 skipped;
134 executable docs; strict all-target Clippy passed**. Native current grid case
on 100k nodes (chain plus isolate, no properties) costs about 43ms including
complete capture, not a speedup versus the old incomplete node set. Receipt:
`notes/benchmarks/graph-table-native-layout-2026-10-25.json`.

The immediate remaining table decision is to_subgraphs grouping/ownership;
the three earlier owner answers are implemented and recorded. Original wider
workbook questions and 16.2 effective-time reconstruction remain open.
Inventory **193 checked / 75 unchecked**, no added rows.

## 2026-10-25 — Grouped facade exit and effective-time reads

27.1/AR7.10's fixed inventory is complete: explicit node-column to_subgraphs
returns immutable ID-preserving graph views sharing a frozen table capture.
16.3 now supplies explicit recorded cutoffs and inherited time/head pins.
16.2 has a working Graph/DurableGraph effective-time read workflow through
queries/tables/reopen; atomic endpoint timeline acceptance, pooled/group history,
unset and merge/legacy limits remain explicitly scoped. See
`effective-time-read-slice-2026-10-25.md`. Prioritize core vertical correctness and
measured retrieval/recovery costs ahead of adjacent facade/viz audit cleanup.

## 2026-10-25 — Atomic effective endpoint publication

16.2's write-side endpoint/lifetime validation now runs before checked mutation,
ID allocation and durable append. A branch-scoped incremental lifecycle index
checks affected historical edges; property-only writes skip topology validation.
Durable replay validates original clocks. Pooled/group history, property unset,
merge/legacy migration and effective read indexing remain in their existing scopes.
See effective-topology-publication-2026-10-25.md. Next core priority is retained
property/group history rather than adjacent facade audit expansion.

## 2026-10-26 — Complete 16.2

Effective-time reads now include frozen nested source revisions and durable source
transfer, explicit read-local legacy clocks/source bindings, resolved first-parent
merge replay and selected-head event indexes. Atomic endpoint validation remains
in checked publication. See effective-time-exit-review-2026-10-26.md. This closes
16.2; property unset (11.2), owned/configuration-complete snapshots (12.2), merge
planning (14.2), storage lifecycle (10.3/10.4) and broad adapter migration (26.1)
retain their original requirements. No new checklist rows were introduced.

## 2026-10-26 — 11.2 property history completed

Implemented the accepted distinction between absence and explicit Null, including
node/edge scalar/bulk/mixed unsets and explicit/default effective times. Later
accepted equal-time events win; an absent key stays absent until an assignment.
Old typed values and frozen sources remain retained, and durable recovery preserves
clocks and history. Fixed mixed scalar/bulk coalescing. See
`property-history-exit-review-2026-10-26.md` and `docs/api/property-history.md`.
12.2/10.3/10.4 retain owned snapshot/pool import/storage lifecycle requirements.

## 2026-10-26 — owned snapshot contract implemented (12.2)

Full configuration and frozen references survive lightweight materialization;
explicit owned temporal captures retain all backing storage/history/reservations
and restore independent owners. Repeated branch/reset restoration no longer
appends duplicate values. No owner answers changed and no checklist rows added.
See `owned-snapshot-exit-review-2026-10-26.md` and `docs/api/owned-snapshots.md`.
Persistent archive/import and storage lifecycle remain 10.3/10.4.

## 2026-10-26 — outer pipeline and import publication boundaries

Completed certified whole-pipeline property acceptance and complete selected
snapshot import baselines under existing 09.4b.2. Errors/cancellation discard
earlier staged updates; children share one acceptance; untouched imported topology
and properties remain in history. **199 checked / 69 open**, no new rows. The
parent now has three explicit open components: native default/infallible migration,
raw pool/space escapes and uncertified/topology algorithm acceptance. Effect-aware
IR remains AR7.8. Evidence/gates: `outer-pipeline-boundary-2026-10-26.md`.

## 2026-10-26 — branch lifecycle completed (14.1)

Closed the existing creation/switching/identity/read/recovery inventory. Recorded
timestamp selection now uses selected first-parent ancestry; siblings and later
unselected retained states cannot leak into it. Frozen groups, dirty manual
workflows, empty branches and durable schema/failure boundaries are verified.
**200 checked / 68 open**, no new rows. See `branch-lifecycle-exit-review-2026-10-26.md`.
Explicit destructive pruning/history and pool reclamation remain 15/10.4.

## 2026-10-26 — explicit history retention component (15.1 / 15.2)

Replaced no-op gc_history and added explicit branch pruning with shared branch/tag/
merge ancestry, open immutable payloads, lifetime reservations and A09 checkpoint
policy preserved. Durable removal receipts, rollback/replay/reopen/backup and a
50k-version benchmark are recorded in `history-retention-slice-2026-10-26.md`.
Raw pool/identity reclamation, complete referent closure and physical compaction/
replacement remain open under 15/10.4. **200 checked / 68 open**, no new rows.

## 2026-10-26 — retained storage archive/import completed (10.3)

Added complete binary embedded archives and `DurableGraph.create_from_graph` with
original retained values, columns, versions/clocks, identities/ID counters, branches,
configuration and frozen nested source domains preserved. Dirty writes are never
implicitly accepted. Independent restoration, durable continuation/reopen/backup,
schema and corruption/no-clobber boundaries are verified. **201 checked / 67 open**,
no new checklist rows. See `retained-archive-import-2026-10-26.md` for explicit full
copy costs and limits. Recovery checkpoints/physical compaction/migrations remain
10.4; pool/entity/value reclamation remains 15. No owner answer changed.

## 2026-10-26 — explicit physical storage checkpoint component (10.4)

Added `DurableGraph.checkpoint_storage` with a complete retained baseline, locked
atomic Unix replacement, schema revision preservation and continued replay/backup.
No graph version is created. File/candidate recovery runs outside Python's GIL;
pre/post-replacement failure ownership is verified at five injected boundaries.
Local 10k-update reopen: **73.05 ms → 24.46 ms** with all raw values retained.
See `storage-checkpoint-2026-10-26.md` for evidence and the fixed remaining scope.
**201 checked / 67 open**, no new rows. Chunking/scale/migration/non-Unix/crash
corpora remain; automatic scheduling stays deferred under A02. Pool reclamation
and optimize are still separate 15/06.3 work. No owner decision changed.

## 2026-10-26 — exact floating restoration follow-up

Repaired signed-zero/NaN-payload reuse in retained state restoration under existing
12.2/10.3. Scalar/vector/compressed values retain exact bits through switches,
owned copies, archives and durable checkpoint/recovery; repeated restoration does
not append duplicate values. Public property equality/history hashes are unchanged.
See `restoration-float-bits-2026-10-26.md` for regression and measured scope.
Counts remain **201 checked / 67 open**; no new rows or owner decisions.

## 2026-10-26 — native default migration component completed

Ordinary native Graph construction now publishes, node insertion and custom config
construction return visible errors, and explicit manual factories preserve deferred
assembly. Private fixtures/imports spell out that policy; ordinary bulk creates one
version. Node accessor append/extend are registered and validate complete inputs
before one native bulk creation. See `native-default-migration-2026-10-26.md` for
source migration, tests and release timings. Existing 09.4b.2 inventory shrinks from
three components to two: raw mutable storage escapes and uncertified/topology
compound acceptance. **201 checked / 67 open**, no new rows or owner decisions.
The raw audit found a silent unsupported pooled-attribute setter; it remains part
of that existing boundary repair, with no new checklist task.

## 2026-10-26 — raw owner mutation boundary completed

Public Graph pool/space access is read-only; raw mutation is crate-private/test-only.
All 46 corruption/recovery cases moved to internal native modules without being
skipped. Unsupported pooled attribute getter/setter operations now explicitly fail
instead of pretending to store data. Meta/subnode properties remain independent
coordinated writes and frozen sources remain immutable (A01.1). See
`raw-storage-boundary-2026-10-26.md`. Remaining 09.4b.2 fixed inventory: **one**
component, uncertified/topology multi-stage acceptance; native defaults and raw
escapes are closed. **201 checked / 67 open**, no new rows or owner choices.

### 2026-10-26 — classic algorithm outer property acceptance

All 13 built-in classic registry algorithms now share builder Context property
staging, including their weight/marker/heuristic/personalization/seed reads.
Success publishes once; late failure rolls back. Evidence and remaining limits:
`classic-atomic-algorithms-2026-10-26.md`. Existing 09.4b.2 remains open for topology
compound acceptance and unsupported custom effects; fixed component inventory
remains two complete plus this narrowed final component. No new checklist rows:
**201 checked / 67 open**. Broader IR/default policy remains AR7.8/30.1.

### Fourth priority window — chunked storage baselines (2026-10-26)

Window began 12:52:12 UTC. Existing 10.4 chunked-baseline component is complete:
bounded 8 MiB streaming fragments, ordered/full-stream checksum verification,
scratch-backed recovery and locked atomic initial creation/replacement. A 566 MB
retained journal reopens in 1.30 s / 1.73 GB peak RSS locally; decoded memory
remains material work. Evidence: `chunked-storage-baselines-2026-10-26.md`.
Gates: 1,259 native / 51 ignored; 2,000 root Python / 1 skipped; 158 docs; strict
Clippy. No new checklist rows: **201 checked / 67 open**. 10.4 remains partial
for decoded-memory/migration/platform/process-failure scope; A02 schedule deferred.

### Borrowed archive-state validation completed

Following 242e80e2, selected-state validation now borrows current column values
instead of cloning current properties and encoding two complete maps. Paired
release medians (three alternating pairs, 270 MiB unique text / 566 MB journal):
open **1.464 → 1.306 s**, isolated-process peak RSS **1,723,629,568 →
1,203,109,888 bytes** (~11% less time, ~30% less RSS). This is a local fixture,
not a universal bound. Receipt: `borrowed-archive-validation-2026-10-26.md`.
Gates: **1,261 native / 51 ignored**, **2,000 root Python / 1 skipped**, **158
documentation examples**, strict all-target Clippy and in-tree extension rebuild.
No new checklist rows; **201 checked / 67 open**. Decoded graph/history still
scale with retained data. The owner GraphTable grouped-view answer was reconfirmed
and its stale appendix pending marker corrected in d5bdc24a.

### Checkpoint process-death recovery verified

Existing 10.4/31.4 scope now includes actual SIGKILL/reopen tests at six boundaries,
including partial large-fragment output and before/after atomic replacement.
Complete state/clocks/history/schema/checkpoints, released locks and continued
append are verified. See `checkpoint-process-recovery-2026-10-26.md`. This does
not certify sudden power loss/non-Unix replacement or add orphan maintenance.
Gates: **1,263 native / 51 ignored**, strict all-target Clippy; production API
unchanged. No new rows; **201 checked / 67 open**.

### Recorded-state reconstruction completed without per-version whole-state copies

HistoryForest borrows retained deltas; GraphSnapshot uses one owning replay buffer
and a generation/order membership index. Existing immutable APIs, selected lineage,
IDs/types/clocks and write semantics remain. Native prefix parity and 10k-version
scalar-add regressions pass. Three-pair release fixture (10k nodes / 1k property
versions): **1.025 s → 1.722 ms**, requested allocations **4.18 GB → 4.62 MB**;
ordinary mutation/FFI latency is not measured. Scalar-add scratch peak grows by
~40 KiB in its small fixture. Evidence: `recorded-reconstruction-2026-10-26.md`.
Gates: **1,265 native / 51 ignored**, **2,000 root Python / 1 skipped**, **158
documentation examples**, strict Clippy and rebuilt extension. No new rows;
**201 checked / 67 open**. Full retained integrity scanning is the next 33.2 slice.

### Retained-memory integrity diagnostic completed (33.2 component)

Native/Python Graph and DurableGraph now expose check_integrity, verifying
portable recovery invariants plus every retained first-parent transition, including
unreferenced/nonhead versions. Structured counts and contextual errors are returned
without mutation. Detached verification releases the Python GIL; capture remains
owner-bound. Durable scope is retained memory/current schema, not rereading an open
journal. Evidence and exact limits: `retained-integrity-2026-10-26.md`.
Gates: **1,270 native / 52 ignored**, separate serial SIGKILL gate **1 passed**;
**2,004 root Python / 1 skipped**, **160 docs**, strict Clippy and rebuilt extension.
No new checklist rows; **201 checked / 67 open**. Broad 33.2 retains original
index/cache/physical-file/service diagnostic scope.

### JSON mutation recoverability gap repaired (07.4 / 05.3)

A reproduced native path accepted malformed typed JSON before later save failure.
The shared graph property boundary now applies the same intrinsic syntax rule as
retained storage, rejecting whole scalar/bulk/create/batch/upsert inputs before
values/versions/IDs/reservations change. Valid text and large-number spelling remain
exact; ordinary Text/non-JSON values keep their distinct behavior. Four native
regressions and a release parse-cost receipt are recorded in
`json-property-validation-2026-10-26.md`.
Gates: **1,274 native / 52 ignored**, serial SIGKILL gate **1 passed**; **2,004
root Python / 1 skipped**, **160 docs**, strict Clippy, in-tree extension rebuild.
No new checklist rows; **201 checked / 67 open**.

## 2026-10-26 — explicit retained-storage purge closes core retention

Existing **06.3, 15.1 and 15.2** are complete under the accepted A09 embedded-library
policy: previewable explicit purge reclaims orphan owner entities, group
registrations, raw values and external names, with complete retained-history roots,
independent immutable payloads and monotonic IDs. Sparse endpoint storage reclaims
interior holes and supports later high-ID writes. Full archives, owned captures,
verified durable replacement, reopen and backup retain purge state. No extra
permanent pins, grace period, mandatory backup or automatic scheduling was added.
Numeric ID arrays retain value semantics, not hidden ownership pins.

Evidence, local cost trade-offs and limitations: `retained-purge-2026-10-26.md`.
Gates: **1,308 native / 52 ignored**, dedicated serial **18-case** SIGKILL matrix,
**2,017 root Python / 1 skipped**, **167 docs examples**, strict all-target Clippy
and rebuilt in-tree extension. Existing Python exclusions/FFI warnings remain.
**204 checked / 64 open**, same 268 rows. Next: typed endpoint changes/reversals
(04.2/13.3), then three-way merges (14.2); remaining execution/default, view/index,
numerical/scale/release and deferred integration retain their original scopes.

### Endpoint comparison/safety foundation (04.2 / 13.3)

Endpoint-only snapshot differences previously disappeared; raw restoration could
silently overwrite an existing endpoint pair. Canonical typed endpoint diffs now
preserve sorted stable edge identities/before-after tuples and reach commit diffs
and Python output. Raw dense/sparse reconstruction rejects untracked rewiring,
and snapshot restoration preflights before replacing working membership.
Coordinated rewiring/reversal and recorded/effective/durable mutation remain open;
no wire format or owner policy changed. Fixed remaining inventory and evidence:
`endpoint-difference-foundation-2026-10-26.md`.

Gates: **1,310 native / 52 ignored**, **2,017 root Python / 1 skipped**, **168 docs
examples**, rebuilt extension and strict all-target Clippy. Same exclusions/known
FFI warnings. **204 checked / 64 open**, no new checkbox rows.

### Shared recorded-read plans and detached diffs

Recorded reconstruction and effective reads now share the existing immutable
lineage cache. Native captured diff/read plans survive prune/purge/owner destruction;
Python recorded diff reconstruction/comparison releases the GIL. Cloned plans share
lineage arrays, and identical-state diffs skip reconstruction after validation.
Cold ancestry walks and Python output marshalling remain owner-bound. A local
50k-property-version fixture measures 6.70 ms cold capture, 62.5 ns matching warm
capture and 2.94 ms detached diff execution; this is not whole-engine/FFI latency.
Evidence/limits: `recorded-diff-plans-2026-10-26.md`.

Final gates: **1,315 native / 52 ignored**, serial **18-case** process-kill matrix,
**2,018 root Python / 1 skipped**, **168 docs examples**, strict all-target Clippy
and rebuilt extension. Existing owner/legacy exclusions and known FFI warnings
remain. **204 checked / 64 open**, no new rows. Coordinated endpoint mutation,
reversal and merge planning remain the next core work.

## Endpoint revisions completed — 2026-10-27 UTC

Existing **04.2** is complete: stable-ID scalar/bulk/mixed endpoint changes and
ordered reversal retain properties, names, typed before/after history and explicit/
default clocks. Recorded/effective reads, indexes/caches, branch/older owned restore,
manual coalescing/reset, frozen sources and full durable replay/maintenance are
verified. Legacy membership-only groups explicitly reject unsupported rewiring;
no implicit source migration or new owner decision. Evidence/cost/limits:
`endpoint-revisions-2026-10-27.md`. General revert remains **13.3**; three-way
merge planning remains **14.2**.

**205 checked / 63 open**, same 268 rows. Gates: **1,335 native / 52 ignored**,
**2,022 root Python / 1 skipped**, **172 docs examples**, strict all-target Clippy,
rebuilt extension and serial **18-case** process-kill matrix. Existing owner/legacy
exclusions and known FFI warnings remain. No new rows, external installs or push.

### Explicit retained-state restoration (13.3 component) — 2026-10-27

Graph/DurableGraph and writers now restore an explicitly selected retained
published state, retargeting only the working/current-branch selection. Topology,
typed properties, external bindings and group revisions restore; future history,
other branches, allocation/name reservations, clocks and immutable pins remain.
Dirty/stale/foreign/collected/schema targets reject before mutation. Native detached
reconstruction runs off-owner/GIL, and durable reference records validate and replay
after sync with rollback/recovery/backup/maintenance coverage. No new mutation or
implicit history pruning. Same-state durable restores append no frame.

Existing **13.3 remains partial** for general tracked inverse mutations and their
recording/effective-time policy; this reference switch does not choose that policy.
**205 checked / 63 open**, same 268 rows. Gates: **1,342 native / 52 ignored**,
**2,025 root Python / 1 skipped**, **176 docs examples**, strict Clippy, in-tree FFI
and serial 18-case recovery matrix. Local 100k-node restoration: **30.27 ms replay /
126.42 ms validation-install**; owner capture **2.54 µs**, no RSS/production claim.
Evidence: `state-restoration-2026-10-27.md`; API: `docs/api/state-restoration.md`.
Next core scope is caller-resolved three-way merges (14.2), with tracked revert
policy still explicit. No new checklist rows or owner-policy assumptions.

### Native three-way merge planner (14.2 component) — 2026-10-27

Native snapshot merge now combines independent node/edge/property/endpoint changes
and inventories typed conflicts with whole base/left/right values. Explicit caller
answers resolve entity/property/endpoints; recomputed dangling dependencies require
explicit edge deletion or exact missing-node retention. Parallel IDs remain distinct;
absence/Null, float types, signed zero and NaN payloads are preserved. Shared
structural validation replaces a public panic and duplicated integrity/restore checks.
Common-ancestor selection now returns all best bases and rejects ambiguous criss-cross
selection rather than silently choosing an older DFS match.

**14.2 is partial**, not complete: owning Graph capture/acceptance, full identity/
schema/source/time guards, one two-parent publication, durable replay and Python
surfaces remain. Evidence and fixed remainder: `snapshot-merge-planning-2026-10-27.md`.
**205 checked / 63 open**, same 268 rows. Gates: **1,351 native / 52 ignored**,
**2,025 root Python / 1 skipped**, **176 Python docs examples** plus one executable
Rust merge example, strict Clippy, rebuilt FFI and serial 18-case recovery matrix.
Local 100k-node pure planning median **274.29 ms**, final validation **6.72 ms**;
no publication/FFI/RSS/production claim. No new checklist rows.

### Owner-bound merge capture/preflight (14.2 component) — 2026-10-27

Native Graph now captures owner/head/branch/base and two explicit retained parent
versions into a detached read plan. Typed caller resolution produces a privately
provenanced unpublished outcome. Read-only preflight rejects stale/foreign/changed
branches, collected parents/bases, unallocated IDs, missing group references,
conflicting external identity and optional full-target schema violations. Valid
compaction preserves logical results; explicit empty base handles unrelated roots.
Capture/resolution/validation do not allocate IDs/versions or change working state.

**14.2 remains partial**: exact first-parent delta and clock/timeline preparation,
current-policy revalidation, guarded one-version two-parent publication, durable
record/replay/failure evidence and Python APIs remain. There is no unchecked
finish_merge write API. Fixed evidence/remainder: `owner-merge-capture-2026-10-27.md`.
**205 checked / 63 open**, same 268 rows. Gates: **1,356 native / 52 ignored**,
**2,025 root Python / 1 skipped**, **176 Python docs examples**, strict Clippy and
rebuilt/staged in-tree FFI. The preceding planner's 18-case recovery gate remains
the latest storage check; this component has no journal/storage change.

## Explicit restore modes completed — 2026-10-27

Owner approved one restore_state API with required mode="tracked" or mode="switch".
Tracked restoration records one exact current-parent delta with explicit/default
effective clocks; switch retargets the branch without publication. Graph,
DurableGraph and native/Python writers share the contract. Exact delta preparation
and checked snapshot publication are shared with merges.

Existing 13.3 is complete: native/Python compatibility, stale/dirty/schema/clock
guards, frozen sources, history/identity preservation, durable replay/rollback,
backup, explicit source-target pruning and compaction, plus five real SIGKILL
cases. Full verification: 1,376 native / 56 ignored; 2,040 root Python / 1 skipped;
182 executable docs; strict all-target Clippy; rebuilt in-tree FFI. The final
focused rebuilt restore/merge suite also passes (18 tests). Three existing FFI
warnings remain. No new checklist rows: **207 checked / 61 open**.

Local release medians for 100k-node chains with all properties changed: switch
reconstruction 30.9 ms + validation/install 132.5 ms; tracked replay/comparison
240.2 ms + validation/publication/install 206.8 ms. This measures full-state
restoration, not ordinary mutation overhead. Receipt:
`../benchmarks/state-restore-modes-2026-10-27.json`. Full replay/assembly costs,
RSS/production targets and broader lifetime/GIL work remain explicit limits.

Next priority is existing canonical state/change ownership (AR7.9), followed by
compound topology acceptance and remaining view/index/query boundaries.

## Canonical change-record closure — 2026-10-27

Existing AR7.9 is complete within its typed-record/representation/compatibility
scope. One native ChangeSet owner and snapshot difference builder serve recorded
diffs, merge and tracked restore. Exact value comparison also serves archive
validation and delta interning. Signed zero, NaN payloads, dtype and inactive-row
regressions are covered; owned payload buffers move into immutable deltas.

Physical offsets have an explicit borrowed IndexChangeView and complete indexed
DeltaObject projection. Fabricated index_N values and the silently empty adapter
are removed. Pool-independent logical extraction now rejects property offsets;
explicit retained-pool resolution preserves actual values and absence. Raw-space
delta extraction rejects because GraphSpace owns no pending changes. Native
fallibility/strategy compatibility changes are documented; persisted formats and
Python shapes are unchanged.

Verification: 1,383 native / 56 ignored; 2,042 root Python / 1 skipped; strict
all-target Clippy and rebuilt FFI. All **183 executable documentation examples** pass, including the new
change-record guide. Matched alternating-order local release medians:
100k property-free snapshot differences 7.05 → 5.31 ms; 10k nodes with 256-wide
f64 vectors and one change 12.14 → 8.20 ms. These are two fixture comparisons,
not whole-engine/RSS/production guarantees. Receipt:
`../benchmarks/canonical-state-changes-2026-10-27.json`.

Fixed inventory now **208 checked / 60 open**; no new rows. Remaining native
compound topology acceptance and coordinator compatibility guards stay in
09.4b.2/AR3; broader view/index/query/release work remains unchanged.

## Writer coordinate guard — 2026-10-27 (09.5 / AR3 / 19.2)

Reproduced and fixed a Python session writing to a different branch when both
branches shared a state ID. Writers now capture owner, branch and expected head;
native acceptance validates the full coordinate before mutation or durable append.
All batch/upsert/checkpoint/merge/restore entries are covered. Explicit refresh
retargets the session. A callback refresh cannot replace an in-flight call's
coordinate. Immutable markers share a small owner/branch binding and pin no history.

Native writers remain protected by their exclusive graph borrow. Physical
checkpoint/compaction preserves the owning identity; reopen creates a new owner
and rejects old markers. No persisted format or result shape changes.

Verification: 1,386 native / 56 ignored; 2,049 root Python / 1 skipped; 184
executable documentation examples, strict all-target Clippy and rebuilt release
FFI (three existing warnings). Bounded matched Python release medians on the same
extension: scalar writer update 8.47 → 8.66 microseconds (about 0.19 microseconds
extra); 1k-row bulk batch 1.464 → 1.459 ms (within local timing variation).
Receipt: `../benchmarks/write-coordinate-overhead-2026-10-27.json`. This does not
certify an FFI latency budget or production/RSS throughput.

This advances existing 09.5/AR3/19.2 without closing their remaining service,
compound topology and wider API scopes. Inventory remains **208 checked / 60 open**.
No new rows.

## Current topology-cache integrity — 2026-10-27 (33.2 component)

Explicit check_integrity now captures and verifies the current eligible GraphSpace
cache before archive reconstruction, which previously replaced it with fresh
derived data. Edge columns, active IDs/endpoints, isolate membership, neighbor
maps and CSR rows/offsets/edge IDs are checked with multiplicity. Cold/stale caches
are left untouched; invalid headers and poisoned locks return contextual errors.
The existing incidence factory is shared by cache construction and validation.
Sorting/comparison run in the detached phase; ordinary mutations do no extra work.

Four native regression groups cover valid empty/directed/undirected/parallel/loop/
isolate inputs, malformed columns/ranges/content/versions, detached captures,
stale/cold behavior and poisoning. Python checks cover warm caches, rejected
rewiring, successful rewiring and immutable old views. Final gates: 1,390 native /
56 ignored, 2,051 root Python / 1 skipped, 185 executable documentation examples,
strict all-target Clippy and rebuilt release FFI (three existing warnings).

Bounded release receipt: `../benchmarks/current-topology-integrity-2026-10-27.json`.
For the 100k-node one-version fixture, median cold capture/verify was 179/376 ms;
warm capture/verify was 177/422 ms. Warm verification additionally checks current
cached incidences. This measures explicit full retained integrity, not ordinary
write/query latency, RSS or a production SLA.

The current-cache component is complete. Existing 33.2 stays partial for secondary
index/other cache/service diagnostics, and AR2 still owns broader adjacency-policy
conformance. Receipt fields and storage formats are unchanged. Inventory remains
**208 checked / 60 open**, fixed 268 rows.

## Ordered/paged captured query slice — 2026-10-27 (21.1)

GraphQueryIndex.query_nodes/query_edges now add deterministic scalar/ID ordering
and checked offset/limit pages. GraphView.within_hops provides selected captured
multi-source outgoing/incoming/both traversal with induced internal edge closure.
Both reuse immutable source/time ownership and read without publication. Property
pages validate all matches before partitioning/sorting the requested rank interval.
See `ordered-pinned-queries-2026-10-27.md` for API/domain boundaries, exhaustive
reference checks, 1,404 native / 2,089 Python / 195 doc-example verification,
strict core lint and bounded release before/after measurements.

This completes ordering, pagination and bounded traversal components of existing
21.1. Arbitrary multi-edge patterns and wider ordinary Graph/Subgraph query/view
integration remain, alongside specialized 18.2 indexes and compound topology.
Inventory stays **209 checked / 59 open** with no new rows.


## Finite captured native query completion — 2026-10-27

21.1 now includes finite graph-shaped named bindings over captured predicates and
endpoint indexes, explicit direction/reuse, deterministic bounded pages and exact
bound graph views. Native/Python owner capture/build entry points are implemented.
See `graph-patterns-2026-10-27.md` for limits, independent exhaustive references,
full verification and bounded release evidence. 21.2/26.1 legacy query ownership,
specialized 18.2 indexes and compound topology acceptance remain open.


## Builder operand/effect-order repairs — 2026-10-27

Default compilation now preserves interleaved effects and subsequent reads for
algorithm/sampler builders. CSE keeps operand positions, limits reuse to known
value operations, and retains observable execution blocks in DCE. Reproduced wrong
results (7 instead of 2 after a write, 16 instead of 0 for reversed subtraction)
are fixed. Evidence: `builder-optimization-order-2026-10-27.md`.

Sixteen new cases; **2,119 root Python / 1 skipped**, **201 docs**; native baseline
unchanged at **1,410 / 56 ignored**, strict Clippy. Local 1k/10k alternating
optimization/reference receipts document the conservative fallback cost. No rows
added/closed: **210 checked / 58 open**. Broader typed effects/alias/lowering and
compound topology acceptance remain AR7.8/30.1/09.4b.2. The existing unfinished
builder power facade is documented under 30.1 without adding an audit row.


## Checked builder power — 2026-10-27

The preceding builder power gap is implemented for registered step pipelines:
explicit/reflected ** and CoreOps.pow share the existing checked native expression
kernel over node/edge maps and scalar operands, including exact integers, checked
real powers and atomic failure behavior. Receipt: `builder-power-2026-10-27.md`.
**1,413 native / 56 ignored**, **2,144 Python / 1 skipped**, **204 docs**, strict
all-target core Clippy. Bounded release receipts validate every result at 1k/100k
map rows. No rows added/closed; **210 checked / 58 open**. Other facades, alternate
plans, complete typed effects and compound topology remain in the existing scope.


## Checked elementary builder math — 2026-10-27

Completed existing abs/sqrt/exp/log and exact element-wise min/max facade methods
through shared native scalar kernels/comparison and existing map/atomic execution.
Legacy/IR lowering, selected scope, scalar fusion/broadcast, integer precision,
invalid domains/controls, cancellation and atomic rollback are covered.
`builder-elementary-math-2026-10-27.md`: **1,416 native / 56 ignored**, **2,212 Python
/ 1 skipped**, **207 docs**, strict all-target Clippy, bounded 1k/100k unary release
receipts. Initial matrix GIL worker-progress timing failure passed isolated/full
rechecks and is recorded under existing 29.26. No rows added/closed: **210 / 58**.
Other facades/effects/alternate plans and compound topology remain open.


## Tiny-divisor repair completed — 2026-10-28

Completed the interrupted native builder division fix: valid tiny/subnormal
nonzero divisors are accepted; exact signed zero still rejects. Node/edge and
Python lowering modes, atomic rollback and cross-language subnormal conversion
are verified. `builder-division-2026-10-28.md`: **1,417 native / 56 ignored**,
**2,236 Python / 1 skipped**, **208 docs**, strict all-target core Clippy. No rows
added/closed; **210 checked / 58 open**. Broader existing builder/effect and
compound-topology scopes remain unchanged.


## Effective-time event/activation indexes — 2026-10-28

Completed the existing 18.2 component with explicit immutable EffectiveTimeIndex
captures on Graph/DurableGraph: indexed global/entity event windows, structural
activation intervals and repeated canonical historical reconstruction. Explicit
recorded cutoffs, inactive IDs, retained source clocks, branch/head isolation and
transient rebuild policy are preserved. No new replay engine or automatic
mutation maintenance. `effective-time-indexes-2026-10-28.md`: **1,420 native /
56 ignored**, **2,250 root Python / 1 skipped**, **211 docs**, strict all-target
core Clippy, local 100/10k property-event release receipts. Whole-state reads
still replay the selected prefix; the larger narrow window measured 0.603 µs
indexed versus 7.346 µs scanned. Group-membership and attribute/fact validity
indexes remain within 18.2. No rows added/closed: **210 checked / 58 open**.


## Exact property-value intervals — 2026-10-28

Completed the next existing 18.2 component: EffectiveTimeIndex now returns exact
node/edge property-value and absence intervals inside active lifetimes, with
explicit recorded cutoffs, accepted-order ties and canonical retained-value
coalescing. Property/lifecycle postings skip unrelated history; no whole-graph
snapshot replay or automatic mutation maintenance. Stored boolean properties
express fact validity through the same API. `property-intervals-2026-10-28.md`:
**1,423 native / 56 ignored**, **2,274 root Python / 1 skipped**, **214 docs**,
strict all-target core Clippy and bounded 100/10k unrelated-event release receipts.
The larger fixture measured 0.173 µs indexed versus 4.128 µs scanned; build cost
was 5.549 ms. Group-membership indexes remain in 18.2. No new rows or premature
parent closure: **210 checked / 58 open**.


## Secondary-index family completed — 2026-10-28

GroupMembershipIndex completes the remaining 18.2 family: selected typed root
node/edge references, reachable nested revision links, source-qualified frozen
membership and deterministic direct/recursive reverse references. Canonical IDs
resolve local legacy aliases per source; plain integers do not imply references.
GraphView/Graph/DurableGraph/Subgraph expose explicit capture/build; rebuild/copy
preserve old captures and source/time pins. No implicit storage registration or
automatic maintenance. `secondary-indexes-exit-review-2026-10-28.md` reviews the
complete fixed index-family inventory and closes the existing 18.2 row.

Gates: **1,428 native / 56 ignored**, **2,285 root Python / 1 skipped**, **218 docs**,
strict all-target core Clippy. Native release 101/10,001-root fixtures compare
indexed reverse lookup against a borrowed selected-property scan, checking every
result. At 10,001 roots, medians were 0.203 µs for one direct hit, 644.510 µs for
the scan, and 0.779 ms to emit all 10,001 recursive references; build from an
already captured view cost 2.031 ms. No production/RSS/whole-owner-capture claim.

Fixed checklist moves **210 checked / 58 open → 211 checked / 57 open**, with no
new rows. Next core priorities retain their original scope: 09.4b.2 compound
execution/effects, 26.1/AR4/AR7.5 connected-view ownership, and 21.2 legacy pinned
query migration. Wider scale/storage/platform and service/Graphiti items remain.


## Canonical immutable query entry point — 2026-10-28

Completed an existing 21.2 component: native Graph.query no longer returns an
unimplemented placeholder. Graph/DurableGraph/Subgraph expose canonical GraphView
capture; GraphView.query_nodes/query_edges share the existing column predicates
and exact ordering/page kernel with explicit indexes. FFI options translation is
shared. No new query engine, automatic index work or changed legacy filter return
type. `query-capture-2026-10-28.md`: **1,431 native / 56 ignored**, **2,305 root
Python / 1 skipped**, **222 docs**, strict all-target core Clippy and checked
1k/100k native release receipts. At 100k nodes, current read capture costs 138.665
ms; ten-row pages measured 33.357 ms scanned versus 9.233 µs indexed, with a
separate 52.162 ms explicit index build. These expose existing materialization
costs, not a production latency claim.

21.2 remains partial with the legacy connected-view migration. Inspection also
identified owner-only selected-property checks in shared SubgraphOperations and
the Context overlay; that follow-up remains inside 26.1/09.4b.2, with no new row.
Fixed checklist remains **211 checked / 57 open**.


## Selected property read guards and writeback clarification — 2026-10-28

Shared connected property getters and Context/StepScope staged reads now enforce
selected membership and current liveness. Excluded parallel edge identities and
values cached by wider scopes cannot bypass the read boundary. No new state owner,
snapshot, mutation path or FFI business logic. `selected-property-scope-2026-10-28.md`
records native/manual/staged and Python coverage plus bounded 1k/10k scalar-read
release comparisons.

Full-suite review confirmed that native map attachment intentionally supports
active owner IDs outside an invocation selection for full-owner retained diffs.
That behavior is preserved, including the existing empty-invocation regression;
no attachment entries are dropped or regression tests weakened. Broader ownership
unification stays in 26.1/AR3. Python bulk accessor and pinned apply_view_batch
selection contracts remain unchanged.

Gates: **1,433 native / 56 ignored**, **2,309 root Python / 1 skipped**, **224 docs**,
strict all-target core Clippy. The query-capture and selected-read slices are
committed separately. No rows added/closed: **211 checked / 57 open**.


## Current immutable capture sharing — 2026-10-28

The measured repeated-capture bottleneck from 21.2 now has a weak selected-state
payload cache. Independent captures preserve separate writeback identity and
fresh branch/group metadata; clones retain their original identity. Property,
unset, topology and physical mapping changes invalidate reuse. Readers determine
payload lifetime, with no additional history pin. See
`current-read-sharing-2026-10-28.md` and `docs/api/current-read-sharing.md`.
This advances 21.2/AR7.5/32.2; legacy connected Subgraph migration and first-capture
materialization remain open. Fixed checklist remains 211 checked / 57 unchecked.


## Measured read/recovery follow-through — 2026-10-28

Current read payload reuse is followed by sparse canonical adjacency, a complete
1k/100k/1m-node/edge core workflow, single-buffer retained archive preparation and
direct presence/equality posting pages. Each component has a separate committed
receipt under priority-slices-2026-10-26.md, with full native/Python/docs gates and
explicit performance limitations (star row-probe regression and no million-scale
RSS improvement claim). Fixed checklist remains 211 checked / 57 unchecked.
Functional connected ownership and compound topology acceptance stay the next
priorities; large retained reconstruction/recovery memory remains 10.4/32.2.

## Core provenance link decision — 2026-12-08 / 17.1

**Accepted:** each evidence link carries both stable node/edge fact identity and
the exact pinned fact version supported by that source. Later edits do not retarget
old evidence. This answers the core link question; it does not choose an external
adapter contract or close 17.1/17.2. See the
[finite provenance exit](history/2026-12/provenance-exit-inventory-2026-12-08.md). Implementation
must preserve identity through explicit renames and distinguish independent owner
namespaces. Reserved identity aliases, frozen property names and source revision
IDs have different roles. No automatic recorded_by, read publication, permanent
audit pins or implicit retention policy is added.

### Initial meta properties qualified — 2026-12-08

`create_meta_node(attrs=...)` now publishes/stages initial content, semantic labels
and the managed source reference together, using shared native preparation in
memory/durable owners. Source e43cb8fb passes the complete local gates recorded in
[the component exit](history/2026-12/meta-creation-properties-2026-12-08.md). This advances existing
17.1 without closing it or adding rows. Continuing identity, exact supported-version
links, combined source-retention acceptance and their complete recovery exit remain
in [the finite provenance inventory](history/2026-12/provenance-exit-inventory-2026-12-08.md).


## Optional durable request receipts — 2026-12-13

Existing 10.4 / approved A16.2 now supports graph-scoped request IDs on durable
mixed `apply_batch` and its writer. Same typed payload returns the original IDs
and state without a new write; conflicting reuse rejects. One synced frame owns
effects and receipt recovery. Explicit forgetting ends the retry guarantee;
checkpoints/compaction/backup retain receipts without graph-history pins.
[Finite exit, compatibility and cost boundaries](history/2026-12/durable-request-receipts-2026-12-13.md).
No new checklist rows or deferrals: **225 checked / 43 open**, with 32 release-scope
rows and 11 deferred. Broader 10.4 memory, migration and platform failure obligations
remain open; optional receipt completion does not claim universal retry semantics
for other mutation entry points.


## Array count/shape correctness — 2026-12-14

Existing 29.3 now uses shared native non-null value counts for scalar/meta, array
and table-collection reductions. Explicit Nulls no longer count as observations;
entirely absent meta properties retain their established no-output behavior.
Native Boolean `&`/`|` now produce checked errors for mismatched lengths, and typed
`nunique()` delegates to native unique equality instead of Python representations.
[Finite slice, API correction and qualification](history/2026-12/array-count-shape-contracts-2026-12-14.md).
The queued Count/Null todo is completed; prior accepted counters remain readable
in immutable/history/recovered states. No new master row or deferment; broader
29.3/29.4/29.5/29.6/29.26 exits remain open.


## Current array-operator exit — 2026-12-14

**29.3 is complete** within the finite existing operator/type/shape contract.
Legacy native numeric describe now includes compact integers and retains integer
cancellation/finite means through shared exact accumulation. Native property
metadata/unique replace the two duplicated FFI loops and release the GIL; their
metadata/null/identity outputs stay distinct from numeric summaries. Empty typed
arrays reject explicit zero scalar divisors. [Provided-method reconciliation and
qualification](history/2026-12/array-summary-exit-2026-12-14.md) records the accuracy/time/allocation
trade-off without claiming general acceleration. Master: **226 checked / 42 open**,
**31 release-scope / 11 deferred**, with no added stable rows or deferrals. Broad
AR5, matrix 29.4, decomposition 29.5 and performance 29.6/29.26 remain open.


### 29.4 native memory-pool component — 2026-12-14

Generic pool access shares concrete typed instances instead of always panicking;
reuse/clear preserve actual outstanding bytes and invalid size arithmetic rejects
before cache/stat changes. [Contract and qualification](history/2026-12/matrix-pool-contract-2026-12-14.md).
GraphMatrix's ordinary allocator/backend selection is unchanged. 29.4 remains
open for the finite complete provided-method/domain map; no new stable row or
deferral. Pool counters are explicit checkout accounting, not RSS.


### 29.4 matrix collections — 2026-12-14

Registered collection numerical placeholders now use authoritative native stack,
Hadamard, real symmetric spectra, named transforms and metadata kernels. The owner
approved an owned pairwise element Pearson matrix with undefined NaNs; it replaces
the old scalar dimension proxy. Shared coordinate capture preserves f64 values
and checked i64 positions through collection and streaming tables; callback errors
propagate and missing graph interpretation explicitly rejects. [Implementation,
qualification and remaining finite exit](history/2026-12/matrix-collections-closeout-2026-12-14.md).
Broader 29.4 remains open for direct-matrix alias/domain reconciliation; no new
stable row or feature deferral. Current inventory remains 226 checked / 42 open.
