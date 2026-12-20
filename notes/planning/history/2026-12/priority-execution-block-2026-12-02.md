# Priority execution block — 2026-12-02

## Current release boundary — owner approved 2026-12-15

The [0.6.0 / 0.6.1 split](../../release-split-2026-12-15.md) is authoritative for release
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

## Bounded 0.6.0 release gates qualified — 2026-12-16

The supported read, mutation/execution/ownership and storage/workflow inventories
now have finite exits, with current source-qualified documentation/artifacts.
[Current release status](../../../../RELEASE_STATUS.md) links all four gates. Native
entity conversion, directed parallel lookup and ordinary node retained-group
expansion are repaired and compatibility logic is consolidated. The shared
application fixture computes query/index/table/path/matrix results after topology
changes, tracked restoration and archive/journal close/reopen.

Runtime dc5447d5 passes **1,962 native / 5,463 packaged Python / 347 examples**,
strict Clippy/fmt, serial recovery and **21 required platform jobs / 19 wheels**.
Alternate packaging passes 36 workflow/ownership cases. The existing directed-
ring benchmark is rerun at 1k/10k/100k with 15 observations; measured costs and
limits are retained in the [storage exit](../../release-storage-inventory-2026-12-16.md).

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
[Exact-source closeout and remaining gate](composite-entity-reads-2026-12-15.md).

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
[Implementation, exact-source qualification and remaining gate](related-entity-reads-2026-12-15.md).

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
[Finite exit, qualification, costs and remaining scope](neighborhood-sampler-reads-2026-12-15.md).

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
[Contract, source-qualified gates, costs and remaining scope](entity-traversal-reads-2026-12-15.md).

Exact 61b2edd5 passes **1,929 native /5,456 packaged Python /346 examples**,
strict Clippy/fmt and serial recovery; **21 platform jobs /19 wheels** pass.
Downloaded sdist matches509 production files; packaged Python matches63 files.
The closeout retains receipts and full cold-versus-retained-source measurements.

Master remains **228 checked /40 open /268 stable rows;29 release-scope /11 deferred**.
This completes the finite node-helper component. Low-level samplers, alternate
entity conversions and broader reader/liveness/direction certification remain in
the existing parents. The next four standalone Graph sampler helpers have
eight saved diagnostic counterexamples: unknown seeds admitted and property reads
through an unrelated empty fallback owner. See the closeout for the exact exit. No new stable rows, policy decisions or feature deferrals.


## Callback transfer cost component completed — 2026-12-14

Existing 29.6/29.26 has [qualified native callback wire elimination](matrix-callback-wire-2026-12-14.md)
at 7b8383c4: direct owned preparation/result data, moved metadata, one aligned caller
construction and in-place filter masks. Nine focused native/30 Python cases plus
full 1,924 native/5,456 packaged Python/346 examples pass, with strict Clippy/fmt,
serial recovery and 509 production/63 packaged-file matches. Platform run 49463008090 passed 21 required jobs/19 wheels, native gates and source rebuild; publication skipped. Downloaded sdist matches 509 production files at 7b8383c4. Native 224 and Python 672 observations measure actual
costs; apply-to-list checks the output-layout consumer. About 51%/42% fewer native
requested bytes at 512×32 versus reconstructed current-owner control; nonempty
Python callbacks and consumer medians improve on these bounded loaded fixtures.

Master remains 228 checked/40 open,29 release-scope/11 deferred. No new stable rows
or feature deferrals. Broad performance, budgets and reader/pipeline/storage/
conformance priorities remain open; the local callback copy component is complete.


## Major decomposition/derivative milestone closed — 2026-12-14

**29.5 is complete** within the [finite current provided contracts](matrix-decomposition-closeout-2026-12-14.md)
at 2b6f63fe. Unsupported tracked matrix-valued solvers now reject before work;
explicit detachment preserves original bindings/gradients. Current factor/JVP/VJP,
seeded output and supported arithmetic composition routes are reconciled.

Full local gates: **1,921 native /5,454 packaged Python /346 examples**, strict
Clippy/fmt, serial recovery and 509 production/63 packaged-file matches. Platform
run 49455675700 passed 21 required jobs/19 wheels, native gates and source rebuild; publication skipped. Downloaded sdist matches 509 production files at 2b6f63fe. Master **228 checked /40 open /
29 release-scope /11 deferred**; no new rows or feature deferrals. Next finite
performance target: existing 29.6/29.26's measured callback/wire copy/metadata costs.


## Major matrix-operation milestone closed — 2026-12-14

**29.4 is complete** within the [finite provided-method/domain exit](matrix-direct-closeout-2026-12-14.md)
at 815f3400. Native callback shape/labels/order, checked Python conversions,
symmetry/property consistency and empty CSR validity finish the direct-matrix
corrections. Full local gates: **1,919 native / 5,413 packaged Python / 345
examples**, strict Clippy/fmt, serial recovery and 509 production/63 packaged-file
matches. Platform run 49452876588 passed 21 required jobs/19 wheels and source rebuild; publication skipped. Its 509-file downloaded sdist matches 815f3400. Subsequent solver changes retain separate qualification. Eight native
callback cases/168 observations retain transfer/time/allocation costs.

Master **227 checked / 41 open / 30 release-scope / 11 deferred**; no new rows or
feature deferrals. Next finite 29.5 correction: tracked matrix-valued solvers must
reject unsupported gradients instead of silently returning detached outputs.


## Native matrix collections implemented — 2026-12-14

Existing 29.4 now has [actual native collection numerical execution](matrix-collections-closeout-2026-12-14.md)
at **6c92fc55 / f1177e66 / 9717f404**. Stack uses all inputs and preserves all-CSR storage;
Hadamard products, actual eigen/mean and named unary operations replace proxy/no-op
outputs. The owner approved owned pairwise Pearson matrices with undefined NaNs;
the shared native kernel now computes them. Native coordinate captures back both
collection tables and individual streaming tables, preserving f64 and checked i64
coordinates. Callback errors propagate; graph interpretation explicitly rejects.

Ten focused native and nineteen focused Python cases pass; fresh unpacked wheel:
**5,385 Python / 344 maintained examples**. **1,912 native / 53 ignored** (ten doctests), strict Clippy/fmt, separate serial
recovery and **508 production / 63 packaged-file** matches pass. Six matched native
stack controls / 84 observations retain time/allocation trade-offs in the closeout. [Final platform run 49409954434](https://github.com/rollingstorms/groggy/actions/runs/49409954434)
passed 21 required jobs/19 wheels, native gates and source rebuild; publish skipped. Downloaded sdist matches508 production files at9717f404. This qualifies collection source, not subsequent changes. Earlier49404488833 was superseded
when the owner approved the correlation contract. Matched native stack controls
compare correct repeated concatenation, not the old invalid placeholder.

**Next finite 29.4 exit:** direct GraphMatrix/UnifiedMatrix native/Python spellings,
logical-layout/storage/domain reconciliation using the existing numerical suites.
No new stable row or deferral; **226 checked / 42 open / 31 release-scope / 11 deferred**.
Broader 29.4 remains open. Decomposition and throughput retain separate rows.


## Major array-operator milestone closed — 2026-12-14

**29.3 is complete** within the [finite existing method/type/shape exit](array-summary-exit-2026-12-14.md).
Legacy numeric describe now shares exact accumulation, includes compact integers
and has explicit IEEE behavior. Property metadata/unique delegate to detached
native reads; explicit empty scalar-zero division rejects. All provided array
spellings are reconciled to existing kernels/domain suites. The exact summary
avoids projected input allocation but is slower in matched controls; preserve
that trade-off in existing performance work.

Source **8efe96f4** passes **1,897 native / 5,373 packaged Python / 343 maintained
examples**, plus the new foundation example separately, strict Clippy/formatting,
serial recovery and **507 production / 63 packaged-file** matches. Exact-source
platform run **49344562873** passes **21 required jobs / 19 wheels**; the
downloaded source archive matches all 507 production files. [Validated receipt](../../../benchmarks/history/2026-12/array-summary-ci-qualification-2026-12-14.json).
Master: **226 checked / 42 open / 31 release-scope / 11 deferred**; no new stable
rows or deferrals. Concrete AR5 metadata/unique loops are consolidated; broad AR5
remains open. This supersedes the following historical next-describe instruction.

**29.4 component implemented at ad8c251e / ed269b08:** generic native memory-pool access no
longer always panics, reused actual capacity is counted, clear preserves outstanding
allocations, rounded bucket reuse checks actual capacity, and oversized requests reject before
cache/stat changes. Final ed269b08 / fixture 2e5d77cc passes **1,902 native /
5,373 packaged Python / 343 maintained examples**, strict Clippy/fmt/serial
recovery and 507 source/63 packaged-file comparisons. Five focused native tests
pass again. [Platform run 49351813896](https://github.com/rollingstorms/groggy/actions/runs/49351813896)
passes all **21 required jobs / 19 wheels**; the downloaded archive matches all
507 production files. [Contract and qualification](matrix-pool-contract-2026-12-14.md).
The broader parent remains open; this is not another stable checklist row.

**Next finite numerical priority: 29.4 matrix operations.** Reuse completed
CSR/factor/solve/indexing/backend-ownership evidence and reconcile actual provided
methods/domains before changing implementation. Keep 29.5 promised decomposition
work and 29.6/29.26 throughput separate. Avoid reopening finished numerical slices.


## Array correctness continuation — 2026-12-14

The preceding **10.4 optional request-receipt component is complete** with
[exact-source local/platform qualification](durable-request-receipts-2026-12-13.md).
Its broader storage lifecycle row remains partial.

The next queued **29.3 / Remember 133** Count/Null issue is repaired, together with
native Boolean shape rejection and typed unique-count equality. See the
[finite slice and qualification](array-count-shape-contracts-2026-12-14.md).
Each repair has a separate implementation commit; no new stable row or deferral.
The broader 29.3 operator/domain exit remains open; whole numerical/performance
parents are not closed by a count/shape repair. Master remains **225 checked / 43
open; 32 release-scope / 11 deferred**.

The [finite current-operator inventory](array-operator-exit-inventory-2026-12-14.md)
is now written. Next implementation target: **legacy native numeric describe**,
which reproduces sum=0/count=3 where shared kernels/input give sum=3/count=4.
Preserve its numeric-summary shape and projection while fixing compact integers
and cancellation. Reconcile the finite provided operator/domain map against current
evidence and close 29.3 when its exit passes. Property-array unique/metadata FFI
loops are separate AR5 consolidation, preserving their distinct null/identity
policy; correct existing outputs do not alone keep the numerical row open. Do not reopen qualified count kernels or expand to NumPy syntax/broadcast
parity. Matrix/decomposition, GIL/throughput and budgets retain their existing rows.


## Analytics corpus milestone closed — 2026-12-13

**32.3 is complete** within the [qualified finite corpus](captured-read-indexes-2026-12-13.md):
55 existing numerical cases (385 finite matched checksums), nine captured-read/
complete-kernel phase families at three sizes, matched requested allocation/peak
and timing controls, and two-order public reference comparisons. Lazy shared
neighbor/incident indexes retain eager topology validation; immutable Python
first reads release the GIL. Loaded fixture public calls take about **31–46% less
time**; first-use shifts, slower bare warm-row reads and the small 1k combined
traversal increase are retained. These are not universal speed or memory budgets.

Exact source **4c2a7de5**: **1,875 native / 5,342 packaged Python / 341 examples**,
strict Clippy/fmt/serial recovery, **506 production / 63 packaged-file** matches,
and [verified CI](../../../benchmarks/history/2026-12/captured-read-indexes-ci-qualification-2026-12-13.json)
passes **21 required jobs / 19 wheels**, native gates and source rebuilding, with
publication skipped. Downloaded source archive also matches all 506 files.
**225 checked / 43 open / 32 release-scope / 11 deferred**, no new stable rows.

Next finite priority: **10.4 optional durable request-ID receipts** (A16.2 approved).
Implement canonical typed payload identity, original-result replay for identical
retries, conflicting-key reuse rejection, and receipt/operation atomicity through
journal replay, checkpoint/backup and reopen. Use the shared native acceptance
boundary; Python-only deduplication does not satisfy the durable contract.
Existing **29.3 Count/Null mismatch** remains Remember 133. Representative budgets
remain 32.1 and ingest/history/larger-scale targets remain 32.2; measured baseline
completion does not defer those original goals.

## Benchmark-regression investigation completed — 2026-12-13

The existing **32.3 / Remember 130** bounded investigation now has
[repairs, exact-source local gates and controlled receipts](../../algorithm-regression-investigation-2026-12-13.md).
Commits **6f64597f / a68d0aad** share validated immutable full input/output captures
and replace discarded PageRank/components weight maps with selected-read validation.
Historical/before/after artifacts, both orders, identical seeded fixtures and
reference checks show about **18–27% less public call time** across 1k/10k/100k
nodes; raw phase records and allocation controls are retained. External machine
load continued. Cold current calls remain slower than rebuilt historical; the
fresh-capture cost is explicitly open, not hidden by held-view timings.

Local source a68d0aad: **1,872 native / 5,338 packaged Python / 341 examples**,
strict Clippy/fmt/serial recovery, **506 production / 63 packaged-file** matches.
Fresh production-equivalent [platform matrix 49166383931](https://github.com/rollingstorms/groggy/actions/runs/49166383931)
passes all **21 qualification jobs / 19 wheels**, source rebuilding and native
gates; publication skipped. [Downloaded and validated receipts](../../../benchmarks/history/2026-12/algorithm-regression-ci-qualification-2026-12-13.json)
match all 506 production sources, also verified in the downloaded source archive.
The first dispatch was superseded after regenerating the stale 09.4 checklist
count in the capability publication; no runtime changes there.
Main README unchanged. **224 checked / 44 open / 33 release-scope / 11 deferred**;
32.3 remains open. No new stable rows or deferrals.

Next finite priority remains **32.3 cold captured-read indexes**: measure and
remove eager neighbor/incident-index construction from captures whose consumer
never requests those indexes, while retaining upfront topology validation and
shared immutable read semantics. The investigation specifies its finite parity,
first-traversal and allocation/timing exit. This is a measured repair candidate,
not a new roadmap row or a promise to remove all snapshot cost. Existing **10.4
optional durable retry receipts** (A16.2) and the **29.3 Count/Null mismatch**
(Remember 133) remain separate queued work.

## Ordinary mutation milestone closed — 2026-12-13

[Implementation and local qualification](ordinary-mutation-closeout-2026-12-13.md)
are complete at **1c7a905e**: **1,868 native / 5,333 packaged Python / 341 examples**,
strict Clippy/formatting/serial recovery and all **506 source / 63 packaged-file**
comparisons. The finite supported caller review is complete. Explicit selected
writers preserve the native owner-wide historical writeback contract; Python
bound setters recheck their source after decoding; meta re-aggregation uses one
retained-source bulk update through both wrappers.

Final-source [platform matrix 49135668200](https://github.com/rollingstorms/groggy/actions/runs/49135668200)
passes all **21 qualification jobs / 19 wheels**, source rebuilding and native
gates, with publication skipped ([verified receipt](../../../benchmarks/history/2026-12/ordinary-mutation-ci-qualification-2026-12-13.json)).
**09.4 is closed**; no wider 09.4b.2/30.1 facade or storage retry obligation closes
by implication. The
previous f544c375 source now has a [verified completed matrix](../../../benchmarks/history/2026-12/ordinary-mutation-ci-qualification-2026-12-09.json).
Current master: **224 checked / 44 open / 33 release-scope / 11 deferred**.
The existing **32.3** benchmark-regression todo now has a
[bounded next investigation and timer audit](../../algorithm-regression-investigation-2026-12-13.md),
not a new stable row or a claimed throughput repair.

## Ordinary mutation repairs qualified — 2026-12-09

Native active imports now publish by default, with an explicit manual loader.
Node/edge accessor column assignments now use one native bulk operation at every
size, preventing scalar-loop prefix publication. Existing ID order, manual pending
work, typed values and immutable reads are preserved. [Slice and finite next exit](ordinary-mutation-slice-2026-12-09.md).
**09.4 remains open** for its remaining composition/writeback caller map; no new
master rows or deferrals.

Source **f544c375**: **1,863 native / 53 ignored / ten doctests**, strict Clippy,
formatting and fresh serial recovery; unpacked wheel **5,285 Python / one skipped /
340 examples**, **506 production / 63 packaged-file** matches. New
[platform qualification](https://github.com/rollingstorms/groggy/actions/runs/48334252377)
is pending. Prior provenance source 6b6feb5b passes its own 21 jobs / 19 wheels;
that result is not reused for these changed Rust/FFI sources. No publication.

**17.1/17.2 complete; 223 checked / 45 open; 34 release-scope / 11 deferred.**
Earlier blocks retain their historical source/fixture boundaries.

## Evidence lifecycle milestone closed — 2026-12-09

**17.2 is complete** within the explicit property/reference-change model.
Corrections preserve earlier content and exact source pins; withdrawal uses an
explicit caller-owned validity property. Effective/recorded reads, independent
support, atomic rejection, archive/owned restore, durable reopen/checkpoint/backup,
incomplete-frame recovery and branch/purge/open-reader lifetime have a
[finite exit](evidence-lifecycle-exit-2026-12-09.md). Existing native bulk
setters provide this contract; no extra lifecycle API or implicit policy was added.

Fixture **86ec398a** retains all **506 production sources** identical to **6b6feb5b**.
Full local gates: **1,861 native / 53 ignored / ten doctests**, strict Clippy/fmt;
fresh unpacked existing wheel **5,257 Python / one skipped / 339 examples**.
The production-equivalent [platform run](https://github.com/rollingstorms/groggy/actions/runs/48329212521)
is separate and predates these nine local lifecycle cases/example. No publication.

**223 checked / 45 open / 268 stable rows; 34 release-scope / 11 deferred.**
No new rows or deferrals. Next bounded work: finite **09.4 ordinary mutation
migration** exit inventory; broader builder/custom/streaming obligations remain
in their own existing rows. Earlier blocks preserve historical source boundaries.

## First-class provenance milestone closed — 2026-12-09

**17.1 is complete**: persistent source-qualified node/edge fact identity, exact
supported-version pins, direct/recursive many-to-many evidence lookup, and atomic
source-retention/meta identity/content acceptance. Legacy qualification is explicit.
Schema, clocks, rejected writes, nested sources, recovery, backup/checkpoint and
explicit purge/open-reader lifetimes have a [finite exit](atomic-evidence-exit-2026-12-09.md).
Correction/withdrawal remains separate **17.2**, now the next bounded target.

Source **6b6feb5b**: **1,860 native passes** including ten doctests / **53 ignored**,
strict Clippy, formatting and serial crash recovery; fresh unpacked wheel **5,248
Python / one skipped / 338 examples**, **506 production / 63 packaged-file** matches.
Fresh [platform run 48329212521](https://github.com/rollingstorms/groggy/actions/runs/48329212521)
is tracked separately; no old platform result is reused. No publication.

**222 checked / 46 open / 268 stable rows; 35 release-scope / 11 deferred.**
No new rows or deferrals. 07.3, 07.4 and 08.3 remain closed. Broader execution,
numerical, storage and scale obligations retain their existing rows. Older blocks
below record historical counts and source boundaries.

## Priority slice qualified — 2026-12-08

**08.3 schema evolution is closed** within the accepted global durable policy.
Existing execution rows now include supplied register-plan convergence, repeatable
planning and shared ordered IR binding dependencies. **17.1 remains open**, with
atomic initial meta-node content/labels now complete as one native batch. The
owner accepted stable fact identity plus an exact supported-version pin; a group
content hash alone does not supply continuing identity. See [latest component](meta-creation-properties-2026-12-08.md).

Source **e43cb8fb**: **1,848 Rust tests** including ten doctests / **53 ignored**,
strict Clippy, formatting, serial crash recovery; fresh unpacked wheel **5,212
Python / one skipped / 336 examples**; **505 production / 63 packaged-file** matches.
Earlier b45d512e-equivalent run 48224626976 passes 21 required jobs / 19 wheels;
new Rust/FFI source has its own [run 48227015514](https://github.com/rollingstorms/groggy/actions/runs/48227015514),
whose completion/receipt is a separate gate. No publication.

**221 checked / 47 open; 36 release-scope / 11 deferred.** No new rows. The next
17.1 deliverable is a persisted source-qualified stable fact identity linked to an
exact retained version, with explicit compatibility/recovery evidence. Combined
source-retention/episode acceptance and correction/withdrawal remain visible.
Broader execution, numerical, lifecycle and scale obligations retain their rows.

## Explicit register-plan convergence qualified — 2026-12-08

Source **7040abc0** completes the named supplied-plan convergence component under
30.1 / 09.4b.2 / AR7.8. One native register executor reuses exact typed stopping
criteria, preserving register/carry state, supplied program precedence, selected
identities, transient outputs, one acceptance and rollback. Ordinary lowering and
the deferred machine-code JIT contract remain unchanged.

Gates: **1,845 native / 53 ignored / ten doctests; 5,190 packaged Python / one
skipped / 335 examples**, strict Clippy, formatting and serial process-kill recovery.
All **505 production sources / 63 packaged files** match. Opposite-order bounded
controls record criterion cost and fixed-path variation; no universal speed claim.
See [component exit](register-plan-convergence-2026-12-08.md). Fresh final-source platform qualification remains a
release gate. No publication.

**221 checked / 47 open; 36 release-scope / 11 deferred.** 08.3, 07.3 and 07.4
remain closed. Next concrete existing-row work: repeatable public IR planning;
false in-place binding cycles remain a separate named dependency-resolution issue.
No new master row is added and no wider execution parent is closed.

## Schema evolution milestone closed — 2026-12-08

**08.3 is complete within the accepted 0.6.0 contract.** Global durable policy,
explicit in-memory session/call policies and atomic compatible migration stages
have a [finite enforcement exit](schema-evolution-exit-2026-12-08.md). Branch-specific policies remain deferred.
No runtime change was needed for this closeout; new fixture source `f97fabd2`
uses qualified production `9247a7aa` with all 505 production files unchanged.
Fresh unpacked-wheel gates: **5,169 Python / one skipped / 334 examples**;
focused native review **27 passed**. Existing full native qualification is 1,844.
Final-source platform testing remains a release gate; no publication.

**221 checked / 47 open / 268 total; 36 release-scope open / 11 deferred.**
07.3 and 07.4 remain complete. Next bounded execution component under 30.1:
explicit register-plan convergence, preserving supplied programs and native
carried-slot semantics. Broader execution parents remain open; no new master rows.
Earlier progress blocks below retain historical counts and source boundaries.

## Owner scope update and 07.3 closure — 2026-12-08

**220 checked / 48 open / 268 stable rows; 37 open release-scope rows and 11 deferred.**
07.3 is complete within the owner's accepted existing-type scope. Additional
numeric widths, branch-specific schemas and broader broadcasting are future work.
Multi-client concurrency/service rows 09.5 and 33.3 are now deferred beyond 0.6.0;
embedded guarantees stay in scope. Optional durable request IDs are approved work,
not an implemented feature. Reuse existing benchmark harnesses and review their
measurement boundaries before adding infrastructure.

Next major row: **08.3 schema evolution**. Global-policy ownership is resolved;
finite enforcement checks remain. The existing source `9247a7aa` evidence is
**1,844 native / 5,164 packaged Python / 334 examples**. Fresh platform qualification
remains a release gate. No runtime change or release is made by this scope update.
See [owner decisions](../../release-scope-decisions-2026-12-08.md) and [07.3 exit](property-types-exit-2026-12-08.md).
Earlier counts and pending markers below are historical, superseded here.

## Existing property types qualified; contract choices pending — 2026-12-08

Follow-up **`9247a7aa`** (conversion implementation `ed6fef80`) passes **1,844
native / 5,164 packaged Python / 334 examples**, strict Clippy, formatting and serial
crash recovery. **505 production sources / 63 packaged files** match the receipts.
[07.3 finite exit inventory](property-types-exit-2026-12-08.md) records exact
existing-type portability and the repaired f32-to-integer overflow rejection.
The new ontology regression covers one atomic label/relation/property data stage,
including rejection, retained reads, journal replay and backup.

**07.4 remains closed. Inventory: 219 checked / 49 open / 268 total**, with
**40 release-scope rows / nine deferred**. 07.3 still needs the numeric-width answer;
08.3 still needs schema ownership across branches and its finite legacy/manual
enforcement review. No new master rows or additional type/policy decisions are
inferred. Fresh platform qualification of this changed runtime remains a release
gate; run 48171976296 targets only preceding source d216b6b5. Unreleased.

## Major milestone closed — 07.4, 2026-12-08

**07.4 value-change semantics is complete**, at implementation `d216b6b5`.
[Finite exit review](value-change-semantics-exit-2026-12-08.md) records all
23 current variants, exact upsert replacements, checked malformed-value rejection
and existing explicit per-column large-value compaction. This is one major-row
closure, not only another component fix. No new stable row is added.

Final-source local gates: **1,841 native / 5,163 packaged Python / 334 examples**,
strict Clippy, formatting and serial crash recovery; **505 production sources /
63 packaged files** match the receipts. Fresh
[platform qualification](https://github.com/rollingstorms/groggy/actions/runs/48171976296)
is pending separately. Unreleased.

**Current inventory: 219 checked / 49 open / 268 total; 40 release-scope open,
nine deferred. Next active row: 07.3 property types, then 08.3 schema evolution.**
An explicit question about additional numeric property widths is pending; no new
widths or removal of intended features is inferred. Earlier progress blocks below
are historical and retain their original source/qualification boundaries.

## Active milestone closure plan — 2026-12-08

**This section supersedes the older “next slice” ordering below.** The owner
requested visible progress on major checklist rows, while retaining useful
improvements. Baseline: **218 checked / 50 open / 268 stable rows**, including
**41 release-scope rows and nine deferred**. No row closes from this planning
change; the expanded release scope is unchanged.

### Execution rules

1. Work on **one named existing row at a time**. 07.3, 07.4, 08.3, 17.1, 17.2 and 09.4 are now closed. The next bounded case is the existing [32.3 benchmark-regression investigation](../../algorithm-regression-investigation-2026-12-13.md).
   Related parent rows may close only when their own full exits are demonstrated.
2. Start with a bounded inventory of remaining cases and existing evidence.
   Reuse completed work; do not reimplement history, views or storage foundations.
   List exact public entry points and fixtures before expanding an audit.
3. Each implementation commit must name the target row, the requirement it
   finishes, its verification, and what remains before that row can close.
4. Newly discovered defects block the active milestone only if they invalidate
   its promised behavior, its required verification, or data integrity. Record
   unrelated findings against their existing row and continue the active target.
   A new release requirement needs an explicit scope decision; discovery alone
   does not expand the active milestone.
5. A slice ends with one of: **row closed with evidence**, **named remaining
   requirements**, or **specific blocker/owner decision**. Report major rows
   closed separately from component fixes. Test counts alone are not milestone
   completion. Do not promise a checkmark before its evidence exists.
6. Cross-cutting rows such as 01.2, 05.3 and AR7.11 remain required gates.
   Evaluate them against the finite supported-surface inventory and contracts,
   rather than making every adjacent improvement a new prerequisite. Their
   original obligations remain; future additions receive their own review.

### Ordered major-row targets

| Order / state | Existing row | Deliverable / exit | Boundary |
| --- | --- | --- | --- |
| **1 — Closed** | **07.4: value-change semantics** | Complete the finite value/mutation/history/storage matrix below; repair demonstrated gaps; document the large-value reuse/deduplication policy; publish an exit review and check off 07.4 when all cells are accounted for. | Reuse completed 11.2/12.2/10.3/13.3/14.2/15 work. Byte-level value-diff encoding is a separate concern. No general reader/layout audit. |
| **2 — Closed within owner-approved 0.6.0 scope** | **07.3: property types** | Existing 23-variant lifecycle and detached reference portability are qualified. Owner accepts current numeric widths; additional unsigned/other widths are deferred beyond 0.6.0. Exit: `property-types-exit-2026-12-08.md`. | f64 defaults and native temporal types are already complete. Do not invent unsigned/complex/timezone property promises or silently drop intended types. |
| **3 — Closed** | **08.3: schema evolution** | Global installed policy is accepted for 0.6.0; branch-specific policies are deferred. Ontology data migration/recovery/backup evidence exists. Finish the finite supported legacy/manual enforcement review, then close 08.3. | Reuse the existing staged policy/data migration workflow. Any unresolved owner policy is a named blocker, not permission to start unrelated audits. |

Completed subsequent targets: **17.1** source-qualified identity/atomic evidence and
**17.2** explicit correction/withdrawal. Their finite exits are
[17.1](atomic-evidence-exit-2026-12-09.md) and
[17.2](evidence-lifecycle-exit-2026-12-09.md). Current inventory: **224 checked /
44 open; 33 release-scope / 11 deferred**. **09.4** now closes with its bounded
public ordinary-mutation map, native defaults/composition/writeback repairs and
all final-source local/platform gates passing. The next bounded case is the
existing **32.3** benchmark-regression investigation. The existing wider
09.4b.2/30.1 execution obligations remain distinct; no parent closes by implication.

These are closure targets, not estimated one-slice completions. If a target needs
an owner answer, state the exact question and continue its independent work;
if none remains, advance to the next queued row with the blocker visible. The
remaining release domains stay mapped in the master checklist priority table.

### 07.4 finite exit inventory

Use `src/types.rs::AttrValue` at the starting implementation commit as the
explicit variant inventory (**23 variants at this planning checkpoint**). Include
compact/compressed representations, both float widths and vectors, temporal
values, JSON/bytes, pooled references and node/edge ID arrays. Distinguish exact
stored representation from documented logical equality. Unsupported combinations
must have a documented checked rejection, not a skipped or silently omitted cell.

| Required case family | Required evidence |
| --- | --- |
| Null, absence and deletion | On nodes and edges, distinguish a never-set key, explicit Null, unset, entity deactivation and explicit retained-state restoration. Verify typed old/new values and immutable pre-change views. |
| Value and type replacement | Account for every variant across accepted assignments, type changes and repeated equal assignments, using the documented exactness rules for floats/compressed values. Preserve the source behind old views and immutable group revisions. |
| Scalar, bulk and mixed batches | Verify the shared mutation contract, duplicate/invalid input rejection without partial values or consumed IDs, and one accepted publication with explicit per-change times or one batch-clock default. |
| Recorded and effective reads | Verify current, recorded-state and effective-time reconstruction, including backdated changes and the accepted later-write-wins rule at equal effective timestamps. |
| History operations | Reuse or extend evidence for branch switching, explicit restore modes, tracked revert and merge; preserve typed values, absence and reference identity. |
| Retained storage | Account for each variant through full retained archive, journal replay/reopen, backup and supported compaction/purge; retained references must remain readable or explicitly reject before acceptance. Active JSON export is not the retained-storage oracle. |
| Large values | Inspect current reuse and allocation behavior for equal text, bytes and vectors. Record whether reuse is exact, logical or absent, including retention consequences. If an additional deduplication policy is required beyond accepted behavior, present that decision explicitly; do not claim it is already implemented. |

First implementation action: map existing fixtures in `tests/property_values.rs`,
`tests/property_unset.rs`, `tests/property_persistence.rs`, their Python counterparts
and the linked history/restoration/storage exit reviews onto this matrix. Identify
missing cells before adding tests. Use representative cross-products where one
shared implementation applies; avoid duplicating every already-proven path.

**Closeout requires:** every case accounted for by implementation/evidence or an
explicitly accepted contract boundary; focused regressions for actual gaps;
repository-required native/FFI/Python gates for changed code; updated API/decision
documentation; a source-pinned exit review; and the existing 07.4 checkbox changed.
A proposal, a passing subset, or an unresolved deduplication decision cannot close
this row. No feature scope is removed by this plan.

## Checked visualization priority slice — 2026-12-08

[Completed component](checked-visualization-readers-2026-12-08.md) at **4ad56edd**
unifies native subgraph visualization with the shared immutable snapshot/layout
adapter. Invalid captures reject rendering and server startup. Python node/edge
accessors retain original IDs/properties and exact node-only/edge-endpoint scope;
their temporary graph builders are retired. Layouts borrow immutable payloads,
clones share identity, and circular start angles are honored.

Direct native table adapters also reject invalid IDs and dangling endpoints before
output, preserving their table presentation and advisory policy. Structural checks
borrow cells and reuse identity sets without property-payload copies.

Final gates pass **1,836 native / 5,151 packaged Python / 333 executable examples**,
strict Clippy, formatting and serial crash recovery, with **505 production sources /
63 packaged files** matched. Matched native controls show allocation-free cloning
and lower frozen-capture allocation volume; live capture has higher allocation-call
counts and slightly higher timings/peak, retained explicitly in the receipt.
No general performance guarantee follows.

Fresh [platform run 48099762416](https://github.com/rollingstorms/groggy/actions/runs/48099762416)
is queued/running for this source. Preceding visualization source 63f89e26 passed
all 21 jobs / 19 wheels / 505 source comparisons in run 48093764816; that receipt
does not qualify the native table follow-up. Remaining layout/transport/domain work stays under
existing rows. Master remains **218 checked / 50 open**. Unreleased.

## Checked export priority slice — 2026-12-07

[Completed reader consolidation](checked-graph-export-2026-12-07.md) at
**483a6d03** unifies current/frozen/graph export through checked Rust readers.
Stale or endpoint-incomplete connected selections reject; frozen properties are
borrowed rather than cloned into another snapshot. The Python facade delegates
to native conversion, preserving source direction, arbitrary scalar property names
and parallel edge occurrences. Explicit exclusion skips property payload reads.
Existing complex-value text and generated destination edge-key limits remain.

Final local gates pass **1,823 native / 5,145 packaged Python / 332 documentation
blocks**, strict Clippy, formatting and serial crash recovery; **505 production
sources / 63 packaged files** match pinned evidence. The optional destination is
absent locally: recording-sink tests qualify FFI marshalling, and documentation
conditionally skips actual destination calls. The completed
[platform run 47959305376](https://github.com/rollingstorms/groggy/actions/runs/47959305376)
passes all **21 required jobs / 19 wheels / 505 source comparisons**, including
the real optional-package calls on maintained Linux. Publication skipped.

Matched native controls retain requested allocation and instrumented timing costs,
with no Python destination or general production-performance claim. The prior
reader source **ecd88b21** now separately passes all **21 required jobs / 19 wheels /
505 source comparisons**; its receipt does not qualify the new exporter.
Master remains **218 checked / 50 open**. Unreleased.

## Reader priority slice — 2026-12-07

Completed [checked raw CSR readers](raw-csr-readers-2026-12-07.md)
and [temporal reader coordinate repairs](temporal-reader-coordinates-2026-12-07.md).
Raw BFS/Dijkstra share native kernels with captured readers, reject invalid input
and clear reusable outputs on failure. Sorted IDs avoid a temporary identity set.
Explicit graph state/window reads now use the requested end lineage; fourteen
Python index methods enforce captured state/range/timestamp coordinates.

Source **ecd88b21** passes **1,816 native / 5,126 packaged Python / 330 executable
examples**, strict Clippy, formatting and separate serial crash recovery. All
**505 production sources / 63 packaged files** match pinned evidence. Matched
controls retain both initial validation overhead and the optimized follow-up;
small-case costs remain mixed and no universal performance bound is claimed.
Fresh [platform run 47955858218](https://github.com/rollingstorms/groggy/actions/runs/47955858218)
passes all **21 required jobs / 19 wheels / 505 source comparisons** for
**ecd88b21**, including source rebuilding and fresh native gates. Publication skipped;
this historical source qualification does not cover the subsequent export change.

Master remains **218 checked / 50 open**; these complete bounded reader components,
not the broader liveness/adjacency/API parents. `@compiled` stays deferred until
machine-code JIT. Unreleased.

## Builder priority slice — 2026-12-07

Completed [grouped values and effective strategy](builder-groups-strategy-closeout-2026-12-07.md),
[timed bulk setters and faithful graph effects](builder-timed-setters-2026-12-07.md),
and [literal precision / ordinary loop export fixes](builder-literal-fidelity-2026-12-07.md).
The concrete large-integer loss is repaired; no new master rows are added.

Final source **4111291d** passes **5,078 packaged Python / 329 examples**, all
**505 source / 63 packaged-file** comparisons and Python 3.8 grammar. Rust/FFI
bytes match the completed **1,807-test / strict Clippy / serial recovery** gates;
reuse is source/log verified. [Final platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47899391401)
passes all **21 required jobs / 19 wheels / 505 source comparisons**, including
fresh native gates and source rebuilding; publication skipped. Grouped and
literal-control baselines retain exact artifact identities and measured limits.

Fixed facades: **8 completed / 1 deferred**; master: **218 checked / 50 open**.
The owner deferred `@compiled` until machine-code JIT; see
[the decision](builder-compiled-contract-2026-12-07.md). Broader parent
scope remains open. Unreleased.

## Builder graph values and convergence — 2026-12-07

[Two completed frontend components](builder-values-convergence-closeout-2026-12-07.md)
add immutable mask-selected graph values and actual bounded ordinary-loop
convergence, with explicit capture policy, exact identity/numeric boundaries and
failure-safe recording. The facade inventory is now **6 of 9 complete**. Final
source **60a546b1** passes **1,804 Rust / 4,882 packaged Python / 325 examples**,
strict Clippy, serial recovery and all **504 source / 63 packaged-file** checks.
Validated iteration pins remove a redundant scan while preserving checks. Paired
controls show fixed-four-iteration final/old ratios of 0.960–1.013x; no consistent
convergence timing gain from the pin follow-up is established. Actual checks have
explicit measured cost. [Final platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47814514949)
passes all **21 required jobs / 19 wheels / 504 production-source comparisons**,
including source rebuilding; publication was skipped. The fixed
master inventory remains **218 checked / 50 open**; wider parent scope is explicit
in the closeout. Package remains unreleased.


## Builder topology and explicit results — 2026-12-06

[Five completed components](builder-topology-closeout-2026-12-06.md) finish
numeric mask union, neighbor-ID lists, component labels, multi-source mask paths
and explicit message-result selection/imported stages. Four of the nine prior
facade boundaries are complete; five remain. Final source **3baaa08e** passes
**1,797 Rust / 4,764 packaged Python / 322 examples**, strict Clippy, serial
recovery and **502 source / 62 packaged-file** checks. Matched controls retain
initial marker overhead and the direct-retention follow-up separately. [Platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47660689753)
passes all **21 required jobs / 19 wheels**, with extracted-source rebuilding and
502 production-source comparisons; publication was skipped. Inventory remains **218 checked /
50 open**; broader parents stay open and the package remains unreleased.

## Latest working handoff — public edge builder facade, 2026-12-05

Source **f1b1c132** connects public edge initialization/saving to existing native
kernels, including typed selected values, ordinary/atomic and transient/persistent
modes, ordered reads, rollback and nested durable loops.
[Completed component and concrete remaining facade boundaries](public-builder-edge-facade-2026-12-05.md).
Local exact-wheel gates pass **4,543 Python / 317 examples**, with all **500 source /
62 packaged-file** comparisons. Native/FFI bytes are unchanged; native gate reuse
and original **1,787-test / strict Clippy / serial recovery** evidence are explicit
in the [receipt](../../../benchmarks/history/2026-12/edge-facade-local-qualification-2026-12-05.json).
[Final-source platform run 47598265646](https://github.com/rollingstorms/groggy/actions/runs/47598265646)
passes all 21 required jobs / 19 wheels / source rebuilding and all 500 source
comparisons; [verified receipt](../../../benchmarks/history/2026-12/edge-facade-ci-qualification-2026-12-05.json).
Workflow head 20607df8 has the same production bytes as f1b1c132; publication is skipped. The preceding 1287f12b checkpoint
passes all 21 jobs / 19 wheels in run 47595634335, with its verified receipt in
[that closeout](stage-identity-edge-insertion-2026-12-05.md).
Inventory stays **218 checked / 50 open / 268 total**. No new master row or
production performance claim; wider frontend/policy/service scope remains open.

## Latest working handoff — stage identity and edge insertion, 2026-12-05

Source **1287f12b** completes generated plan-local stage IDs, optional labels,
nested/build/lowering preservation and independent IR clones. Prepared/manual
bulk edge creation shares private storage insertion without repeated prepared
endpoint filtering. The final raw-inspection compatibility guard retains legacy dictionaries without IDs. [Completed components, limits and costs](stage-identity-edge-insertion-2026-12-05.md).
Exact local gates pass **1,787 Rust / 4,433 Python / 316 examples**, strict Clippy,
serial recovery and all **500 source / 62 packaged-file** comparisons.
[Local receipt](../../../benchmarks/history/2026-12/stage-edge-final-local-qualification-2026-12-05.json).
Preceding c8b9b434 controls retain 160 samples: unoptimized plan-building costs rise about
6–17%; optimized plan and bulk insertion results are mixed. No runtime speed or
production budget claim. Platform run 47595634335 passes all 21 required jobs /
19 wheels for this source; its verified receipt is in the closeout. Earlier
matrices remain attached to their historical sources.
Inventory remains **218 checked / 50 open / 268 total**. A14.1 naming is
implemented; persistent caching, wider frontend/publication and A15 work remain.

## Owner decision update — A14.1, 2026-12-05

Generated stable stage IDs with optional readable names and typed outputs are
confirmed. See the [owner record](../../workbook-answers-2026-10-22.md#owner-answer--pipeline-intermediate-naming-2026-12-05).
Earlier entries calling the naming choice unanswered are historical. Generated
identity/optional labels are implemented in the
[bounded stage/edge slice](stage-identity-edge-insertion-2026-12-05.md); cache policy remains open under existing pipeline
items; A15 workload/service targets remain unanswered. No master implementation
row closes from this decision alone: **218 checked / 50 open / 268 total**.

## Latest working handoff — shared creation batches, 2026-12-05

Final source **1765e7f8** shares creation-row lowering between writers/manual APIs,
uses one prepared manual storage boundary and skips unused default-clock key
membership work. [Finished component, timing controls and open work](manual-creation-closeout-2026-12-05.md).
Combined local gates pass **1,785 Rust / 4,405 packaged Python / 315 examples**,
strict Clippy, serial recovery and all **500 source / 62 packaged-file** checks.
[Local receipt](../../../benchmarks/history/2026-12/manual-creation-local-qualification-2026-12-05.json).
[Final-source platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47527530459) passes all 21 required jobs /
19 wheels / 500 source comparisons, at source-equivalent workflow head 676306f8.
[Verified receipt](../../../benchmarks/history/2026-12/manual-creation-ci-qualification-2026-12-05.json); publication skipped. The preceding
source 72e28be5 passed its own separately retained matrix. Initial measured cost increases
and final opposite-order controls are retained; final ratios span 0.90–1.15x.
Inventory remains **218 checked / 50 open / 268 total**. Broader publication,
property/schema/provenance and A14.1/A15 work remains in the existing priorities.


## Latest working handoff — path outputs and scalar parity, 2026-12-05

Source **72e28be5** completes explicit path order/cumulative output and shared
native scalar arithmetic. The Python constant-folding pass retains its name but
no longer evaluates native arithmetic through Python operators. Both finite
repairs are committed; [component checklist and remaining work](path-output-scalar-closeout-2026-12-05.md).

Combined-source gates pass **1,783 Rust / 4,399 packaged Python / 314 examples**,
strict Clippy, serial recovery and **500 source / 62 packaged-file** comparisons.
[Local receipt](../../../benchmarks/history/2026-12/scalar-arithmetic-local-qualification-2026-12-05.json).
[Final platform run 47523763474](https://github.com/rollingstorms/groggy/actions/runs/47523763474) passes all 21 required jobs / 19 wheels /
500 production-source comparisons, at source-equivalent head ae5f983b.
[Verified CI receipt](../../../benchmarks/history/2026-12/scalar-arithmetic-ci-qualification-2026-12-05.json); publication skipped.
Continue the existing publication/alternate-plan and property/schema/provenance
priorities. No new traversal audit or stable checklist row. Inventory remains
**218 checked / 50 open / 268 total**: 41 release rows and nine deferred.


## Latest working handoff — component/path options, 2026-12-04

Final production source **33f87541** completes the bounded direct component/path
option inventory and Python reader bindings. Shared weak labels/indexing, optional
read profiling, inclusive hop bounds, heap path enumeration, checked neighbor-ID
arrays and Python budgets/targets are implemented and committed.
[Component checklist, contracts, timing controls and open question](component-path-options-closeout-2026-12-04.md).

Combined gates pass **1,778 Rust / 4,299 Python / 313 examples**, strict Clippy,
serial recovery and **500 source / 62 packaged-file** checks.
[Local receipt](../../../benchmarks/history/2026-12/component-path-options-local-qualification-2026-12-04.json).
[Platform run 47475873450](https://github.com/rollingstorms/groggy/actions/runs/47475873450)
passed all 21 required jobs / 19 wheels / 500 production-source comparisons at
the same production bytes (workflow head `52a0b6dc`).
[Verified receipt](../../../benchmarks/history/2026-12/component-path-options-ci-qualification-2026-12-04.json); publication skipped. The older 4b03b3b5 matrix passed all
21 required jobs / 19 wheels and is recorded separately.

This runtime is qualified; keep the evidence tied to its source. The owner chose
zero-based shortest_path inplace order on 2026-12-05, with cumulative weight
requested explicitly over the same chosen path and captured weights. Both Python
outputs are implemented by 4d5bffe5; see the newer closeout above.
Continue publication/frontend and property/schema/provenance work; do not restart the finished finite
option review. Wider reader/raw-history/CSR, alternate-plan, A14.1/A15 and scale
parents remain open. Inventory: **218 checked / 50 open / 268 total**, 41 release
rows and nine deferred. No new stable row; no tag or publication.

## Earlier working handoff — direct traversal, 2026-12-04

Source **4b03b3b5**, with tests at `8324f2ac` / `3bd22cb9`. `e8406397`
shares direct BFS/DFS predicates, accepted discovery trees, budgets/targets and
native scalar attachment; `28c97b15` filters component-node columns once and
validates explicit node lists. The four reproduced legacy cases are finished.
[Closeout, supported domains and remaining limits](direct-traversal-closeout-2026-12-04.md).

Local gates pass **1,765 Rust / 4,277 packaged Python / 313 examples**, strict
Clippy, serial crash recovery and all **500 source / 62 packaged-file** checks.
[Local receipt](../../../benchmarks/history/2026-12/direct-traversal-borrowed-local-qualification-2026-12-04.json).
[Final platform run 47374861179](https://github.com/rollingstorms/groggy/actions/runs/47374861179)
passed all 21 required jobs / 19 wheels / 500 production-source comparisons.
[Verified receipt](../../../benchmarks/history/2026-12/direct-traversal-borrowed-ci-qualification-2026-12-04.json);
publication skipped. Bounded direct-call timings and limits are in the closeout. Existing native
child/provisional topology remains complete. Next bounded candidates are component
edge filters / unsupported option handling and wider source/domain certification.
Fixed inventory: **218 checked / 50 open / 268 total**, 41 release rows and nine deferred.


## Earlier working handoff — captured legacy paths, 2026-12-03

Final production source **135d48c2**. `3bd84bf9` adds checked captured helpers and
compatibility regressions; `e4bc6104` retires unused private centrality skeletons;
`135d48c2` borrows captured values through shared numeric decoding.
[Contract, finished component checklist and remaining limits](legacy-path-helper-closeout-2026-12-03.md).

Final local gates pass **1,758 native / 4,271 packaged Python / 313 examples**,
strict Clippy, serial crash recovery, **500 production sources / 62 packaged
Python/stub files** and explicit source/input comparisons.
[Local receipt](../../../benchmarks/history/2026-12/legacy-path-helper-local-qualification-2026-12-03.json).
[Bounded preparation-cost receipt](../../../benchmarks/history/2026-12/legacy-path-helper-performance-2026-12-03.json)
compares convenience helpers with explicitly retained prepared BFS, with all
limitations recorded. [Platform run 47211021503](https://github.com/rollingstorms/groggy/actions/runs/47211021503)
passed all 21 required jobs / 19 wheels at the identical production source.
[Verified receipt](../../../benchmarks/history/2026-12/legacy-path-helper-ci-qualification-2026-12-04.json); publication skipped.

Next concrete slice: [direct legacy traversal options and BFS inplace values](legacy-traversal-options-review-2026-12-03.md).
Four reproduced gaps remain under existing 01.2 / 02.2 / 03.2 / 19.2 / 28.16;
no new stable row. Then continue broader public/alternate-plan boundaries under
09.4b.2 / AR7.8. Canonical child/provisional topology is complete. Custom/streaming,
A14.1/A15 and other expanded-release parents remain open. Fixed inventory is
**218 checked / 50 open / 268 total**: 41 release rows and nine deferred.


## Earlier builder handoff — 2026-12-03

Final production source **462b3ae3**; later commits change only qualification,
checklist or audit documentation. All work is pushed to `groggy-roadmap-2026-10-20`.

| Finished component this block | Implementation commits |
| --- | --- |
| Ordered typed compiled aliases, exact value domains and supported edge/legacy binary lowering; shared compiler inventory and correct named exports | `83d40293` |
| Complete isolated loop metadata, preserved zero/invalid controls and supplied plans | `fbf1579d`, `0e3f2b63` |
| Native immutable aliases in ordinary algorithm/sampler builders, including shared loop/foreach body lowering and compiled child imports | `1d1c3049`, `462b3ae3` |

Final local gates: **1,750 native / 4,271 packaged Python / 313 executable examples**,
strict Clippy, serial crash recovery, Python 3.8 syntax and **501 source / 62 packaged
file** comparisons. Native sources/Cargo inputs are unchanged after their native
qualification. [Final receipt](../../../benchmarks/history/2026-12/builder-child-alias-local-qualification-2026-12-03.json).
Bounded timings and their limitations are in the linked facade closeout.

[Final platform matrix 47170476940](https://github.com/rollingstorms/groggy/actions/runs/47170476940)
passed all **21 qualification jobs / 19 wheels / 501 source comparisons** in the
[verified receipt](../../../benchmarks/history/2026-12/builder-child-alias-ci-qualification-2026-12-03.json).
Full maintained Python/docs suites ran on Linux 3.12; other wheels ran
application/ownership checks, with a separate source rebuild. Superseded
intermediate runs were cancelled.
No package publication or release tag.

The next concrete existing task is the [legacy Rust path-helper remainder](legacy-path-liveness-review-2026-12-03.md):
captured weight reads, compressed integer decoding and checked invalid-source/error
behavior while preserving reviewed compatibility. Certified classic wrappers use
the separate checked source-aware path. Broader liveness/domain conformance and
A14.1/A15 decisions remain open. Fixed master inventory remains **218 checked /
50 open / 268 total**, with 41 expanded-release rows and nine deferred.


The original four implementation slices are complete toward expanded 0.6.0.
Three follow-ups below finish standalone durable sampler dispatch, exact-source
geometry reuse and typed automatic IR fusion. One existing policy row closes from the owner's recorded answer
and verified behavior.
The release remains unfinished and unpublished.

| Completed scope | Code / record |
| --- | --- |
| All seven retained-history producer steps share captured accepted records on memory/durable workers, including nested loops/foreach, Context heads and snapshot/index provenance. Pending membership stays separate from historical values. | `a65ccc96`; [history closeout](portable-retained-history-2026-12-02.md) |
| All 38 declared serialized instruction forms use checked lowering. Explicit edge-variable imports/exports preserve sparse edge IDs, exact typed copies and node/edge separation. Edge registers cannot enter node-shaped JIT pointers. | `064c2eaf`; [edge registers](checked-edge-registers-2026-12-02.md) |
| Retire the redundant batch arithmetic/graph interpreter and private owner cache. Keep the public executor facade; share native kernels and preserve pointer compatibility. Main facade shrinks from 1,660 to 189 lines. | `324590fc`; [consolidation](batch-executor-consolidation-2026-12-02.md) |
| Standalone atomic samplers share program construction, ordered execution, staged mutation and pre-publication output validation. Public flags/native-step specs preserve immutable capture semantics. | `28dc80e7`, `5cf26842`; [sampler closeout](atomic-standalone-sampler-2026-12-02.md) |
| Close 30.2: transient runs/intermediates by default, explicit result/provenance persistence. Naming/cache policy and an optional run-recording API remain under 30.1. | Owner A14.2; [policy closeout](pipeline-history-policy-closeout-2026-12-02.md) |

## Original four-slice qualification

The original four-slice source **5cf2684298c3bbef59b343c8109a85365a0082d1** passes:

- **1,730 native tests**, 53 ignored, including ten passing doctests. One ignored
  empty placeholder from the removed interpreter was retired; working tests remain.
- **4,021 packaged Python tests**, one skipped and 23 established warnings.
- **309 executable documentation examples**.
- Strict all-target Clippy, formatting/whitespace, Python 3.8 syntax, all 500
  production-source pins and 62 packaged Python/stub byte comparisons.

[Final local qualification](../../../benchmarks/history/2026-12/atomic-sampler-local-qualification-2026-12-02.json)
and [wheel qualification](../../../benchmarks/history/2026-12/atomic-sampler-wheel-qualification-2026-12-02.json).
[Final sampler matrix run 46987700446](https://github.com/rollingstorms/groggy/actions/runs/46987700446)
passed all 21 qualification jobs, 19 wheels and the source rebuild at this exact
code source. Its [verified receipt](../../../benchmarks/history/2026-12/atomic-sampler-ci-qualification-2026-12-02.json)
checks all 500 production sources. Maintained Python/docs suites ran on Linux 3.12;
other wheels ran application/ownership checks and the source rebuild ran isolated
smoke checks. The serial native SIGKILL checkpoint-recovery test also passed locally,
separately from the 1,730-test count. The [earlier register/consolidation run 46983823638](https://github.com/rollingstorms/groggy/actions/runs/46983823638)
passed all 21 required jobs, 19 wheels and source rebuilding at `324590fc`;
[its receipt](../../../benchmarks/history/2026-12/checked-edge-registers-ci-qualification-2026-12-02.json)
verifies 500 production sources. It does not qualify newer sampler code. Superseded
sampler run 46987485727 was cancelled and is not credited. Manual qualification
never publishes; no release tag or package was made.

The [history-capture baseline](../../../benchmarks/history/2026-12/retained-temporal-performance-2026-12-02.json)
applies to earlier source `a65ccc96`: one node with 1/100/1k/10k accepted versions,
nine samples after three warmups. At 10k versions, history preparation is 29.46 μs
and snapshot-plus-count-index execution is 4.21 ms. No historical speedup,
allocation/RSS, production latency or broad-scale guarantee follows from this
baseline. No new speed claim is made for register support or code retirement.

## Fixed checklist and next priorities

**218 checked / 50 open / 268 total**, with **41 expanded-release rows and nine
deferred**. Only policy row 30.2 changes status. The four implementation slices
finish concrete components of overlapping parents; no stable row is added.

1. Remaining public facade/IR and alternate execution metadata/lowering, including
   preserved native typed result contracts. Direct standalone sampler durable
   dispatch is now complete in the follow-up below.
2. Remaining liveness/historical-reference and domain conformance. Native
   fixed-child/provisional topology adaptation is complete in the follow-ups below.
3. Expanded-release domain/reference/scale certification, provenance and the
   concurrency/service requirements already listed in the checklist.

A14.1 naming/cache and A15 production workload/budget choices remain owner questions.
Ordinary compute is transient under settled A14.2; that decision is no longer an
open question. Custom/streaming effects keep their explicit unsupported boundaries.

## Standalone durable sampler follow-up

[The direct route is complete](standalone-durable-sampler-2026-12-02.md) at
`50d70cc6`, using the shared detached executor and journal coordinator. Qualification:
1,736 Rust / 4,041 packaged Python tests / 310 examples, strict Clippy, exact source
and wheel comparisons, plus a separately passing serial checkpoint crash test.
The linked closeout records CI qualification and the remaining parent scope.

## Detached child geometry follow-up

[Exact-source geometry reuse](durable-topology-cache-2026-12-02.md) closes another
finite component at `f3f338b5`: weak cache keys, root/capture/revision invalidation,
complete dirty-target tracking and fresh immutable properties. Local gates pass
1,740 Rust / 4,041 Python tests / 310 examples plus serial crash recovery. Matched
allocation and public-call controls are recorded with source/artifact pins.
The [verified platform receipt](../../../benchmarks/history/2026-12/durable-topology-cache-ci-qualification-2026-12-02.json)
confirms all 21 qualification jobs, 19 wheels, source rebuilding and all 500
production-source comparisons. Maintained Python/docs suites ran on Linux 3.12;
other wheels ran application/ownership checks, and source rebuilding ran smoke
checks. Publication was skipped.
Child topology selection/rollback policy is now owner-approved; implementation
remains guarded. No stable checklist row is added or broad parent closed.

Next implementation: [child topology execution plan](child-topology-execution-plan-2026-12-02.md),
using the owner-approved membership/rollback rules. Current guards stay intact
until frame authority, provisional references and output validation move together.

## Typed automatic IR fusion follow-up

[Conservative typed fusion](typed-batch-fusion-2026-12-02.md) fixes a reproduced
large-integer rounding bug and prevents unsafe shape/type substitution or removal
of products used by later in-place updates. Code `b895b4c7` passes 1,740 Rust /
4,071 packaged Python tests / 310 examples, strict Clippy, all source/artifact
checks and serial crash recovery. Explicit fused APIs stay available. Matched
public-call controls record the cost of preserving ordinary runtime-typed kernels.
Platform run 47032880894 passed all 21 qualification jobs, 19 wheels and source
rebuilding; [verified receipt](../../../benchmarks/history/2026-12/typed-batch-fusion-ci-qualification-2026-12-03.json).
Maintained Python/docs suites ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran smoke checks. Publication was skipped. This finishes
another component of the existing
frontend/execution parents; no stable row is added or broad parent closed.

## Subsequent working-child implementation — 2026-12-03

[The approved child contract is implemented for native creation and accepted edits](working-child-topology-2026-12-03.md).
Working authority, original required-input validation, nested range attribution,
immutable outputs, cascade rescue and failure/recovery now share the executor on
memory/durable routes. Local gates pass at `382b7b74`: 1,743 Rust / 4,105 Python /
311 examples, strict Clippy, source/artifact checks and serial crash recovery.
The working-child matrix passed all 21 jobs, 19 wheels and source rebuilding at
that source ([receipt](../../../benchmarks/history/2026-12/working-child-topology-ci-qualification-2026-12-03.json));
full Python/docs ran on Linux 3.12, other wheels ran application/ownership checks.
Provisional removal/revision, unported/frontend
execution, broader certification/provenance/concurrency and changing-topology
geometry cost remain in their existing rows; no stable row is added.

[Append-only geometry follow-up](append-geometry-2026-12-03.md) is locally qualified
at `d90d4b9e`: 1,745 Rust / 4,105 Python / 311 examples, strict Clippy, all
source/artifact checks and serial recovery. Matched creation-only memory control
at 1,000 children improves 87.97 → 8.78 ms; destructive/source/root changes retain
full rebuilding. Its matrix 47099599593 passed all 21 qualification jobs, 19 wheels
and source rebuilding ([receipt](../../../benchmarks/history/2026-12/append-geometry-ci-qualification-2026-12-03.json));
full Python/docs ran on Linux 3.12, with application/ownership checks on other wheels. No stable checklist row is added or broad parent closed.

## Selected provisional removal — 2026-12-03

The [next finite component](provisional-removal-2026-12-03.md) implements authorized
root/child removal of newly allocated entities and fixes same-publication lifetime
ordering. Canonical assignments to removed entities, new edges with removed
endpoints, provisional-edge revision and unported execution remain guarded.
Accepted-root cascade-clock authority stays compatible. Local qualification passes
at `16fa23c0`: 1,746 Rust / 4,123 packaged Python tests / 311 examples, strict Clippy,
source/artifact checks and serial recovery. Platform run 47129234786 passed all
21 qualification jobs, 19 wheels and source rebuilding ([receipt](../../../benchmarks/history/2026-12/provisional-removal-ci-qualification-2026-12-03.json));
full Python/docs ran on Linux 3.12, other wheels ran application/ownership checks.
The fixed 218 checked / 50 open inventory is unchanged.

## Native topology adaptation completed; endpoint lookup follow-up

[New-edge revisions](provisional-edge-revisions-2026-12-03.md) complete creation,
selected accepted/new-entity removal and endpoint revision under canonical batch
domains. Source a38e8848 passed 21 qualification jobs / 19 wheels / source rebuilding.
The six existing child-topology implementation steps are checked. No broader
frontend/custom/streaming or production requirement is closed.

[Lookup follow-up](endpoint-payload-lookups-2026-12-03.md) at 3ca53eae preserves
independent endpoint events with compact ID-keyed maps. All local gates pass:
1,748 Rust / 4,145 packaged Python / 311 examples, strict Clippy, source/artifact
checks and serial recovery. Its [verified matrix](../../../benchmarks/history/2026-12/endpoint-payload-ci-qualification-2026-12-03.json)
passes all 21 qualification jobs, 19 wheels and source rebuilding; publication was
skipped. Full Python/docs ran on Linux 3.12, other wheels ran application/ownership
checks, and source rebuilding ran smoke checks. Repeated matched controls and
additional retention cost are recorded explicitly. Inventory remains 218 / 50.

## Ordered typed frontend follow-up — 2026-12-03

[Typed bindings and faithful loop metadata](ordered-typed-loop-bindings-2026-12-03.md)
finish reproduced alias/order/domain and control-serialization components of the
first priority. Both builder modes now share supported edge/binary kernels.
Qualified source 0e3f2b63 passes 1,750 Rust / 4,215 packaged Python / 312 examples,
strict Clippy, source/artifact checks and serial recovery. Matched public-call
controls retain every sample and cost boundary. Platform qualification is recorded
separately. Broader public/alternate-plan semantics, custom/streaming effects,
liveness/domain certification and A14/A15 decisions remain in existing parents.
No stable row is added or broad parent closed; inventory remains 218 / 50.

## Ordinary facade alias follow-up — 2026-12-03

[Ordinary builder aliases](ordinary-builder-aliases-2026-12-03.md) now use native
immutable capture semantics in algorithm/sampler encoders. This fixes another
reproduced first-priority gap; actual names also work in compiled imports.
Source 1d1c3049 passes 4,263 packaged Python / 313 examples and exact source/artifact
checks. All 439 Rust files/Cargo inputs match the 1,750-test native qualification.
Bounded readonly alias costs and existing optimizer guard are explicit. Broader
public/alternate-plan, custom/streaming, liveness/domain and A14/A15 requirements
remain in existing parents. Inventory remains 218 / 50; no new stable row.

The child-body follow-up at **462b3ae3** also shares loop/foreach alias lowering,
retires the obsolete no-op branch and passes **4,271 Python / 313 examples**.
Native sources and their 1,750-test qualification are unchanged. Final combined
artifact/source receipts and readonly controls are linked in the facade closeout.
Intermediate matrices were cancelled as superseded; final CI follows separately.

## Liveness source-review continuation

[Bounded pool/legacy-path review](legacy-path-liveness-review-2026-12-03.md) records
four production direct-pool uses and reproduces current-owner weight reads plus
invalid-source fallback behavior in the public legacy Rust convenience helpers.
Certified classic wrappers use the checked source-aware path instead. This is
concrete work in existing 02.2 / 03.2, not a new stable row or blanket algorithm
regression. Its source-pinned probe earns no extra suite/test-count credit.
Final combined-source matrix: [47170476940](https://github.com/rollingstorms/groggy/actions/runs/47170476940),
in progress; no package publication.

## Next-row preparation after 07.4 — 2026-12-08

07.3 has a [finite current-type and pooled-reference inventory](property-types-exit-2026-12-08.md).
New direct native revision tests cover off-owner preparation, source-owner drop,
independent ID scopes, typed old/new frozen revisions, full archive, explicit
retain-group journal records, duplicate-revision no-op, backup and compaction.
A reproduced f32-to-integer saturation defect is repaired by sharing the existing
checked f64 conversion. Final-source qualification is recorded in that exit note.
The row remains open until the explicit additional-width answer and its chosen
scope are complete; no numeric types are silently retired.

For queued 08.3, `tests/test_schema_migration_workflow.py` now includes an atomic
node-label / relationship-type / property rename workflow with rejected mixed
input, old immutable reads, journal replay and full backup. The documented
ontology mechanism is explicit compatible policy/data stages; schema selectors
remain flexible outside declared rules. A07.1 global-versus-branch policy is an
explicit pending owner question. Broader legacy/manual enforcement still needs
its finite supported-entry-point review before that row can close. This evidence
does not close 08.3 or begin another general audit.
