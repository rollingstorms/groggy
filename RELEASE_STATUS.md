# Groggy 0.6.0 release qualification

## Ready for human review — 2026-12-18

Steps **1–3 are complete**: both documentation drafts are resolved, the finite
0.6.0 release review is recorded, and the identified metadata/documentation
contradictions are corrected. No known blocker remains in the reviewed supported
paths. [Human-review packet](notes/planning/release-060-human-review-2026-12-18.md).

Fresh packaging candidate **c95e3a97dd078c6c362009625b180c82289be33c** passes **1,972 native / 53 ignored**,
**5,463 packaged Python / one skip / 347 API examples**, alternate-entry **36**,
and **all 21 required jobs / 19 wheels plus source rebuild**. All 510 production
files remain byte-identical to d6959170; docs URL/extras/classifier changes are
covered by fresh artifact checks. [Artifact/platform receipt](notes/benchmarks/release-human-review-ci-qualification-2026-12-18.json),
[local/source/review evidence](notes/benchmarks/release-human-review-local-qualification-2026-12-18.json).

Current atlas: **40 cells pass**. Serial checkpoint/merge/tracked-restore recovery:
**three parent cases pass**. Site: **300 Markdown pages / 229 API contracts**,
strict build and nine link/navigation cases pass. The supplied Linux 0.5.2 bundle
smoke script/receipt are preserved; hash provenance and the narrower local v2
fixture check are separate from general legacy JSON/meta/history guarantees.

Inventory remains **228 checked / 40 open / 268 stable rows**, allocation
**22 / 6 / 1 / 11**. Earlier source/manifest-specific receipts remain historical.
**Stopped before merge, tag, site deployment, package upload or publication.**
Human review is next; final publication must build the reviewed merged/tagged head.

## Shared archive dependency collection — 2026-12-18

Runtime **d69591703bf73a1a6c7646327b6d99b2fe439fd4** completes shared dependency-document collection across
sorted archive roots, after the preceding source-identity buffer fix. Each unique
source document is constructed once, preserving dependency/first-occurrence
order and full restore validation. Public APIs, formats and retention policy are
unchanged. [Implementation, matched observations and limits](notes/planning/shared-source-walk-2026-12-18.md).

**1,972 native / 53 ignored on exact-source Linux CI; 5,463 packaged Python /
one skip / 347 examples; all 21 required platform jobs / 19 wheels.** Local Mac
passes 795 core, 26 cases across seven relevant suites, eleven docs, serial
recovery, formatting and old/new reader controls. Strict all-target Clippy passes
in exact-source CI; its cancelled duplicate local run is excluded. Alternate
packaging passes 36 cases; both packages match 63 Python files. Downloaded source
matches 510 production files. Full Mac integration coverage is not claimed.
Three existing FFI warnings remain. [Source receipt](notes/benchmarks/shared-source-walk-local-qualification-2026-12-18.json),
[platform receipt](notes/benchmarks/shared-source-walk-ci-qualification-2026-12-18.json).

The unchanged nested fixture passes 24 fresh paired processes at depths
8/32/128/512. Timings and whole-process RSS retain all outcomes/ranges and host
bounds; no arbitrary-depth, general budget or out-of-core claim. Full snapshot,
property and archive buffers and wider workload scope remain in existing parents.
All four finite supported-path gates are qualified. **228 checked / 40 open /
268 stable rows**, allocation **22 / 6 / 1 / 11**, remains unchanged. No new gate,
master row or deferral. Candidate unpublished; no tag/package upload/publication.
Earlier blocks retain their source-specific evidence.

## Qualified streamed-identity baseline, 2026-12-18

Runtime **ba425a266d730194bd4cc5a92dee2fd7a50db885** removes the whole-group
legacy JSON tree and byte buffer from frozen-source identity hashing. One shared
field constructor serves typed archives and a per-property legacy identity
serializer writing through a fixed 8 KB buffer. Exact content-ID bytes and
old/new archive/journal reader compatibility remain intact; public API, FFI,
Python, format versions and retention policy are unchanged.
[Implementation, all measurements and limits](notes/planning/source-identity-streaming-2026-12-18.md).

Exact-source Linux CI passes **1,971 native / 53 ignored**, including eleven
doctests. Local Mac passes **794 core / six ignored**, 26 cases across seven
relevant suites, eleven docs, serial checkpoint recovery, strict all-target
Clippy/fmt and preserved reader controls. Packaged verification passes **5,463
Python / one skip / 347 examples**; alternate packaging passes 36 cases and both
packages match all 63 Python source files. A full Mac integration sweep is not
claimed. Three existing FFI warnings remain.
[Source receipt](notes/benchmarks/source-identity-streaming-local-qualification-2026-12-18.json).
**All 21 required platform jobs / 19 wheels and source rebuild pass.** Downloaded
source matches all 510 production files and four independent legacy fixture files.
One Linux 3.9 Python-setup stall required a single-job retry; it passes, preserving
the other successful results. Full Python/examples run on Linux 3.12, other wheels
run bounded workflow/ownership checks. Publish is skipped.
[Platform receipt](notes/benchmarks/source-identity-streaming-ci-qualification-2026-12-18.json).

Two alternating 12-process comparisons retain all source/binary/host metadata.
At 10k source nodes/equal edges, requested save/reopen peaks fall **818.3/651.6 →
662.1/495.4 MB**; retained recovered-owner bytes are unchanged. Small scalar call
ranges overlap. The current six-case corpus passes 24 processes, nested chains
pass nine processes at depths 8/32/128, and three frozen-source journal processes
verify every retained row/reference after recovery. These are workload-scoped
measurements, not universal budgets. Owned snapshot/property/archive buffers and
broader nested/mixed workload scope remain in their existing rows.

The identity-buffer component is complete; broader parents remain open.
**228 checked / 40 open / 268 stable rows**, allocation **22 / 6 / 1 / 11**,
remains unchanged. No added gate, feature deferral or master row. The candidate
is unpublished; no tag, package upload or release publication. Earlier blocks
retain their source-specific evidence.

## Qualified frozen-source payload baseline — 2026-12-18

Runtime **b6742b0fdfb63bb87732732af4a229064bc35523** completes the six-case retained workload corpus and typed
frozen-source document component. Pool, history and source payloads now share
portable capture/restoration; legacy identity encoding preserves content IDs.
Old/new archive and journal readers interoperate, with checked-in old fixtures,
full value/source validation and unchanged public APIs/storage versions.
[Implementation, measurements and limits](notes/planning/frozen-source-typed-values-2026-12-18.md).

**1,970 native / 53 ignored on exact-source standard Linux CI; 5,463 packaged
Python / one skip / 347 examples; 21 required jobs / 19 wheels.** Local Mac passes
793 core, 26 cases across seven relevant integration suites, 11 docs, serial
checkpoint recovery, strict all-target Clippy/fmt and preserved old-reader controls.
A full Mac integration sweep is not claimed. Alternate packaging passes 36 cases;
both packages match 63 Python source files; downloaded sdist matches 510 production
files. Three existing FFI warnings remain. [Source receipt](notes/benchmarks/frozen-source-typed-values-local-qualification-2026-12-18.json),
[platform receipt](notes/benchmarks/frozen-source-typed-values-ci-qualification-2026-12-18.json).

The shared-source matched fixture reduces requested save/recovery peaks about
40%/48%, with unchanged recovered live requested bytes. All 48 corpus observations,
12 alternating group controls and 12 corrected one-node scalar controls retain
source/binary/host bounds. Small-call medians are modestly higher with overlapping
ranges; all observations and the corrected measurement-harness error are recorded.
Identity hashing still uses a legacy JSON document per group; full frame/document
buffers remain. There is no universal speed/RSS budget or out-of-core claim.

All four finite 0.6.0 gates remain qualified within their stated inventory.
**228 checked / 40 open / 268 stable rows**, allocation **22 / 6 / 1 / 11**,
remain unchanged. Broader storage/scale/architecture parents remain open. No added
release gate or feature deferral. The candidate remains unpublished; no tag,
package upload or release publication. Later reporting/docs commits preserve the
qualified production bytes. Earlier blocks retain their historical evidence.

### Supplemental current journal baseline

[Existing durable program/checkpoint/request-receipt fixtures](notes/planning/journal-workflow-baselines-2026-12-18.md)
pass repeated local measurements on the same b6742b0f production source: six fresh
native processes, twelve public batch cases, thirty exact retries and three
1k-node frozen vector/text source journal processes. This adds
baseline evidence within existing storage/scale work, without an engine/manifest
change, new budget, additional release gate or broader row closure.

## Qualified pool/history payload baseline — 2026-12-17

Runtime **bf8cff6a2c327d850a55b2525755e83785613eba** completes typed portable
pool/history documents through the shared value codec. Complete intermediate
JSON trees are removed from those payloads; frozen group identity encoding and
all semantic/prepublication validation remain. Public APIs and archive versions
are unchanged. [Implementation, old-reader compatibility and all measured outcomes](notes/planning/archive-typed-values-2026-12-17.md).

**1,967 native / 53 ignored on standard exact-source Linux CI; 5,463 packaged
Python / one skip / 347 examples; 21 required platform jobs / 19 wheels.** Local Mac
passes 793 core, 33 targeted storage cases, two codec and two new integration cases,
old/new reader controls, eleven Rust docs, serial recovery and strict Clippy/fmt.
The full native integration suite is CI evidence; a full Mac sweep is not claimed.
Alternate packaging passes 36 cases; packaged Python matches 63 files and source
sdist matches 510 production files. Three existing FFI warnings remain.
[Source-qualified receipt](notes/benchmarks/archive-typed-values-local-qualification-2026-12-17.json),
[platform receipt](notes/benchmarks/archive-typed-values-ci-qualification-2026-12-17.json).

The unchanged paired 100k workflow shows requested absolute peak reductions of
35.2% during save and 53.3% during recovery. Plain process RSS medians fall from
867,532,800 to 595,001,344 bytes. All 32 small-scale observations plus six million-
node/equal-edge plain runs and two allocation diagnostics retain source/host and
workload bounds. See the report for larger-scale outcomes and limits; these are
not universal production budgets or a promise to eliminate archive buffering.
A small short-text capacity trade-off adds about 8 MB of requested live storage
after million-scale recovery; its reproduction and existing follow-up are linked
in the report. No additional release gate or master row is introduced.

All four finite 0.6.0 gates remain qualified within the existing inventory. Stable
**228 checked / 40 open / 268 rows**, allocation **22 / 6 / 1 / 11**, remains intact.
This completes the typed-payload component under 10.4 / 32.2 / AR6 / AR7, not those
broad parents. No new feature deferral or master row. The candidate remains
unreleased; publication is separate. Later reporting/docs commits preserve these
production bytes. Earlier blocks retain their own source-specific evidence.

## Qualified allocation-cleanup baseline — 2026-12-17

Runtime **8f971e9844907fb3be6054a05a82df1e23d7067e** completes two bounded
archive-validation copy removals and is freshly qualified for the same four
implemented-core release gates. No API/format/retention policy changes.
[Changes, evidence and limits](notes/planning/archive-validation-memory-2026-12-17.md).

**1,963 native / 53 ignored on standard exact-source Linux CI; 5,463 packaged
Python / one skip / 347 examples; 21 required CI jobs / 19 wheels.** Local Mac
additionally passes 791 core units, focused archive/integrity/persistence,
eleven Rust docs, serial recovery and strict Clippy/fmt. Its interrupted full
integration sweep is not counted as a completed full Mac suite. Alternate local
packaging passes 36 workflow/ownership checks; packaged Python matches 63 files and
the downloaded source distribution matches 510 production files.
[Machine-readable qualification](notes/benchmarks/archive-validation-memory-local-qualification-2026-12-17.json),
[platform qualification](notes/benchmarks/archive-validation-memory-ci-qualification-2026-12-17.json).

At 100k, each save/recovery avoids 236,372 allocation calls / about 42.6 MB allocation
volume. Save requested peak falls only about 1.3%; recovery peak is unchanged and
process RSS is mixed. The unchanged million-node/equal-edge workflow has six additional
plain observations and two allocation diagnostics. Its requested peaks are
unchanged, and the plain RSS median is higher after the change; all outcomes and
memory/time/VM bounds are retained. The earlier baseline's
consumed-plan explanation is corrected without replacing measured samples.

The inventory remains **228 checked / 40 open / 268 stable rows**, allocation
**22 / 6 / 1 / 11**. This completes the disposable-copy component, not broader
10.4 / 32.2 / AR6. All four finite 0.6.0 gates remain qualified within their
recorded contracts, platform and workload bounds. Three preexisting FFI warnings
remain. Final review/publication is separate; **no release is published**.
Later documentation-only commits retain these production bytes; new runtime
changes require fresh qualification. Earlier blocks are source-specific history.

## Qualified baseline — 2026-12-16

The [owner-approved split](notes/planning/release-split-2026-12-15.md) governs:
0.6.0 qualifies the implemented core through four finite supported-path gates;
0.6.1 carries compatible hardening, wider coverage and internal/performance work.
The full original vision remains on the roadmap. **228 checked / 40 open / 268
stable rows**, allocation **22 shared gates/follow-up / six primary 0.6.1 / one
later feature / 11 previous deferrals**. No broad row is closed by allocation.
Earlier dated blocks and their pending/count markers are historical.

The four finite gates are qualified for the supported source below:

| 0.6.0 gate | Status | Evidence |
| --- | --- | --- |
| Supported reads | Passed within the finite inventory | [Read exit](notes/planning/release-read-inventory-2026-12-16.md) |
| Mutation/execution/ownership | Passed within supported route contracts | [Mutation exit](notes/planning/release-mutation-inventory-2026-12-16.md) |
| Storage/application baseline | Passed within recorded formats, platforms and workload | [Storage exit and measurements](notes/planning/release-storage-inventory-2026-12-16.md) |
| Documentation/artifacts | Source-qualified local and platform gates pass; current contracts/scope reconciled | [Runbook](docs/api/release-qualification.md), [qualification](notes/planning/entity-conversion-reads-2026-12-16.md) |

**1,962 native / 5,463 packaged Python / 347 examples; 21 required CI jobs /
19 wheels.** Alternate local packaging also passes its 36 workflow/ownership
cases. A fresh source distribution matches all 510 production files. Current
1k/10k/100k workflow measurements retain 15 independent observations and their
payload/history/memory bounds. Three existing FFI warnings remain.

This is a qualified implemented-core candidate for final release review, not a
published release or completion of the 40 broad original-vision rows. Later
documentation-only commits retain identical production bytes; CI ran exact
runtime dc5447d5, not those later document commits. A new supported-path defect
still blocks release; new runtime changes require fresh qualification.

Current native conversion source is **dc5447d56ddadce12c1af858a6a294ca2eb2da2e**.
It fixes captured edge conversion, directed parallel lookup and ordinary node
retained-group expansion while consolidating compatibility logic. It follows the
qualified selected/composite reader repairs. The shared application workflow now
holds query/index/table/path/matrix readers through mixed topology changes,
tracked restoration and archive/journal close/reopen.
[Conversion closeout](notes/planning/entity-conversion-reads-2026-12-16.md).

Publishing remains separate. No tag, package upload or release publication has
been performed by this qualification work.


## Ordinary mutation repairs qualified — 2026-12-09

Native active imports now publish by default, with an explicit manual loader.
Node/edge accessor column assignments now use one native bulk operation at every
size, preventing scalar-loop prefix publication. Existing ID order, manual pending
work, typed values and immutable reads are preserved. [Slice and finite next exit](notes/planning/ordinary-mutation-slice-2026-12-09.md).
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
[finite exit](notes/planning/evidence-lifecycle-exit-2026-12-09.md). Existing native bulk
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
explicit purge/open-reader lifetimes have a [finite exit](notes/planning/atomic-evidence-exit-2026-12-09.md).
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
content hash alone does not supply continuing identity. See [latest component](notes/planning/meta-creation-properties-2026-12-08.md).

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
See [component exit](notes/planning/register-plan-convergence-2026-12-08.md). Fresh final-source platform qualification remains a
release gate. No publication.

**221 checked / 47 open; 36 release-scope / 11 deferred.** 08.3, 07.3 and 07.4
remain closed. Next concrete existing-row work: repeatable public IR planning;
false in-place binding cycles remain a separate named dependency-resolution issue.
No new master row is added and no wider execution parent is closed.

## Schema evolution milestone closed — 2026-12-08

**08.3 is complete within the accepted 0.6.0 contract.** Global durable policy,
explicit in-memory session/call policies and atomic compatible migration stages
have a [finite enforcement exit](notes/planning/schema-evolution-exit-2026-12-08.md). Branch-specific policies remain deferred.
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
See [owner decisions](notes/planning/release-scope-decisions-2026-12-08.md) and [07.3 exit](notes/planning/property-types-exit-2026-12-08.md).
Earlier counts and pending markers below are historical, superseded here.

## Existing property types qualified; contract choices pending — 2026-12-08

Follow-up **`9247a7aa`** (conversion implementation `ed6fef80`) passes **1,844
native / 5,164 packaged Python / 334 examples**, strict Clippy, formatting and serial
crash recovery. **505 production sources / 63 packaged files** match the receipts.
[07.3 finite exit inventory](notes/planning/property-types-exit-2026-12-08.md) records exact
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
[Finite exit review](notes/planning/value-change-semantics-exit-2026-12-08.md) records all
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

## Active milestone target — 2026-12-08

Closed: **07.4 (value-change semantics)**. Next: **07.3 (property types)** and
**08.3 (schema evolution)** under the
[finite closure plan](notes/planning/priority-execution-block-2026-12-02.md#active-milestone-closure-plan--2026-12-08).
Component repairs and major-row closures are reported separately. Inventory is
now **219 checked / 49 open** after the 07.4 exit above; the expanded release scope
remains intact.

## Checked visualization priority slice — 2026-12-08

[Completed component](notes/planning/checked-visualization-readers-2026-12-08.md) at **4ad56edd**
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

[Completed reader consolidation](notes/planning/checked-graph-export-2026-12-07.md) at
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

Completed [checked raw CSR readers](notes/planning/raw-csr-readers-2026-12-07.md)
and [temporal reader coordinate repairs](notes/planning/temporal-reader-coordinates-2026-12-07.md).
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

Completed [grouped values and effective strategy](notes/planning/builder-groups-strategy-closeout-2026-12-07.md),
[timed bulk setters and faithful graph effects](notes/planning/builder-timed-setters-2026-12-07.md),
and [literal precision / ordinary loop export fixes](notes/planning/builder-literal-fidelity-2026-12-07.md).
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
[the decision](notes/planning/builder-compiled-contract-2026-12-07.md). Broader parent
scope remains open. Unreleased.

## Builder graph values and convergence — 2026-12-07

[Two completed frontend components](notes/planning/builder-values-convergence-closeout-2026-12-07.md)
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


Updated 2026-12-07. **Expanded 0.6.0 scope in progress; earlier candidate qualified. Unreleased.**

## Expanded release target — 2026-11-15

The owner now targets all remaining hierarchical groups except group 8:
**41 unchecked rows in scope; nine retrieval/integration rows deferred**.
This includes provenance and multi-user/concurrency work. The expanded target
remains unfinished. See [scope and next chunk](notes/planning/release-060-expanded-scope-2026-11-15.md).

## Builder topology and explicit results — 2026-12-06

[Five completed components](notes/planning/builder-topology-closeout-2026-12-06.md) finish
numeric mask union, neighbor-ID lists, component labels, multi-source mask paths
and explicit message-result selection/imported stages. Four of the nine prior
facade boundaries are complete; five remain. Final source **3baaa08e** passes
**1,797 Rust / 4,764 packaged Python / 322 examples**, strict Clippy, serial
recovery and **502 source / 62 packaged-file** checks. Matched controls retain
initial marker overhead and the direct-retention follow-up separately. [Platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47660689753)
passes all **21 required jobs / 19 wheels**, with extracted-source rebuilding and
502 production-source comparisons; publication was skipped. Inventory remains **218 checked /
50 open**; broader parents stay open and the package remains unreleased.

## Public edge builder facade — 2026-12-05

[Completed component](notes/planning/public-builder-edge-facade-2026-12-05.md)
connects G.edges/init_edges and attr.save_edge to the existing native engine.
Source f1b1c132 passes **4,543 Python / 317 examples**, exact source/wheel checks,
and qualified unchanged native/FFI gate reuse. Its [final-source platform run](https://github.com/rollingstorms/groggy/actions/runs/47598265646) passes all 21 required jobs / 19 wheels.
The preceding stage/insertion source passes all 21 jobs / 19 wheels in run
47595634335. **218 checked / 50 open**; expanded release scope remains unfinished.

## Stage identity and shared edge insertion — 2026-12-05

[Completed bounded components](notes/planning/stage-identity-edge-insertion-2026-12-05.md)
implement A14.1 generated stage IDs/optional labels, preserve nested/lowered
identities, copy IR clone payloads, and share prepared/manual edge storage.
Source 1287f12b passes **1,787 Rust / 4,433 Python / 316 examples**, strict Clippy,
serial recovery and exact source/wheel checks. Platform run 47595634335 passes all 21 jobs / 19 wheels.
Preceding c8b9b434 timing controls retain measured plan-building overhead and mixed bulk costs;
no general speed or production guarantee. **218 checked / 50 open**; unreleased.

## Shared ordinary creation batches — 2026-12-05

[Completed finite consolidation](notes/planning/manual-creation-closeout-2026-12-05.md)
shares row lowering, prepared manual execution and default-clock preparation.
Source `1765e7f8` passes **1,785 Rust / 4,405 packaged Python / 315 examples**,
strict Clippy, crash recovery and **500 source / 62 packaged-file** checks.
[Local receipt](notes/benchmarks/manual-creation-local-qualification-2026-12-05.json).
Initial/final bounded timings are retained; final ratios span 0.90–1.15x.
[Final-source platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47527530459) passes all 21 required jobs /
19 wheels / 500 production-source comparisons.
[Verified receipt](notes/benchmarks/manual-creation-ci-qualification-2026-12-05.json); publication skipped. Expanded scope remains
**218 checked / 50 open**; no tag or publication.

## Path output and scalar builder compatibility — 2026-12-05

[Completed implementation and evidence](notes/planning/path-output-scalar-closeout-2026-12-05.md).
Source `72e28be5` supports path-order and explicit cumulative-weight bulk output,
and native scalar arithmetic independent of Python optimization settings.
Combined gates pass **1,783 Rust / 4,399 packaged Python / 314 examples**, strict
Clippy, crash recovery and **500 source / 62 packaged-file** comparisons.
[Local receipt](notes/benchmarks/scalar-arithmetic-local-qualification-2026-12-05.json).
[Final platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47523763474) passes all 21 required jobs / 19 wheels /
500 production-source comparisons. [Verified receipt](notes/benchmarks/scalar-arithmetic-ci-qualification-2026-12-05.json).
Publication skipped. Expanded scope remains
**218 checked / 50 open**; no tag or package publication.

## Current component/path option compatibility — 2026-12-04

[Completed slice](notes/planning/component-path-options-closeout-2026-12-04.md)
shares complete weak component labels/predicates/indexing, honors hop bounds,
uses iterative edge-limited path enumeration and validates Python reader inputs.
Python exposes traversal budgets/targets and path bounds. Final production
source **33f87541** passes **1,778 Rust / 4,299 Python / 313 examples**, strict
Clippy, serial recovery and **500 source / 62 packaged-file** comparisons.
[Local receipt](notes/benchmarks/component-path-options-local-qualification-2026-12-04.json).
[Platform run 47475873450](https://github.com/rollingstorms/groggy/actions/runs/47475873450)
passed all 21 required jobs / 19 wheels / 500 production-source comparisons at
workflow head `52a0b6dc`, with identical production bytes.
[Verified receipt](notes/benchmarks/component-path-options-ci-qualification-2026-12-04.json). Initial component cost increases and
final bounded controls remain recorded; no universal speed or scale claim.
The Python path output decision is implemented in the newer slice above. Expanded scope is
unfinished: **218 checked / 50 open**. No tag or package publication.

## Current direct traversal compatibility — 2026-12-04

[Closeout](notes/planning/direct-traversal-closeout-2026-12-04.md) completes direct
BFS/DFS node/edge predicates, accepted discovery trees, budgets/targets and correct
Python inplace scalar attachment. Component-node filters share one bulk pass.
Source **4b03b3b5** passes **1,765 Rust / 4,277 packaged Python / 313 examples**,
strict Clippy, serial recovery and **500 source / 62 packaged-file** comparisons.
[Local receipt](notes/benchmarks/direct-traversal-borrowed-local-qualification-2026-12-04.json).
[Final platform run 47374861179](https://github.com/rollingstorms/groggy/actions/runs/47374861179)
passed all 21 required jobs / 19 wheels / 500 production-source comparisons.
[Verified receipt](notes/benchmarks/direct-traversal-borrowed-ci-qualification-2026-12-04.json).
Bounded direct-call timings and their
limits are in the closeout. No publication;
expanded release remains unfinished, with **218 checked / 50 open**.

## Current captured legacy path helpers — 2026-12-03

[Closeout](notes/planning/legacy-path-helper-closeout-2026-12-03.md) brings three
public Rust Subgraph helpers onto captured checked authorities while preserving
compatibility signatures. Compact weights, explicit fallible APIs and source/error
regressions are complete; unused private traversal skeletons are retired.
Source **135d48c2** passes **1,758 Rust / 4,271 packaged Python / 313 examples**,
strict Clippy, serial crash recovery and **500 source / 62 packaged-file** checks.
[Local receipt](notes/benchmarks/legacy-path-helper-local-qualification-2026-12-03.json).
[Bounded preparation costs](notes/benchmarks/legacy-path-helper-performance-2026-12-03.json)
are explicit; retaining AlgorithmRead avoids repeated preparation/output work.
[Final platform run 47211021503](https://github.com/rollingstorms/groggy/actions/runs/47211021503)
passed all 21 jobs / 19 wheels / 500 production-source comparisons; publication skipped.
Expanded scope remains unfinished; fixed inventory stays **218 checked / 50 open**.

## Current ordinary public-builder aliases — 2026-12-03

[Facade closeout](notes/planning/ordinary-builder-aliases-2026-12-03.md) makes
algorithm/sampler aliases actual native immutable bindings, preserving saved
values across source mutation and their names for compiled imports. Ordered IR
fallback retains semantics; malformed aliases reject. Loop and foreach share the same ordered encoder. At **462b3ae3**, packaged
gates pass **4,271 Python tests / 313 examples** and all source/artifact checks.
All 439 Rust sources and Cargo inputs match qualified 0e3f2b63: **1,750 native
tests**, strict Clippy and serial crash recovery apply unchanged. [Local receipt](notes/benchmarks/builder-child-alias-local-qualification-2026-12-03.json).
[Final combined-source platform run 47170476940](https://github.com/rollingstorms/groggy/actions/runs/47170476940)
passed all **21 qualification jobs / 19 wheels / 501 source comparisons**.
[Verified CI receipt](notes/benchmarks/builder-child-alias-ci-qualification-2026-12-03.json).
Full maintained Python/docs suites ran on Linux 3.12; other wheels ran
application/ownership checks, with a separate source rebuild. Publication was skipped.
Intermediate matrices were cancelled as superseded. Bounded readonly alias
controls show the cost of real binding versus name substitution; no broad
performance guarantee. Fixed inventory remains **218 checked / 50 open**.
Unreleased; no package publication.

## Current typed frontend and loop metadata — 2026-12-03

[Ordered typed loop bindings](notes/planning/ordered-typed-loop-bindings-2026-12-03.md)
repair alias corruption, preserve native scalar/node/edge/opaque values and complete
supported edge/legacy binary lowering. Loop exports and IR metadata retain the
actual program, including zero iterations and explicitly invalid supplied plans.
At **0e3f2b63**, local gates pass **1,750 Rust / 4,215 packaged Python tests / 312
examples**, strict Clippy, all 501 source/62 packaged-file comparisons and serial
crash recovery. [Local receipt](notes/benchmarks/ordered-bindings-local-qualification-2026-12-03.json).
Final platform qualification is recorded separately. Superseded manual run
47166159223 was cancelled for capability-publication regeneration and is not
credited. Matched connected-call medians at 1k/10k nodes: 3.38→3.26 / 34.07→37.39 ms,
with overlapping samples and no broad performance guarantee. Fixed checklist
remains **218 checked / 50 open**. Unreleased; no package publication.

## Current endpoint-payload lookup follow-up — 2026-12-03

[Separate compact endpoint maps](notes/planning/endpoint-payload-lookups-2026-12-03.md)
preserve edge birth and revision events without a general change-key lookup.
At **3ca53eae**, local gates pass **1,748 Rust / 4,145 packaged Python tests / 311
examples**, strict Clippy, 501 source/62 packaged-file checks and serial recovery.
[Local receipt](notes/benchmarks/endpoint-payload-local-qualification-2026-12-03.json).
[Platform run 47156936089](https://github.com/rollingstorms/groggy/actions/runs/47156936089)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this source;
[verified CI receipt](notes/benchmarks/endpoint-payload-ci-qualification-2026-12-03.json).
Maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran smoke checks. Publication was skipped.
Repeated bounded creation controls are comparable;
10,000 retained birth/revision calls measure 62.99 ms memory / 73.97 ms durable.
Storage and timing costs are recorded without a broad scale/no-regression claim.
Unreleased; fixed checklist counts remain **218 checked / 50 open**.

## Retained new-edge revisions — 2026-12-03

[Newly allocated edge revisions](notes/planning/provisional-edge-revisions-2026-12-03.md)
complete native scoped topology adaptation under canonical domains: creation,
accepted/new-entity removal and endpoint revision retain one acceptance, clocks,
immutable captures, history, indexing and recovery. Numeric target APIs remain
stable. Canonical conflicting operations and unported/custom routes still reject.
At **a38e8848**, all local gates pass 1,748 Rust / 4,145 packaged Python / 311 examples,
strict Clippy, source/artifact checks and serial recovery. [Local receipt](notes/benchmarks/provisional-rewire-local-qualification-2026-12-03.json).
[Platform run 47137766839](https://github.com/rollingstorms/groggy/actions/runs/47137766839)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this source;
[verified CI receipt](notes/benchmarks/provisional-rewire-ci-qualification-2026-12-03.json).
Full maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and the source rebuild ran smoke checks. Publication was skipped. Unreleased.

## Earlier selected provisional-removal follow-up — 2026-12-03

[Selected provisional removal](notes/planning/provisional-removal-2026-12-03.md)
now retains creation/removal history, allocated IDs and immutable output pins in
native root/child memory and durable execution. Accepted-root cascade-clock
behavior remains compatible. Shared history rejects same-publication death before
birth and correctly orders equal-time transient edge removal.
At **16fa23c0**, local gates pass **1,746 Rust / 4,123 packaged Python tests / 311
examples**, strict Clippy, 501 source/62 packaged-file checks and serial recovery.
[Local receipt](notes/benchmarks/provisional-removal-local-qualification-2026-12-03.json).
[Platform run 47129234786](https://github.com/rollingstorms/groggy/actions/runs/47129234786)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this source;
[verified CI receipt](notes/benchmarks/provisional-removal-ci-qualification-2026-12-03.json).
Full maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and the source rebuild ran smoke checks. Publication was skipped. Canonical removed-property/new-edge-endpoint conflicts and provisional
edge revisions remain guarded. Fixed inventory remains **218 checked / 50 open**;
no parent requirement is closed by this component. Unreleased.

## Earlier append-only geometry follow-up — 2026-12-03

[Validated append-only cache updates](notes/planning/append-geometry-2026-12-03.md)
extend exact-source geometry while preserving retained readers through copy-on-write.
At **d90d4b9e**, local gates pass **1,745 Rust / 4,105 packaged Python tests / 311
examples**, strict Clippy, 501 source/62 packaged-file checks and serial crash recovery.
[Local receipt](notes/benchmarks/append-geometry-local-qualification-2026-12-03.json).
The 1,000-child creation control measures 87.97 → 8.78 ms memory and 94.56 → 14.90 ms
durable; unchanged-topology controls remain comparable within their measured bounds.
Destructive/source/root changes still rebuild; no broad scale guarantee follows.
[Matrix 47099599593](https://github.com/rollingstorms/groggy/actions/runs/47099599593)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this exact
source; [verified CI receipt](notes/benchmarks/append-geometry-ci-qualification-2026-12-03.json).
Full maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and the source rebuild ran smoke checks. Publication was skipped.
Unreleased; fixed checklist counts are unchanged.

## Earlier working-child topology follow-up — 2026-12-03

[Scoped child topology](notes/planning/working-child-topology-2026-12-03.md) now shares
native creation, accepted-entity removal/rewiring, immutable captures and required
input revalidation across loops/foreach on memory and durable execution. Canonical
cascade rescue is preserved. At **382b7b74**, local gates pass **1,743 Rust / 4,105
packaged Python tests / 311 examples**, strict Clippy, 501 source/62 packaged-file
checks and separate serial crash recovery. [Local receipt](notes/benchmarks/working-child-topology-local-qualification-2026-12-03.json).
[Platform run 47097183441](https://github.com/rollingstorms/groggy/actions/runs/47097183441)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this exact
source; [verified CI receipt](notes/benchmarks/working-child-topology-ci-qualification-2026-12-03.json).
Full maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran smoke checks. Publication was skipped. The later
append optimization above addresses the initial superlinear creation fixture. Provisional destruction/revision and unported/custom execution
remain guarded. Fixed inventory remains **218 checked / 50 open**, including 41
expanded-release rows and nine deferred. Unreleased.

## Earlier typed IR fusion follow-up — 2026-12-02

[Typed automatic fusion](notes/planning/typed-batch-fusion-2026-12-02.md) fixes
silent i64 rounding, incompatible scalar/node fusion and eliminated intermediates
still needed by in-place updates. At **b895b4c7**, local gates pass **1,740 Rust /
4,071 packaged Python tests / 310 examples**, strict Clippy, all source/artifact
checks and serial crash recovery. [Local receipt](notes/benchmarks/typed-batch-fusion-local-qualification-2026-12-02.json).
[Platform run 47032880894](https://github.com/rollingstorms/groggy/actions/runs/47032880894)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this exact
source; [verified CI receipt](notes/benchmarks/typed-batch-fusion-ci-qualification-2026-12-03.json).
Maintained Python/docs suites ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran isolated smoke checks. Publication was skipped. Counts remain **218 checked / 50 open**, including **41 release rows
and nine deferred**. Unreleased.

## Earlier geometry/cache follow-up — 2026-12-02

[Exact-source geometry reuse](notes/planning/durable-topology-cache-2026-12-02.md)
now covers connected and detached child frames with weak source keys and complete
dirty-target validation. At **f3f338b5**, local gates pass **1,740 Rust / 4,041
packaged Python tests / 310 examples**, strict Clippy, all source/artifact checks
and separate serial crash recovery. [Local receipt](notes/benchmarks/durable-topology-cache-local-qualification-2026-12-02.json).
[Final platform run](https://github.com/rollingstorms/groggy/actions/runs/47028648450)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this exact
source; [verified CI receipt](notes/benchmarks/durable-topology-cache-ci-qualification-2026-12-02.json).
The maintained Python/docs suites ran on Linux 3.12; other wheels ran
application/ownership checks and the source rebuild ran isolated smoke checks.
Publication was skipped. Bounded allocation/timing evidence and connected
controls are recorded in the linked component note; no broad performance guarantee
is claimed. Counts remain 218 checked / 50 open, including 41 release rows and nine
deferred. Child topology policy is settled; its implementation and frontend/IR
completion remain the next execution priorities. Unreleased.

## Standalone durable sampler follow-up — 2026-12-02

[Standalone atomic samplers](notes/planning/standalone-durable-sampler-2026-12-02.md)
now share detached execution and journal acceptance through `run_durable`, with
GIL release for supported native computation and per-child immutable capture pins.
Source **50d70cc6** passes **1,736 Rust / 4,041 packaged Python tests / 310 examples**,
strict Clippy, all source/artifact checks and separate serial crash recovery.
[Local qualification](notes/benchmarks/standalone-durable-sampler-local-qualification-2026-12-02.json).
[Manual CI](https://github.com/rollingstorms/groggy/actions/runs/47025654629)
passed all 21 qualification jobs, 19 wheels and the source rebuild at this exact
source; [verified receipt](notes/benchmarks/standalone-durable-sampler-ci-qualification-2026-12-02.json).
The maintained Python/docs suite ran on Linux 3.12; other wheels ran
application/ownership checks and source rebuilding ran isolated smoke checks.
This does not qualify the later cache optimization. Remaining execution priorities are alternate
frontend/IR lowering and fixed-child/provisional topology. The inventory remains
**218 checked / 50 open**, including **41 expanded-release rows and nine deferred**.
The broader overlapping parents remain open; no new stable checklist row is added.

## Earlier priority block — 2026-12-02

[Four completed core slices](notes/planning/priority-execution-block-2026-12-02.md)
finish seven retained-history producers and all 38 checked register forms, including
typed edge results. The redundant batch interpreter and private owner cache are
retired while public executor APIs remain. Standalone atomic samplers now share
that program coordinator and validate output pins before publication. Source
**5cf26842** passes **1,730 Rust / 4,021 packaged Python tests / 309 examples**, strict Clippy and all source/artifact
checks. [Local receipt](notes/benchmarks/atomic-sampler-local-qualification-2026-12-02.json).
[Final sampler matrix run](https://github.com/rollingstorms/groggy/actions/runs/46987700446)
passed all 21 qualification jobs, 19 wheels and the source rebuild at that exact
source. The [verified CI receipt](notes/benchmarks/atomic-sampler-ci-qualification-2026-12-02.json)
checks all 500 production sources. The maintained Python/docs suites ran on Linux
3.12; other wheels ran application/ownership checks and the source rebuild ran
its isolated smoke checks. Publication was skipped. Earlier register/consolidation
CI qualified `324590fc` separately.

Policy 30.2 closes from the existing owner decision and readonly tests: runs and
intermediates are transient by default. Current fixed inventory is **218 checked /
50 open**, with **41 expanded-release rows and nine deferred**. Remaining execution
priorities are public facade/IR metadata and direct standalone durable dispatch, then fixed-child/
provisional topology. Broader certification, provenance and concurrency/service
requirements remain. No release tag or package publication was made.

## Earlier retained-history qualification — 2026-12-02

[All seven retained-history producers](notes/planning/portable-retained-history-2026-12-02.md)
now share immutable accepted records across memory and durable workers, including
nested loops/foreach, Context-selected lineage, snapshot materialization, provisional
history rejection and exact failure/recovery. Source **a65ccc96** passes **1,722 Rust /
3,881 packaged Python tests / 307 examples**, strict Clippy and all source/artifact
checks. [Local receipt](notes/benchmarks/retained-temporal-local-qualification-2026-12-02.json).
Bounded history-capture costs are recorded in the component note. Earlier final CI
below qualifies `1ffdf5eb`, not this newer source. Expanded scope remains **42 core
rows plus nine deferred**; edge registers/frontends, fixed-child/provisional topology,
certification, provenance and concurrency/service requirements remain open.

## Earlier execution follow-up — 2026-11-27

[Seven completed priority slices](notes/planning/priority-execution-block-2026-11-27.md)
add thirteen portable native step implementations, min/mean normalization and CI
evidence validation. Source **1ffdf5eb** passes **1,716 Rust tests / 3,753 packaged
Python tests / 306 examples**, strict Clippy and source/artifact checks. Worker
collections preserve immutable pins and exact fixed child selection; existing
memory collection identity is preserved. Computation alone records no mutation.

[Local qualification](notes/benchmarks/normalization-final-controls-local-qualification-2026-11-27.json)
and [wheel qualification](notes/benchmarks/normalization-final-controls-wheel-qualification-2026-11-27.json).
The matched membership optimization improves these readonly fixtures 11–32%;
nonempty writes vary about −0.2% to +2.8% at measured source `57cf0129`. Larger-corpus process peak RSS is
734–739 MiB versus 788–792 MiB. These are bounded directed-path measurements;
[raw evidence](notes/benchmarks/shared-collection-membership-performance-2026-11-27.json)
retains sample, allocator/RSS and workload limits.

[Final artifact run 46079596058](https://github.com/rollingstorms/groggy/actions/runs/46079596058)
passed all 21 required jobs and 19 wheel combinations plus source rebuilding
for this exact code source; publication was skipped. The
[final CI receipt](notes/benchmarks/normalization-final-controls-ci-qualification-2026-11-27.json)
records platform scopes and all 500 production-source comparisons. The earlier
membership run also passed for its recorded source.
The remaining expanded scope is still **42 core rows plus nine deferred rows**.
Native retained-history producers, remaining facade/IR/register/topology domains,
certification, provenance and concurrency/service requirements remain open.

## Historical display qualification — 2026-11-18

The following evidence retains its original runtime and platform boundary.

Completed in this block: **AR7.6 — one display foundation** and
**34.1 — capability publication**. Historical
Python array/matrix/table formatters now use native layouts and shared text/
selection/dtype policies; Python retains scalar spelling and terminal adapters.
Two existing rows closed; no rows added: **217 checked / 51 open**, with **42 open
expanded-release rows and nine deferred**. See
[display closeout](notes/planning/display-closeout-2026-11-18.md).

Fresh local gates: **1,633 native passed / 54 ignored**, separate serial crash
recovery, strict Clippy/formatting; unpacked wheel **3,385 maintained Python passed /
one skipped / 14 established warnings**, **290 executable docs**. Matched display
costs retain small-call variation and native-allocation/RSS limits. Local
[wheel receipt](notes/benchmarks/display-closeout-wheel-qualification-2026-11-18.json).
[Platform qualification for that source](https://github.com/rollingstorms/groggy/actions/runs/44403061335)
passed **all 21 required jobs and all 19 wheel combinations**, plus the source
rebuild; publication was skipped. The
[platform receipt](notes/benchmarks/display-closeout-platform-qualification-2026-11-18.json)
retains all 20 qualification reports, 40 upload identities/digests and source
verification. The source archive's **497 production Rust/Python/stub files match
current sources byte-for-byte**. CI regenerated lockfiles; their actual hashes
are retained separately from local dependency locks. Later capability/workflow
documentation has no production changes and its new validation step was checked
locally, not credited as part of that earlier run. The older platform results
below qualify their own pinned sources only.

The [capability matrix](docs/api/capability-matrix.md) is published under completed
item **34.1**: 50 families classify all 105 declared Python exports and map all 268
stable checklist rows, with Rust/Python support, persistence, tests and limits.
Its reproducible validator rejects missing/unclassified evidence; broader doc
synchronization remains 34.2. Production runtime remains **cfc5628c**.

Previous platform-qualified runtime: **e517e639**. Five priority slices separate owned
pipeline preparation and immutable pending materialization from owner adapters,
avoid redundant property-value copies, add explicit new-node endpoints for existing
edge revisions, and repair native numerical-buffer snapshot/initialization safety.
All thirteen classic wrappers and root sequential topology loops remain supported.
Durable invocation, fixed child/provisional topology, alternate plans and broader
parent requirements remain open.

Local gates: **1,629 native passed / 54 ignored**, separate serial checkpoint-crash
recovery, strict all-target Clippy and Rust formatting. A fresh unpacked macOS arm64
CPython 3.9 wheel passes isolated smoke, 105 exports/version agreement, archive and
journal application workflows, **3,305 maintained Python tests / one skipped /
14 established warnings**, and **289 executable documentation examples**.
The clean nested wheel passes 36 ownership/workflow tests; its extension and all
61 Python/stub files match the fully tested root artifact.

- [Five-slice summary, measurements and remaining work](notes/planning/priority-slices-2026-11-16.md).
- [Local qualification receipt](notes/benchmarks/priority-slices-local-qualification-2026-11-16.json).
- [Root wheel](notes/benchmarks/priority-slices-wheel-qualification-2026-11-16.json) and
  [nested wheel](notes/benchmarks/priority-slices-nested-wheel-qualification-2026-11-16.json) receipts.
- [Atomic capability map](docs/api/atomic-pipeline-capabilities.md) and
  [staged endpoint references](docs/api/pipeline-endpoint-revisions.md).
- [Native numerical ownership correction](docs/api/matrix-memory-ownership.md):
  backend snapshots are owned; live zero-copy reads retain lock guards; unsupported
  transfers reject; custom numeric allocation uses valid typed zeros.
- [Previous platform run](https://github.com/rollingstorms/groggy/actions/runs/43792347879),
  pinned to e517e639: **all 21 required jobs and all 19 wheels passed**; source
  rebuild passed and publication was skipped. The
  [platform receipt](notes/benchmarks/priority-slices-platform-qualification-2026-11-16.json)
  retains 20 qualification reports, 40 upload identities/digests and source hashes.

The earlier be6512d1 platform run passed all 21 required jobs and 19 wheels;
[its receipt](notes/benchmarks/priority-hour-platform-qualification-2026-11-16.json)
remains explicitly tied to that earlier source. Its local packaging follow-up
excluded Finder metadata; the exclusion is included in the current source. See
[previous hour](notes/planning/priority-hour-pending-execution-2026-11-16.md) for
that source's exact hashes and completed classic/root-loop/clock evidence.

Matched replacement fixtures reduce requested allocation volume by about 45% for
node columns and 43% for edge columns when two large vector columns are replaced;
unchanged controls request exactly the same bytes. These are bounded allocation
measurements, not RSS/latency guarantees. Explicit numerical backend snapshots
copy values; live guards and same-size snapshot refresh allocate nothing in the
recorded fixtures. The 42 remaining broad unchecked release rows retain their exit criteria.
No release/tag/package publication occurred.

## Earlier bounded candidate (9aadfee5)

| Component | Status | Evidence |
| --- | --- | --- |
| One complete application workflow | Complete locally | Checked ingestion → immutable graph/table analysis → temporal correction/restore → archive/journal recovery, from unpacked wheels. |
| Performance baseline | Complete for the documented fixtures | Current ownership implementation: three fresh native processes per size, plus matched public-Python access measurements. |
| Scope, migration and release docs | Complete for this candidate | [Release notes](RELEASE_NOTES_0.6.0.md), [application workflow](docs/api/core-release-workflow.md), [qualification runbook](docs/api/release-qualification.md). |
| Package qualification | Complete locally | Fresh root, nested and extracted-source wheels; versions, 105 declared exports, typing assets and both storage workflows pass. |
| Native and artifact-backed regression gates | Passed locally | 1,573 Rust tests; serial checkpoint recovery; strict Clippy; 2,751 Python tests; 270 executable docs examples from the fresh unpacked root wheel. |
| Cross-platform qualification | Passed | All 19 wheel combinations, native gates and extracted-source rebuild pass on native implementation `9aadfee5`, using Rust 1.96.1. Receipts include every wheel hash. |

Committed work has been pushed and the platform workflow dispatched. No tag or
package publication occurred. Manual qualification cannot publish; a published
tag release must pass native, wheel and extracted-source gates before reaching
the existing PyPI environment boundary. See the [coordinated pass receipt](notes/planning/priority-pass-2026-11-14.md)
for precise source, platform and fresh artifact results.

## Supported scope and migration

An embedded Rust/Python graph and analytics library. This candidate includes
checked automatic publication, immutable captures, effective-time reconstruction,
explicit checkpoints/restoration, table writeback, numerical operations and
retained archive/journal recovery within documented boundaries. See the
[scope and migration guide](RELEASE_NOTES_0.6.0.md).

Both package entry points declare CPython `>=3.8,<3.13`, matching the current
PyO3 0.20.3 build limit. CI targets Linux/Windows x86_64 and macOS Intel 3.8–3.12;
macOS arm64 3.9–3.12. Local execution uses macOS arm64 CPython 3.9; all 19 listed combinations have now passed CI.
Newer interpreters and PyPy have no qualification claim in this release receipt.

Creator-checked Arc/OwnerCell handles fix foreign-thread cyclic-GC finalization
and immediate durable file-lock release while preserving creator-bound live
access. Detached immutable GraphView remains the supported worker read interface.
See [Python owner lifetimes](docs/api/python-owner-lifetimes.md) for explicit
native Rust handle migration and the 34 Python/5 native ownership regressions.

Core retrieval expansion,
multi-client services, arbitrary old-format migration, universal power-loss
claims and broad numerical/scale conformance remain outside this bounded release.
They retain their existing roadmap boundaries.

## Executed gates and measured costs

Fresh root, nested and extracted-source wheels pass isolated smoke and the
application workflow with site-packages disabled. The maintained Python/docs gate
also runs against the root unpacked artifact, not an installed/source extension.
No wheel was installed during qualification.

- Maintained Python: **2,751 passed / 1 skipped / 14 established builder warnings**.
- Executable documentation: **270 examples passed**.
- Nested artifact workflow/ownership gate: **36 passed**.
- Rust: **1,573 passed / 54 ignored / zero failed**; the explicit serial checkpoint
  process-recovery gate additionally passes its one test.
- Strict all-target Clippy, Rust formatting and `git diff --check`: **passed**.

At 100k nodes and edges, the existing native directed-ring baseline has median
batch acceptance **0.582 s**, cold capture **0.142 s**, effective read **0.252 s**,
and archive save/recovery **1.452/0.859 s**. Whole-process peak RSS is **855–882
MiB**. These are bounded fixture measurements, not universal performance budgets.
The matched Python access fixture shows small read variation and about **2.6%**
overhead for a checked 1,000-property batch after the ownership fix. Archive/memory
scale work remains open.

The coordinated follow-up adds staged node/edge creation and 13 captured
algorithm-table kernels, explicit compatible schema migration, storage mechanism
reporting and independent finite graph references. Archive validation avoids
400,009 allocations per 100k save/recovery without reducing the measured requested
peaks; larger dense products improve about 8–10% in the recorded corpus. See
[graph memory](notes/planning/priority-memory-2026-11-14.md) and
[numerical measurements](notes/planning/priority-numerical-2026-11-14.md).

Earlier bounded-candidate source, artifact hashes and platform receipts:

- [Coordinated pass](notes/planning/priority-pass-2026-11-14.md) and
  [machine-readable results](notes/planning/priority-pass-final-gates-2026-11-14.json).
- [Successful platform run](https://github.com/rollingstorms/groggy/actions/runs/43668885370).
  All 21 required jobs passed; publication was skipped for manual qualification.
  Later changes and an actual release tag must run the configured gates again.

Earlier baseline evidence, artifact/lock hashes and reproducible commands:

- [Final local gate receipt](notes/planning/release-060-final-gates-2026-11-14.md)
  and [machine-readable hashes/results](notes/planning/release-060-final-gates-2026-11-14.json).
- [Qualification runbook](docs/api/release-qualification.md).
- [Ownership implementation and performance comparison](notes/planning/python-owner-lifetime-2026-11-14.md).
- [Initial qualification receipt](notes/planning/release-060-qualification-2026-11-14.md), retained historically.

The broader flat checklist now has **217 checked / 51 open / 268 total**; its
parent rows overlap and include deferred scope. This release preparation does not
mark them all complete. Historical [0.5.2 status](notes/planning/release-052-status-historical.md)
is archived separately.
