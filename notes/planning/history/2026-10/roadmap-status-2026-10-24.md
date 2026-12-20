# Groggy roadmap status — 2026-10-24

## Ordinary mutation repairs qualified — 2026-12-09

Native active imports now publish by default, with an explicit manual loader.
Node/edge accessor column assignments now use one native bulk operation at every
size, preventing scalar-loop prefix publication. Existing ID order, manual pending
work, typed values and immutable reads are preserved. [Slice and finite next exit](../2026-12/ordinary-mutation-slice-2026-12-09.md).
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
[finite exit](../2026-12/evidence-lifecycle-exit-2026-12-09.md). Existing native bulk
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
explicit purge/open-reader lifetimes have a [finite exit](../2026-12/atomic-evidence-exit-2026-12-09.md).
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
content hash alone does not supply continuing identity. See [latest component](../2026-12/meta-creation-properties-2026-12-08.md).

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
See [component exit](../2026-12/register-plan-convergence-2026-12-08.md). Fresh final-source platform qualification remains a
release gate. No publication.

**221 checked / 47 open; 36 release-scope / 11 deferred.** 08.3, 07.3 and 07.4
remain closed. Next concrete existing-row work: repeatable public IR planning;
false in-place binding cycles remain a separate named dependency-resolution issue.
No new master row is added and no wider execution parent is closed.

## Schema evolution milestone closed — 2026-12-08

**08.3 is complete within the accepted 0.6.0 contract.** Global durable policy,
explicit in-memory session/call policies and atomic compatible migration stages
have a [finite enforcement exit](../2026-12/schema-evolution-exit-2026-12-08.md). Branch-specific policies remain deferred.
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
See [owner decisions](../../release-scope-decisions-2026-12-08.md) and [07.3 exit](../2026-12/property-types-exit-2026-12-08.md).
Earlier counts and pending markers below are historical, superseded here.

## Existing property types qualified; contract choices pending — 2026-12-08

Follow-up **`9247a7aa`** (conversion implementation `ed6fef80`) passes **1,844
native / 5,164 packaged Python / 334 examples**, strict Clippy, formatting and serial
crash recovery. **505 production sources / 63 packaged files** match the receipts.
[07.3 finite exit inventory](../2026-12/property-types-exit-2026-12-08.md) records exact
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
[Finite exit review](../2026-12/value-change-semantics-exit-2026-12-08.md) records all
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

## Checked visualization priority slice — 2026-12-08

[Completed component](../2026-12/checked-visualization-readers-2026-12-08.md) at **4ad56edd**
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

[Completed reader consolidation](../2026-12/checked-graph-export-2026-12-07.md) at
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

Completed [checked raw CSR readers](../2026-12/raw-csr-readers-2026-12-07.md)
and [temporal reader coordinate repairs](../2026-12/temporal-reader-coordinates-2026-12-07.md).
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

Completed [grouped values and effective strategy](../2026-12/builder-groups-strategy-closeout-2026-12-07.md),
[timed bulk setters and faithful graph effects](../2026-12/builder-timed-setters-2026-12-07.md),
and [literal precision / ordinary loop export fixes](../2026-12/builder-literal-fidelity-2026-12-07.md).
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
[the decision](../2026-12/builder-compiled-contract-2026-12-07.md). Broader parent
scope remains open. Unreleased.

## Builder graph values and convergence — 2026-12-07

[Two completed frontend components](../2026-12/builder-values-convergence-closeout-2026-12-07.md)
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

[Five completed components](../2026-12/builder-topology-closeout-2026-12-06.md) finish
numeric mask union, neighbor-ID lists, component labels, multi-source mask paths
and explicit message-result selection/imported stages. Four of the nine prior
facade boundaries are complete; five remain. Final source **3baaa08e** passes
**1,797 Rust / 4,764 packaged Python / 322 examples**, strict Clippy, serial
recovery and **502 source / 62 packaged-file** checks. Matched controls retain
initial marker overhead and the direct-retention follow-up separately. [Platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47660689753)
passes all **21 required jobs / 19 wheels**, with extracted-source rebuilding and
502 production-source comparisons; publication was skipped. Inventory remains **218 checked /
50 open**; broader parents stay open and the package remains unreleased.

**Public edge builder facade — 2026-12-05:**
[Completed component](../2026-12/public-builder-edge-facade-2026-12-05.md) connects edge
initialization/saving to existing native kernels at f1b1c132. Exact wheel:
**4,543 Python / 317 examples**, unchanged native/FFI sources, pinned native
qualification reuse and all source comparisons. Its final-source platform run 47598265646 passes all 21 required jobs / 19 wheels;
the preceding stage/insertion checkpoint passes all 21 jobs / 19 wheels in
run 47595634335. **218 checked / 50 open**; no broader parent closeout.

**Stage identity and edge insertion — 2026-12-05:**
[Completed components](../2026-12/stage-identity-edge-insertion-2026-12-05.md) record
1287f12b, **1,787 Rust / 4,433 Python / 316 examples**, strict Clippy, serial
recovery and exact source/wheel checks. A14.1 generated IDs/optional labels are
implemented. Preceding c8b9b434 timing controls report plan-building overhead and mixed
bulk costs. Platform run 47595634335 passes all 21 jobs / 19 wheels; inventory remains **218 checked /
50 open** and expanded release scope remains unfinished.

**Shared ordinary creation — 2026-12-05:**
[Completed component](../2026-12/manual-creation-closeout-2026-12-05.md) records source
1765e7f8, **1,785 Rust / 4,405 Python / 315 examples**, strict Clippy,
serial recovery, exact source/wheel checks and initial/final timing controls.
[Final-source platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47527530459) passes all 21 required jobs /
19 wheels; the verified receipt is in the closeout. Inventory remains **218 checked /
50 open**; no broader parent closeout.

**Path outputs and scalar compatibility — 2026-12-05:**
[Completed implementation](../2026-12/path-output-scalar-closeout-2026-12-05.md) records
source 72e28be5, **1,783 Rust / 4,399 Python / 314 examples**, strict Clippy,
serial recovery and exact source/wheel comparisons. [Final platform qualification](https://github.com/rollingstorms/groggy/actions/runs/47523763474) passes all 21 required jobs / 19 wheels;
its verified receipt is in the closeout. The fixed inventory remains **218 checked / 50 open**.

**Component/path option compatibility — 2026-12-04:**
[Completed bounded slice](../2026-12/component-path-options-closeout-2026-12-04.md) shares
native weak components and compact/sparse indexing, honors path hop bounds,
uses heap simple-path frames and validates Python reader arrays/budgets/targets.
Source `33f87541` passes **1,778 Rust / 4,299 Python / 313 examples**, strict
Clippy, serial recovery and **500 source / 62 packaged-file** comparisons.
Final platform qualification passes all 21 required jobs / 19 wheels / 500 source
comparisons; the verified receipt is in the closeout. Timing controls preserve the initial
cost increase and final samples. Inventory remains **218 checked / 50 open**;
the path-output decision is implemented in the newer slice above; broader parents remain open.

**Direct traversal compatibility — 2026-12-04:**
[Finished component slice](../2026-12/direct-traversal-closeout-2026-12-04.md) repairs all four
reproduced direct BFS/DFS cases, shares native predicates/scalar attachment and
filters component-node columns once. Source `4b03b3b5` passes **1,765 Rust /
4,277 packaged Python / 313 examples**, strict Clippy, serial recovery and
**500 source / 62 packaged-file** comparisons. Bounded direct-call costs are
recorded. Final platform qualification passes all 21 required jobs / 19 wheels;
its verified receipt is in the closeout. Fixed inventory remains
**218 checked / 50 open / 268 total**; no broader parent closeout.

**Captured legacy path helpers — 2026-12-03:**
[Completed compatibility slice](../2026-12/legacy-path-helper-closeout-2026-12-03.md) fixes
frozen weight reads, compact integers and invalid-source/error handling through
shared checked kernels. Existing map signatures remain; new `try_` helpers expose
errors. Unused private centrality traversal skeletons are retired. Source
`135d48c2` passes **1,758 Rust / 4,271 packaged Python / 313 examples**, strict
Clippy, serial crash recovery and all **500 source / 62 packaged-file** comparisons.
Final platform qualification and bounded preparation timings are recorded separately.
The broader audit parents remain open: **218 checked / 50 open / 268 total**.

**Ordinary public-builder aliases — 2026-12-03:**
[Native immutable bindings](../2026-12/ordinary-builder-aliases-2026-12-03.md) replace facade
name substitution in algorithm and sampler builders. Saved values survive source
mutation, and compiled imports can use their actual names. Loop and foreach bodies share the same ordered encoder. Source `462b3ae3` passes
**4,271 packaged Python / 313 examples**. All 439 Rust sources/Cargo inputs match
the **1,750-test** native qualification; source/artifact checks and serial recovery
are recorded. Matched readonly alias costs are explicit. Final platform
qualification follows separately. Fixed inventory remains **218 / 50 / 268**;
no publication or broader parent closeout.


**Ordered typed frontend and loop metadata — 2026-12-03:**
[Completed finite components](../2026-12/ordered-typed-loop-bindings-2026-12-03.md) preserve
statement-order aliases, exact native value domains, edge/legacy binary lowering,
executed named exports, isolated loop metadata and explicit zero/invalid controls.
Source `0e3f2b63` passes **1,750 Rust / 4,215 packaged Python tests / 312 examples**,
strict Clippy, all source/artifact checks and serial recovery. Final platform
qualification follows separately; no publication. Matched public-call timings and
limits are recorded. Broader frontend/custom/streaming and certification parents
remain open. Fixed inventory: **218 checked / 50 open / 268 total**.


**Native topology adaptation complete; lookup follow-up — 2026-12-03:**
[Retained new-edge revisions](../2026-12/provisional-edge-revisions-2026-12-03.md) finish scoped
creation/removal/rewiring for accepted and authorized newly allocated entities under
the canonical batch contract. All six steps of the [child-topology plan](../2026-12/child-topology-execution-plan-2026-12-02.md)
are checked. Source a38e8848 passed its full platform matrix. The [lookup follow-up](../2026-12/endpoint-payload-lookups-2026-12-03.md)
at `3ca53eae` passes **1,748 Rust / 4,145 packaged Python tests / 311 examples**,
strict Clippy, source/artifact checks and serial recovery; its [verified matrix](../../../benchmarks/history/2026-12/endpoint-payload-ci-qualification-2026-12-03.json)
passes 21 qualification jobs, 19 wheels and source rebuilding; publication skipped.
Matched creation controls and retained-revision costs are recorded without broad
performance claims. Frontend/IR, custom/streaming and broader certification remain
open. Fixed inventory stays **218 checked / 50 open / 268 total**.

**Earlier selected provisional-removal follow-up — 2026-12-03:**
[Implementation and boundaries](../2026-12/provisional-removal-2026-12-03.md) extend native
root/child removal to authorized newly allocated entities, retaining immutable
outputs, lifecycle clocks and consumed IDs. Shared history now rejects death before
birth within one publication and correctly replays equal-time transient edge removal.
Canonical property/removal conflicts and provisional-edge revision remain guarded.
Local gates pass at `16fa23c0`: **1,746 Rust / 4,123 packaged Python tests / 311
examples**, strict Clippy, source/artifact checks and serial recovery. Platform
qualification passed all 21 jobs, 19 wheels and source rebuilding ([receipt](../../../benchmarks/history/2026-12/provisional-removal-ci-qualification-2026-12-03.json));
full Python/docs ran on Linux 3.12, other wheels ran application/ownership checks.
No stable row is added or parent closed.

**Earlier append-only geometry follow-up — 2026-12-03:**
[Validated cache extension](../2026-12/append-geometry-2026-12-03.md) improves the earlier
pure-append creation fixture, preserving old geometry/read pins. Source `d90d4b9e`
passes **1,745 Rust / 4,105 packaged Python tests / 311 examples**, strict Clippy,
source/artifact checks and serial recovery. Its platform matrix passed all 21
qualification jobs, 19 wheels and source rebuilding ([verified receipt](../../../benchmarks/history/2026-12/append-geometry-ci-qualification-2026-12-03.json));
full Python/docs ran on Linux 3.12, with application/ownership checks on other wheels.
Destructive/source/root changes still rebuild. Fixed checklist counts are unchanged.

**Earlier native child-topology follow-up — 2026-12-03:**
[Working child frames](../2026-12/working-child-topology-2026-12-03.md) now support native creation,
accepted-entity removal/rewiring, immutable outputs and required-input rollback.
Local gates pass at `382b7b74`: **1,743 Rust / 4,105 packaged Python tests / 311 examples**,
strict Clippy, artifact/source checks and serial crash recovery. Matrix qualification
passed all 21 qualification jobs, 19 wheels and source rebuilding at this exact
source ([receipt](../../../benchmarks/history/2026-12/working-child-topology-ci-qualification-2026-12-03.json));
full Python/docs ran on Linux 3.12, with application/ownership checks on other wheels.
Provisional destruction/revision and unported execution remain guarded.
Unchanged-topology controls are near the prior source; changing-topology geometry
rebuilds remain superlinear in the bounded fixture under existing 32.3.
Fixed counts remain **218 checked / 50 open** (41 release rows and nine deferred).

Current compiler follow-up: [typed automatic fusion](../2026-12/typed-batch-fusion-2026-12-02.md) preserves exact runtime integers and supported shapes; local gates pass at `b895b4c7`. Platform qualification passed all 21 jobs, 19 wheels and source rebuilding ([verified receipt](../../../benchmarks/history/2026-12/typed-batch-fusion-ci-qualification-2026-12-03.json)); full maintained Python/docs ran on Linux 3.12, with application/ownership checks on other wheels. Fixed checklist counts are unchanged.

**Execution/performance follow-up — 2026-12-02:**
[Standalone durable sampler dispatch](../2026-12/standalone-durable-sampler-2026-12-02.md)
is complete, and [exact-source child geometry reuse](../2026-12/durable-topology-cache-2026-12-02.md)
removes repeated full-root scans from detached foreach frames. Latest source
`f3f338b5` passes **1,740 Rust / 4,041 packaged Python tests / 310 examples**,
strict Clippy and artifact/source checks, plus separate serial crash recovery.
Raw allocation/timing receipts retain their bounded fixture and control limits.
Fixed inventory remains **218 checked / 50 open** (41 expanded-release rows,
nine deferred); two components close within existing overlapping parent rows.
The owner-approved child-topology scope/rollback policy is recorded in the workbook
appendix; alternate frontend/IR and child topology implementation remain open.


**Priority block — 2026-12-02:**
[Four completed core slices and policy closeout](../2026-12/priority-execution-block-2026-12-02.md):
seven retained-history producers, all 38 checked register forms with typed edge
results, retirement of the duplicate batch interpreter/private cache, and shared
atomic standalone sampler execution. Policy 30.2 is closed from the recorded A14.2 answer. Local gates pass **1,730 Rust /
4,021 Python / 309 examples**. Current inventory is **218 checked / 50 open**
(41 expanded-release rows, nine deferred); no stable row was added.

**Retained-history follow-up — 2026-12-02:**
[All seven history producers](../2026-12/portable-retained-history-2026-12-02.md) now use
immutable accepted records on durable workers, including nested loops/foreach.
Pending membership remains separate from retained values, Context heads and
snapshot/index provenance remain explicit, and computation alone adds no version.
Stable inventory remains **217 checked / 51 open** (42 core, nine deferred).
Remaining execution priorities are edge-aware registers/frontends and fixed-child/
provisional topology. Local gates pass **1,722 Rust / 3,881 Python / 307 examples**;
qualification and costs are recorded in the component note.

**Priority block — 2026-11-27:**
[Seven completed slices](../2026-11/priority-execution-block-2026-11-27.md) add thirteen more
portable native step implementations, checked min/mean normalization and reusable
CI evidence validation. Latest source passes **1,716 Rust / 3,753 Python / 306
examples**. Membership sharing improves measured readonly paths; raw write/RSS
trade-offs are retained. Stable counts remain **217 checked / 51 open** (42 core,
nine deferred); broad parents stay open for their listed remaining scope.

**Path primitive follow-up — 2026-11-27:**
[Selected shortest/Yen/walk steps](../2026-11/portable-path-primitives-2026-11-27.md) now share
immutable worker kernels, preserving native definitions. Six component checks
complete; **1,714 Rust / 3,706 Python / 306 examples** pass. Stable counts remain
**217 checked / 51 open**; seven owner-history producers remain explicit.

**Collection/foreach follow-up — 2026-11-27:**
[Portable immutable collections](../2026-11/portable-read-collections-2026-11-27.md) completes
four collection producers and recursively certified fixed foreach bodies on
workers. Six component checks complete; **1,712 Rust / 3,686 Python / 305 examples**
pass. Memory payload identity is preserved; child topology remains rejected.
Stable counts remain **217 checked / 51 open**.

**Checked normalization follow-up — 2026-11-27:**
[Signed minimum/mean normalization](../2026-11/checked-normalize-minmean-2026-11-27.md)
closes the two remaining normalization options in register-plan lowering. Six
component checks complete; gates pass **1,707 native / 3,657 Python / 304 examples**.
Stable counts remain **217 checked / 51 open**; edge registers remain open.

**Community/decay follow-up — 2026-11-27:**
[Portable community helpers and decay](../2026-11/portable-community-and-decay-2026-11-27.md)
completes four more selected read kernels, including ordered column producers.
Worker results match independent objectives/votes and memory/recovery. Local
gates pass **1,706 native / 3,641 Python tests / 304 examples**; six component
checks are complete and stable counts remain **217 checked / 51 open**.

**Edge-transform follow-up — 2026-11-27:**
[Portable edge-weight scaling](../2026-11/portable-edge-weight-scale-2026-11-27.md) completes
the attribute module's shared read inventory, with explicit factor/overflow
errors and preserved legacy value behavior. Six component checks are complete;
local gates pass **1,700 native / 3,612 Python tests / 303 examples**. Stable counts
remain **217 checked / 51 open**. Earlier [candidate CI](../2026-11/release-ci-evidence-2026-11-27.md)
is now fully recorded; its source boundary remains explicit.

**Priority block — 2026-11-25:**
[Seven completed slices](../2026-11/priority-execution-block-2026-11-25.md) cover aggregation,
message blocks, flow/immutable aliases, declarative expressions, filtering/order,
sampling masks and normalization safety. Their notes contain 42 completed
component checks; 19 additional step implementations now share memory/durable
execution. Latest local gates pass **1,695 native / 3,597 packaged Python tests /
302 documentation examples**. Stable counts remain **217 checked / 51 open**;
no new roadmap row was added. Qualification, measured costs and the remaining
execution priorities are summarized in the block note.

**Structural step follow-up — 2026-11-24:**
[Portable structural steps](../2026-11/portable-structural-steps-2026-11-24.md) completes the
five-step structural module's native-read inventory: weighted degree, incident
weight sums, triangle counts and k-core marking now join degree on the shared
memory/durable execution boundary. Existing semantics and rejection domains are
preserved. Six component checks are complete; broad counts remain **217 checked
/ 51 open**. Local gates pass **1,672 native tests / 3,458 Python tests / 295
examples**; qualification and remaining scope are recorded in the component note.


**Ordinary loop follow-up — 2026-11-24:**
[Ordinary loop portability](../2026-11/ordinary-loop-portability-2026-11-24.md) completes
recursive preparation and detached execution of certified step bodies, including
nested ordinary/register loops, pending updates, immutable captures and one
publication. Its six finite component checks are complete. Unported children,
other containers/frontends, edge registers and normalization options remain in
the existing open parents. Stable counts remain **217 checked / 51 open**;
A14/A15 remain unanswered. Local gates pass **1,670 native tests / 3,450
Python tests / 294 examples**; matched observations and remaining costs are
recorded in the component note.



**Topology execution follow-up — 2026-11-24:**
[checked topology plans](../2026-11/checked-topology-plans-2026-11-24.md) completes nine more
instruction families: selected degree, neighbor collection/aggregation/mode,
in-place/async label updates and fused operations. Shared read authority now
covers 35/36 opcode forms, with explicit option/type boundaries. The Python
expression compiler preserves graph-default direction and binds expression
outputs correctly. Edge-attribute registers, normalize(min/mean), ordinary
portable composition and other frontends remain in existing execution rows.
Final local gates pass **1,664 native tests / 3,447 packaged Python tests / 293
examples**. The matched neighbor benchmark and residual compiled-loop costs are
recorded in the completion note. Global counts remain **217 checked / 51 open**;
its finite component checks are complete. A14/A15 remain unanswered.

**Binding performance follow-up — 2026-11-24:**
[shared immutable bindings and copy-on-write access](../2026-11/shared-numeric-bindings-2026-11-24.md)
reduce the measured register-copy cost while preserving public value kinds and
independent mutation. The same-workload samples and residual costs are recorded;
production budgets in A15 remain unanswered. This completes a bounded component
of existing 32.2/AR7.8, with no new roadmap row or policy decision.

**Numeric execution follow-up — 2026-11-24:**
[checked numeric plan lowering](../2026-11/checked-batch-lowering-2026-11-24.md) completes the
bounded numeric frontend migration and shares graph-independent kernels with
durable execution. The neighbor/in-place/fused follow-up is recorded above; portable ordinary
composition remains in the existing execution rows. A14 naming/cache and A15
production budgets are still unanswered; this implementation makes no new policy
choice for either.

**Implementation checkpoint — 2026-11-24:** supported durable step-builder
execution is complete with shared sealed kernels, detached preparation, one
journal acceptance and exact recovery. See
[finished component checks](../2026-11/durable-pipeline-execution-2026-11-24.md). Broader
execution/retention/service rows and unanswered A14/A15 policies remain open.
This implementation does not add an owner decision or change the fixed checklist
inventory.

## Current checkpoint — 2026-11-11

The authoritative [flat checklist](../../graph-engine-flat-checklist.md) has
**215 checked / 53 open / 268 total**, including overlapping parent/component
entries. The [execution priorities](../../roadmap-finish-priorities-2026-10-22.md)
record the remaining work and gates. No rows were added in this work window.

Completed component slices: bulk captured collection projection, incident-indexed
frozen composition planning, nine typed immutable graph/table pipeline read
stages, and native display ownership/caller migration with safe rendering fixes.
See the dated slice ledger and receipts. These complete concrete inventories;
generic current/staged topology intermediates, naming/cache policy, historical
Python display adapters and broader numerical/storage/release gates remain open.

## Earlier status record

The material below retains its earlier completion boundaries and counts for
historical context. It is not the current checklist inventory; use the links
above for present status.

Branch: `groggy-roadmap-2026-10-20`. The [flat checklist](../../graph-engine-flat-checklist.md)
at this earlier checkpoint contained **209 checked and 59 unchecked entries**. Entries overlap:
parent workstreams and smaller repair slices both appear, and unchecked entries
include partial, open, review and deferred work. These counts are an inventory,
not a completion percentage or an estimate of remaining implementation effort.

Count correction: the earlier summary omitted three already checked A* entries
because its heading parser treated the literal asterisk as formatting. The earlier atomic-builder pass
added two checked slices; three other entries were a counting correction. The
recent loop/block, structural, filtering, aggregation, transformation, mask-sampling, community and bounded-selector continuation slices are counted individually alongside their open parents. Counts now use checkbox markers independently of headings.

## Fixed remaining-work inventory

The 59 unchecked entries are not 59 independent tasks: 12 are overlapping AR
architecture entries, 47 are numbered entries (including nested publication
parents), and nine of those numbered entries explicitly say Deferred. The old
flat-checklist header had a stale 158 checked count; the current verified count is shown above.
Recent implementations were recorded as new checked slices while broad parents
stayed open. That made the open total insensitive to substantial completed work.

From this pass, audit repairs update existing requirements/evidence. New
capabilities are identified as scope additions. Each current workstream uses a
fixed implementation inventory with stated exits, so completing components reduces
its remaining count without manufacturing broad parent completion.

### Temporal builder family — existing eight primitives

| Existing primitive | Current status | Verified boundary |
| --- | --- | --- |
| snapshot_at | Complete | Retained-state selector certified in 09.4b.2al; effective-time reconstruction remains a separate original requirement. |
| decay | Complete | Checked maps/columns certified in 09.4b.2aj–2ak. |
| diff_nodes | Complete | Retained owner provenance, added/removed/modified maps, property comparison and atomic failure behavior verified. |
| diff_edges | Complete | Same; unrepresented endpoint rewiring rejects under existing 04.2/13.3. |
| window_aggregate | Complete | Correct change-value history, branch/index provenance, sparse state IDs, null/absence and checked reductions. |
| filter | Complete | Correct branch-scoped lifecycle/changes, retained-index provenance and failure/cancellation behavior. |
| mark_changed_nodes | Complete | Exact change-type membership, aggregation over windows and index provenance. |
| window | Complete | State-ID/time units, reactivation/deletion boundaries and branch-scoped existence. |

**Remaining: six → four → zero. All eight primitives complete; no checklist rows
added.** These are the same primitive names present before the audit. This closes
the fixed temporal family under 30.1; other pipeline/intermediate/pin requirements
and arbitrary effective-time reconstruction (16.2) retain their original scope.
See `temporal-window-completion-2026-10-24.md` for implementation/gate evidence.

## Recent completed slices

| Slice | What is now supported |
| --- | --- |
| 26.2 | Checked current-view batch writes, exact source/scope validation, prevalidated refreshed pins and durable journal publication/recovery. |
| 12.3a | Explicit checkpoints label accepted states without creating duplicate mutation deltas. |
| 09.4b.1 | Ordinary Python mutations default to checked publication, including initial properties and bulk operations. Explicit manual compatibility remains. |
| 09.4b.2a | Compound collapse prepares aggregations, retained membership, boundary edges and removals before accepting one version. |
| 09.4b.2c / 27.2a | Explicitly mapped mixed node/edge table property updates validate identity/endpoints and publish one batch. |
| 09.4b.2d / 05.3a | Subgraph/algorithm bulk writes reject complete inputs with inactive targets; all-edge convenience writes publish once. |
| 09.4b.2e / 27.2b | Table graph materialization preserves supported typed values/identities, remaps references and rejects unsupported data without silent downgrade/loss. |
| 09.4b.2f / 30.1a | Builder node/edge attachment and smoothing honor persist=False and return owned typed columns without graph mutation. |
| 09.4b.2g / 30.1b | Explicit atomic property builders stage touched columns, read staged values and accept once; errors/cancellation discard the buffer. |
| 09.4b.2h | Nested property loops recursively validate descendants, share staged values across iterations and discard the whole run on failure. |
| 09.4b.2i | Fused variable kernels and supported ordered message-pass blocks compose with atomic staging; options/direction and arithmetic errors are checked. |
| 09.4b.2j | Conditional blocks honor compare/where semantics with shared masks, early input/operator validation and atomic rollback. |
| 09.4b.2k | Synchronous message passing reads fixed block input and installs buffered outputs together, preserving column order and outer atomic staging. |
| 09.4b.2l | Degree and incident-weight primitives honor selected topology, staged weights and checked input/output rules. |
| 09.4b.2m | Undirected triangle and k-core primitives use checked selected topology, corrected counting/peeling and atomic staging; directed variants reject explicitly. |
| 09.4b.2n | Property filters and ordering honor staged values, exact numeric order, deterministic ties and explicit validation. |
| 09.4b.2o–2q | Shared checked statistics, deterministic categories/owned histogram vectors, five neighbor reducers and public/optimizer lowering parity. |
| 09.4b.2r–2t | Checked expression operators/literals, scoped synchronous/async maps and deterministic selected label/copy transformations; opaque callbacks remain uncertified. |
| 09.4b.2u–2w | Stable isolated node/edge mask sampling and bounded map-key reservoirs with strict controls, selected identity validation and atomic publication. |
| 09.4b.2x–2z | Checked seeding, synchronous propagation and actual directed/undirected local modularity gains verified against independent full-objective moves. |
| 09.4b.2aa–2ac | Ordered bounded selector iteration, selected neighborhood expansion and consistent induced emission; legacy owner connections remain explicit. |
| 09.4b.2ad–2af | Recursive for-each property staging, complete child selector flattening and private merged/per-item owned output frames. |
| 09.4b.2ag–2ai | Checked staged-weight distance maps, loopless Yen node paths and isolated seeded edge-incidence walks. All eight temporal primitives are now complete under 30.1; broader pipeline work remains. |
| 09.4b.2aj–2al | Finite selected decay maps, ordered column parity and retained immutable snapshot builder selection with strict temporal controls. |
| 09.4b.2b | Preset/override precedence, canonical meta identity with semantic labels, explicit meta selectors and real external endpoint contraction. |
| 30.1 temporal family | All eight primitives complete: retained branch indexes, exact lifecycle/change windows, checked aggregation and failure-safe outputs. |



These are extensions and repairs to an already substantial graph engine. They do
not represent building its basic engine contract from scratch.

## Broader areas

| Area | Completed foundation | Still open |
| --- | --- | --- |
| Numerical core and architecture | Canonical matrix/array foundations, entity handles, many arithmetic/statistical/solver/factorization/sparse/operator and algorithm repairs, bounded release receipts. | Remaining promised derivative/composition domains, uncovered consumers and representative performance/memory/scale gates; broad numerical parents remain partial. |
| Mutation/publication | Checked mixed batches, ordinary Python defaults, property clocks, checkpoints, compound collapse and recent table/subgraph boundaries. | Remaining native default/infallible compatibility, mutable pool/space escapes, whole-pipeline boundaries and broader pipeline semantics. |
| Properties, state and history | f64 defaults, typed temporal properties, shared logical change records, retained snapshots and immutable read APIs. | Complete value lifecycle, effective-time reconstruction/validation, rewiring/revert, exact portable snapshots and portable pooled/meta contents. |
| Views and tables | Explicit pinned read views, frozen matrix/table exports, mapped writeback and checked independent materialization. | Migrate legacy connected reads and broader graph/table conversion adapters. Frozen BaseTable selections/projections and generic joins now retain source pins; direct/mixed source property writeback is checked. Generic joins, grouping, dedup and set operations share typed keys and stable ordering; row combinations retain source context, and concat rejects name collisions. TableArray reductions/group-key validation and lossless supplied-table flatten now share a Rust coordinator. All six specialized graph-table merges and federated domain naming now preserve attributes, domain-local reference maps, validation policy and source pins. Collection context now survives empty grouping/selections, schema transforms, callbacks and native joins. Broader graph/table conversions and broad table parents remain partial. |
| Storage, branches and schema | Checked journal/recovery foundations, checkpoint annotations, existing branch/identity behavior and explicit schema checks. | Full pooled retention, lifecycle/compaction/format migration, complete branch lifecycle, three-way merge, purge and schema evolution. |
| Queries, indexes and pipelines | Existing native filter/query/index/builder machinery and many repaired algorithm paths. | Consistent index lifecycle, pinned temporal query results, shared expression/execution boundaries, pipeline intermediates/history and complete algorithm certification. |
| Integration and service | Existing embedded engine and test/benchmark infrastructure. | Graphiti ingest/driver/provenance/retrieval remain deferred behind core; service concurrency, multi-user deployment and broad comparison/scale gates remain open. |

## Continue in this order

1. Finish the remaining selected-source/liveness and direction/weight domain
   conformance under 01.2 / 02.2 / 03.2 / 28.16. The legacy Subgraph path-helper
   defects are repaired; raw-history and alternate readers retain explicit limits.
2. Continue broader public/alternate-plan compatibility under 09.4b.2 / 30.1 /
   AR7.8. Canonical native child/provisional topology and ordinary/compiled aliases
   are complete; custom/streaming effects and A14.1 naming/cache policy remain.
3. Finish remaining property/schema/portable-reference contracts and conformance
   under 07.3 / 07.4 / 08.3. Preserve immutable group revisions and explicit rebuilds.
4. Address measured storage/analytics scale limits under 10.4 / 32.2 / 32.3; retain
   documented bounded measurements while A15 workload/budget decisions remain open.
5. Complete remaining algorithm scope, provenance and service/concurrency work
   within the expanded release target, without implying these broad parents close
   from a narrower successful fixture.
6. Keep release documentation, capability records and exact-source qualification
   synchronized after each completed component. The nine deferred retrieval and
   integration rows remain outside this release scope.

This order uses the existing checklist and workbook answers. Unresolved policy
questions stay in their corresponding appendix/checklist entries. See the latest
working handoff for the concrete next slice; historical blocks below are records.

## Current verification baseline

Latest collection-ownership slice (2026-10-25): **1,079 native tests passed, 51 ignored; 1,812 root
Python API tests passed, 1 skipped; 109 executable documentation examples passed;
strict all-target core Clippy passed.** The root Python gate excludes the unrelated
owner benchmark test and the separate legacy modules survey. Local release
receipts are bounded observations, not production throughput/memory guarantees.

A matched composer before/after comparison now measures the bulk-removal repair
(`bulk-removal-2026-10-25.md`); broader performance comparison remains follow-up
under the existing performance gates. As requested, implementation priorities continue
first; comparison must match workload, precision and history semantics and record
time, allocations, peak memory and retained-history growth.

The explicit nested-sampler child 09.4b.2ad is now complete alongside related
selector-output and owned-frame slices 09.4b.2ae/2af. This closes one unchecked
entry while adding two checked implementation slices. Standalone sampler
transactions and pinned view/source provenance remain open parent work.


### Native graph-table feature conversions — 2026-10-25

Completed native node/edge feature conversion and the existing f64/f32/i64 node
conveniences under 27.1/AR7.10. Fixed row-major layout, empty shape/name retention,
and strict ID validation through one GraphTable-owned implementation. Five new
native tests cover both domains, 32 shapes and conversion/ownership errors.

Latest gate: **1,084 native passed / 51 ignored; 1,812 root Python passed /
1 skipped; 109 executable docs passed; strict all-target Clippy passed**.
Evidence: `graph-table-feature-conformance-2026-10-25.md`; benchmark receipt:
`notes/benchmarks/graph-table-features-2026-10-25.json`.

No new checkbox rows: **191 checked / 77 unchecked**, including overlapping
parents and nine explicitly deferred entries. The feature-matrix conversion
family is closed; the broader graph/table reshaping and bundle adapter boundaries
remain under the existing parent.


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

## 2026-10-25 — Close agreed table facade; return to temporal core

27.1 and AR7.10 are complete against their fixed inventory. The owner accepted
explicit `to_subgraphs(by=...)` node-property groups returning immutable views;
native and Python implementations preserve table values and original identity,
sharing one frozen capture. Evidence: `graph-table-grouped-views-2026-10-25.md`.
**195 checked / 73 unchecked**, with no new checklist rows.

Execution correction: recent slices overemphasized adjacent facade/viz audits.
Prioritize usable core workflows: timed bulk mutation → reconstructed immutable
read → query/table → save/reopen. Incidental cleanup is taken only if it blocks
that workflow or resolves a demonstrated correctness/performance failure. Next
core slice is 16.2/16.3; this does not retire any original roadmap scope.

## 2026-10-25 — Effective-time vertical slice

16.3 is complete for precisely timed publication ancestry; 16.2 is partial with
working Graph/DurableGraph timestamp reconstruction, accepted-order corrections,
branch/head capture, optional recorded cutoff, immutable derived/table source
pins, ordinary typed properties and durable reopen. Read-side endpoint interval
validation is present; atomic write-side timeline validation remains the next
correctness priority. Pooled/group history, unset and merge/legacy boundaries
retain their original scopes. **196 checked / 72 unchecked**, no new rows.

Release baseline: 100k-node/99,999-edge/101-version replay about 147 ms median;
preparing owned immutable ancestry about 35 µs. This is full replay, not an index.
See `effective-time-read-slice-2026-10-25.md` and the machine-readable receipt.

Full gate before the final two native ownership/extreme-clock regressions:
1,169 native passed / 51 ignored; 1,899 root Python passed / 1 skipped;
136 executable documentation examples; strict all-target Clippy passed.
Final targeted/rebuilt checks are recorded with the completion gate below.

Completion gate: **1,171 native passed / 51 ignored; 1,900 root Python passed /
1 skipped; 136 executable documentation examples; strict all-target Clippy
passed**. Native/Python logs: /tmp/groggy-effective-native-final.log and
/tmp/groggy-effective-python-final.log; Clippy/build logs use effective-*-final.
Scoped rustfmt, Python stub AST parse and git diff --check passed. In-tree FFI
rebuild retains three unrelated pre-existing warnings. Owner benchmark changes
and untracked benchmark tests/receipts were excluded from staging and execution.

## 2026-10-25 — Atomic effective endpoint publication

Completed the write-side endpoint/lifetime requirement within 16.2. Checked
preparation rejects invalid complete effective intervals before allocation,
working-state changes or durable append. Retained removed edges participate in
retroactive node changes. A history-owned incremental lifecycle index avoids full
history replay for ordinary writes; property-only preparation skips topology
validation. Branch changes rebuild the selected ancestry; GC drops the cache.
Journal recovery prepares with original recorded clocks. Explicit timed topology
against unknown legacy lifetimes rejects; untimed legacy compatibility remains.

Current bounded release edge-publication costs: 2.2–6.7 µs median across 1k/100k
nodes and zero/1k prior property versions. These measure full checked publication,
not a prior-version speedup or high-degree/deep-lifetime/memory/FFI guarantee.
See `effective-topology-publication-2026-10-25.md` and its JSON receipt.

Gate: **1,178 native passed / 51 ignored; 1,903 root Python passed / 1 skipped;
136 executable documentation examples; strict all-target Clippy passed**. Three
additional rebuilt Python checks verify rejection/ID and identity reuse/durable
bytes after the full run. Scoped rustfmt and git diff --check passed. Existing
mixed timed scoped-write tests/docs now use explicit valid endpoint births;
separate tests retain the untimed legacy compatibility boundary. Owner benchmark
changes remain untouched and excluded from staging/test selection.

The count remains **196 checked / 72 open**: this removes a concrete 16.2 blocker
without adding rows or falsely closing the parent. Next core scope is property
unset/retained property history (11.2), followed by retained pooled/group reads
(12.2/16.2) and measured read indexing. Legacy/merge migration remains explicit.

## 2026-10-26 — Complete 16.2 effective-time contract

Closed 16.2 after implementing frozen source revisions/nested referents, typed
durable transfer/reopen/backup, explicit read-local legacy clocks and source
bindings, resolved first-parent merge replay, checked pooled-reference admission,
and cached selected-head event prefixes. Existing atomic endpoint checks remain.
No working values or second-resolution clocks are guessed for missing legacy data.
Known precise clocks/frozen sources reject overrides. See the full criteria and
scope boundaries in `effective-time-exit-review-2026-10-26.md`.

**197 checked / 71 open**, no new rows. Recounting the open categories gives 13 AR
entries and 58 numbered entries, including nine explicitly deferred entries;
the earlier category subtotal was stale even though the headline total was correct.
Property unset/coalescing is next under 11.2; owned/configuration-complete snapshots,
merge planning and storage checkpoints retain their existing parent requirements.

Release receipt distinguishes cold/warm reads: at 100k nodes/101 versions, about
155 ms cold index+reconstruction, 105 ms warm reconstruction and 0.4 µs warm empty
prefix. This is not O(1) full graph materialization or a production/RSS guarantee.

Gate: **1,184 native passed / 51 ignored; 1,913 root Python passed / 1 skipped;
139 executable documentation examples; strict all-target Clippy passed**. Scoped
rustfmt, stub AST parsing and git diff --check passed. In-tree FFI rebuild retains
three unrelated pre-existing warnings. Owner benchmark edits/test/receipt remain
untouched, unstaged and excluded from execution. Logs use /tmp/groggy-162-*-exit.

## 2026-10-26 — property history completed (11.2)

Closed the existing item, with no new rows: **198 checked / 70 open**. Explicit
unsets preserve null/absence through mixed scalar/bulk changes, schema validation,
timed replay, branch switching, immutable pins and durable reopen/backup. Fixed
scalar-after-bulk coalescing. All typed representations and retained references
remain readable; older assignment-only hashes/journal entries remain compatible.
See `property-history-exit-review-2026-10-26.md`. Next is 12.2 owned/configuration
snapshots and repeated-switch allocation, followed by native boundaries 09.4b.2.

## 2026-10-26 — exact owned snapshots completed (12.2)

Closed the existing full configuration / owned raw-pool transfer / repeated-switch
allocation inventory: **199 checked / 69 open**, no new rows. Full capture is
explicit; ordinary snapshots stay lightweight. All retained core storage/history
and counters restore into independent owners. Release 100k-node evidence shows
zero duplicate column growth through six switch pairs; reconstruction still has
substantial costs. See `owned-snapshot-exit-review-2026-10-26.md`. Next is the
whole-pipeline boundary under existing 09.4b.2; persistent archive/import stays 10.3.

### 2026-10-26 — measured reconstruction improvement

Followed the 12.2 benchmark to a quadratic membership scan. One membership set and
one removal filter preserve the old semantics and column bounds. Matched 100k-node
warm switch pairs improve from 1.554 s to 0.564 s, and owned capture from 566 ms
to 100 ms. See `recorded-membership-scaling-2026-10-26.md`. Counts remain
**199 checked / 69 open**; no scope or checklist rows added.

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

## Consolidated priority pass — 2026-10-26

[Priority slice record](priority-slices-2026-10-26.md) lists the seven implementation
commits including 16.2, final verification, measured costs and the fixed remaining
core inventory. Follow-on movement is **197/71 → 200/68**, closing existing 11.2,
12.2 and 14.1 while advancing native boundaries and history-only retention without
adding checklist rows. No additional owner answers were needed for these slices.

2026-10-26: 10.3 complete retained binary archive/existing-graph journal import is
closed; see `retained-archive-import-2026-10-26.md`. Current inventory 201/67.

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

## 2026-10-26 — real property compaction and explicit orphan reclamation

Existing 15.2/10.4 property maintenance is implemented: `Graph.optimize` is no
longer a no-op; `compact_pool` deduplicates exact portable values and remaps every
working index. Optional `reclaim_unreferenced=True` discards slots absent from
every retained delta before/after value and working mapping. `compact_storage`
performs the same operation with verified locked atomic baseline replacement.
History/pins/groups/inactive IDs/external reservations survive, with explicit
rejection of stale/dirty/foreign captures. Failure coverage includes five injected
phases for both policies and twelve process-death cases. Local receipts and limits:
`pool-compaction-2026-10-26.md`.

Raw entity/group reclamation, complete referent closure and identity release remain
15.1/15.2/06.3. No scheduling/Graphiti/service scope change or new checklist row.
Current inventory remains **201 checked / 67 open**.

## 2026-10-26 — actual physical journal verification

`DurableGraph.verify_storage` reads actual named-file bytes through the shared
recovery parser and verifies all retained transitions/current schema. It never
repairs a tail; incomplete/corrupt/changed sources block the owner until reopen.
Native/Python tests cover byte/semantic corruption, independent cursors/locks,
partial tails, changed paths and chunked baselines. Evidence, explicit audit costs
and limits: `storage-verification-2026-10-26.md`. Derived index/cache and service
diagnostics remain within the original 33.2 scope. No new checklist row.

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

## Merge publication closure — 2026-10-27

Existing 14.2 is complete: exact first-parent deltas, explicit typed conflict
resolution, effective clocks/topology, guarded two-parent publication, Python
writer bridge and delta-only durable replay. Verification: 1,369 native tests,
2,034 root Python tests, 181 executable documentation examples, strict all-target
Clippy and 23 serial real process-kill scenarios across merge/maintenance.
See `merge-publication-exit-review-2026-10-27.md` for boundaries and benchmarks.
No new checklist rows. Inventory: **206 checked / 62 open**.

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

## Verified Python build profile and compatibility remainder — 2026-10-27

This continuation verified an in-tree CPython 3.9.6 release extension, built with
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=0 and an explicit PYO3_PYTHON executable.
On macOS, the direct cargo rustc build also supplied -undefined dynamic_lookup
linker arguments; staging used an atomic file replacement. No wheel/package
installation was performed. Three existing FFI compiler warnings remain.

Building from python-groggy/ with its forced ABI3-forward-compatibility setting
exposed a configuration conflict with the direct PyDate/PyDateTime/PyDelta imports
in ffi/utils/temporal.rs. The verified build disables that setting. Aligning the
marshaller/build configuration and testing the declared Python-version matrix
remains existing 19.2/34.2 work; forward-ABI3 and newer Python compatibility are
not certified by these test totals. No checklist row or owner-policy question is
added. All six implementation slices are committed; inventory is 208/60.

## Transient index lifecycle exit — 2026-10-27

Owner A11.1 selected transient immutable secondary indexes with explicit rebuilding.
18.3 is now complete; 18.2 supplies named property/label/type/topology indexes but
retains specialized group/temporal interval and broader query integration work.
See `captured-query-indexes-2026-10-27.md` for APIs, tests, failure checks and bounded
release timings. Fixed inventory: **209 checked / 59 open**; no new rows.
