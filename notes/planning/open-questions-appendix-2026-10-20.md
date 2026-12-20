# Groggy open questions appendix - 2026-10-20

## Owner answer — path output, 2026-12-05

The owner selected zero-based path order by default, with cumulative weight
available explicitly for the same chosen path. Implemented by 4d5bffe5 through
native same-state preparation and one bulk attachment; see
[recorded decision](workbook-answers-2026-10-22.md#owner-answer--shortest-path-output-2026-12-05)
and [qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/path-output-scalar-closeout-2026-12-05.md). A14.1 naming is confirmed below;
A15 workload/service targets remain open.


## Owner answer — child topology scope, 2026-12-02

The owner explicitly accepted: each working child contains its original surviving
members plus its own newly created entities; sibling creations stay outside it.
Earlier returned views remain immutable. If an earlier child removes an entity
required by a later child, fail the whole atomic operation. This settles the
selection policy for 09.4b.2 / 30.1 / AR7.8. Its supported canonical
implementation is now complete in [working child topology](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/working-child-topology-2026-12-03.md);
remaining alternate/custom routes retain their explicit guards.
See [the recorded answer](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/standalone-durable-sampler-2026-12-02.md#owner-decision-for-the-next-topology-slice).


**Priority block — 2026-12-02:**
[Four completed core slices and policy closeout](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/priority-execution-block-2026-12-02.md):
seven retained-history producers, all 38 checked register forms with typed edge
results, retirement of the duplicate batch interpreter/private cache, and shared
atomic standalone sampler execution. Policy 30.2 is closed from the recorded A14.2 answer. Local gates pass **1,730 Rust /
4,021 Python / 309 examples**. Current inventory is **218 checked / 50 open**
(41 expanded-release rows, nine deferred); no stable row was added.

**Retained-history follow-up — 2026-12-02:**
[All seven history producers](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/portable-retained-history-2026-12-02.md) now use
immutable accepted records on durable workers, including nested loops/foreach.
Pending membership remains separate from retained values, Context heads and
snapshot/index provenance remain explicit, and computation alone adds no version.
Stable inventory remains **217 checked / 51 open** (42 core, nine deferred).
Remaining execution priorities are edge-aware registers/frontends and fixed-child/
provisional topology. Local gates pass **1,722 Rust / 3,881 Python / 307 examples**;
qualification and costs are recorded in the component note.

**Priority block — 2026-11-27:**
[Seven completed slices](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/priority-execution-block-2026-11-27.md) add thirteen more
portable native step implementations, checked min/mean normalization and reusable
CI evidence validation. Latest source passes **1,716 Rust / 3,753 Python / 306
examples**. Membership sharing improves measured readonly paths; raw write/RSS
trade-offs are retained. Stable counts remain **217 checked / 51 open** (42 core,
nine deferred); broad parents stay open for their listed remaining scope.

**Path primitive follow-up — 2026-11-27:**
[Selected shortest/Yen/walk steps](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/portable-path-primitives-2026-11-27.md) now share
immutable worker kernels, preserving native definitions. Six component checks
complete; **1,714 Rust / 3,706 Python / 306 examples** pass. Stable counts remain
**217 checked / 51 open**; seven owner-history producers remain explicit.

**Collection/foreach follow-up — 2026-11-27:**
[Portable immutable collections](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/portable-read-collections-2026-11-27.md) completes
four collection producers and recursively certified fixed foreach bodies on
workers. Six component checks complete; **1,712 Rust / 3,686 Python / 305 examples**
pass. Memory payload identity is preserved; child topology remains rejected.
Stable counts remain **217 checked / 51 open**.

**Checked normalization follow-up — 2026-11-27:**
[Signed minimum/mean normalization](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/checked-normalize-minmean-2026-11-27.md)
closes the two remaining normalization options in register-plan lowering. Six
component checks complete; gates pass **1,707 native / 3,657 Python / 304 examples**.
Stable counts remain **217 checked / 51 open**; edge registers remain open.

**Community/decay follow-up — 2026-11-27:**
[Portable community helpers and decay](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/portable-community-and-decay-2026-11-27.md)
completes four more selected read kernels, including ordered column producers.
Worker results match independent objectives/votes and memory/recovery. Local
gates pass **1,706 native / 3,641 Python tests / 304 examples**; six component
checks are complete and stable counts remain **217 checked / 51 open**.

**Edge-transform follow-up — 2026-11-27:**
[Portable edge-weight scaling](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/portable-edge-weight-scale-2026-11-27.md) completes
the attribute module's shared read inventory, with explicit factor/overflow
errors and preserved legacy value behavior. Six component checks are complete;
local gates pass **1,700 native / 3,612 Python tests / 303 examples**. Stable counts
remain **217 checked / 51 open**. Earlier [candidate CI](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/release-ci-evidence-2026-11-27.md)
is now fully recorded; its source boundary remains explicit.

**Priority block — 2026-11-25:**
[Seven completed slices](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/priority-execution-block-2026-11-25.md) cover aggregation,
message blocks, flow/immutable aliases, declarative expressions, filtering/order,
sampling masks and normalization safety. Their notes contain 42 completed
component checks; 19 additional step implementations now share memory/durable
execution. Latest local gates pass **1,695 native / 3,597 packaged Python tests /
302 documentation examples**. Stable counts remain **217 checked / 51 open**;
no new roadmap row was added. Qualification, measured costs and the remaining
execution priorities are summarized in the block note.

**Structural step follow-up — 2026-11-24:**
[Portable structural steps](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/portable-structural-steps-2026-11-24.md) completes the
five-step structural module's native-read inventory: weighted degree, incident
weight sums, triangle counts and k-core marking now join degree on the shared
memory/durable execution boundary. Existing semantics and rejection domains are
preserved. Six component checks are complete; broad counts remain **217 checked
/ 51 open**. Local gates pass **1,672 native tests / 3,458 Python tests / 295
examples**; qualification and remaining scope are recorded in the component note.


**Ordinary loop follow-up — 2026-11-24:**
[Ordinary loop portability](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/ordinary-loop-portability-2026-11-24.md) completes
recursive preparation and detached execution of certified step bodies, including
nested ordinary/register loops, pending updates, immutable captures and one
publication. Its six finite component checks are complete. Unported children,
other containers/frontends, edge registers and normalization options remain in
the existing open parents. Stable counts remain **217 checked / 51 open**;
A14/A15 remain unanswered. Local gates pass **1,670 native tests / 3,450
Python tests / 294 examples**; matched observations and remaining costs are
recorded in the component note.



**Topology execution follow-up — 2026-11-24:**
[checked topology plans](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/checked-topology-plans-2026-11-24.md) completes nine more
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
[shared immutable bindings and copy-on-write access](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/shared-numeric-bindings-2026-11-24.md)
reduce the measured register-copy cost while preserving public value kinds and
independent mutation. The same-workload samples and residual costs are recorded;
production budgets in A15 remain unanswered. This completes a bounded component
of existing 32.2/AR7.8, with no new roadmap row or policy decision.

**Numeric execution follow-up — 2026-11-24:**
[checked numeric plan lowering](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/checked-batch-lowering-2026-11-24.md) completes the
bounded numeric frontend migration and shares graph-independent kernels with
durable execution. The neighbor/in-place/fused follow-up is recorded above; portable ordinary
composition remains in the existing execution rows. A14 naming/cache and A15
production budgets are still unanswered; this implementation makes no new policy
choice for either.

**Implementation follow-up — 2026-11-24:**
[computed writeback and accepted topology edits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/durable-pipeline-writeback-2026-11-24.md)
now use the same checked durable boundary. Existing schema, time, identity and
cascade rules are preserved; no unanswered owner policy is resolved here.

**Implementation checkpoint — 2026-11-24:** supported durable step-builder
execution is complete with shared sealed kernels, detached preparation, one
journal acceptance and exact recovery. See
[finished component checks](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/durable-pipeline-execution-2026-11-24.md). Broader
execution/retention/service rows and unanswered A14/A15 policies remain open.
This implementation does not add an owner decision or change the fixed checklist
inventory.

Companion to the design workbook. Baseline: `c01f20d4`, branch `groggy-roadmap-2026-10-20`. The PDF has printable/fillable answer fields. Roadmap numbers below use the staged 1-34 list.

**Status (updated 2026-10-22):** owner answers and explicit clarifications are recorded below and in [the answer record](workbook-answers-2026-10-22.md). Unanswered choices and suggestions remain provisional. An accepted answer authorizes implementation; it does not mark that implementation complete. Existing owner decisions remain authoritative. Blank answers do not authorize a new direction. Core implementation can continue where accepted decisions already provide enough guidance.

## Reading order

A01-A06 cover storage/history dependencies; A07-A11 cover schema, merge, retention, views and indexing; A12-A15 cover algorithms, numerical behavior, pipelines and operating targets. A16 covers duplicate/retry policy; A17 is deferred Graphiti integration.

### Implementation priority while this workbook is being completed

See [the finish plan](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/roadmap-finish-priorities-2026-10-22.md) for per-task gates.
Prioritize **A01 and A03–A06** for upcoming state/history/temporal decisions,
then **A02 and A07–A11** for durable lifecycle, merge, retention, table and index
policies. A12–A13/A16 accompany relevant compatibility/verification work;
A14–A15 precede pipeline/service commitments; A17 stays behind core completion.
Module consolidation and accepted read/ownership/numerical correctness work can
continue now. This reading order does not supply answers or override established
choices; unanswered decision fields below remain unchanged.

## Established constraints

Immutable state-pinned views; stale writes conflict; one version per accepted checked batch; separate effective/recorded time; explicit optional recorded_by; inactive history retained until explicit purge; global identity; flexible properties with optional schema; one serialized writer first; undirected default; Neo4j/NetworkX comparison targets; Graphiti integration deferred behind core/numerical completion.

## Historical boundary at appendix creation

Checked writers and DurableGraph implement documented automatic publication and journal recovery. Legacy Graph calls still use manual grouping. Effective-time reconstruction, pooled/meta persistence, pinned ordinary subgraphs/tables, compact checkpoints and storage migration remain unfinished.

## A01 - Pooled references and retained content

Roadmap: 10, 12, 26 / AR1, AR4, AR6. Timing: NEXT CORE DEPENDENCY.

**Current code / problem:** Stored subgraphs currently retain sets of IDs. Removing a node or edge edits those stored sets, and switching state replaces the backing pool. The durable journal rejects pooled references because the referenced content cannot yet be recovered reliably.

**Already agreed:** Old views must remain immutable. Inactive IDs remain historically inspectable until explicit purge.

**Suggested direction (provisional):** Represent a stored subgraph as an immutable selection pinned to its source state. Retain the values and topology needed by that state. Distinguish this from making a detached, independent copy.

**Example:** A meta-node groups Ada and Lin at version 4. Removing Lin at version 5 must not rewrite what the group contained at version 4.

### A01.1 - When a grouped subgraph is edited explicitly, should the meta-node receive a new reference, or should a separate group identity link its successive immutable selections?

Suggested: a new reference per revision; add stable group identity only where useful.

Decision (2026-10-22): Confirmed: subnode/meta property edits target their own entities. Group membership/source-pin revisions receive new immutable references; old references remain readable.

### A01.2 - When a subgraph is copied into another graph, should copying include its retained source history, or materialize only the selected state?

Suggested: materialize the selected state by default; history transfer is explicit.

Decision (2026-10-22): Confirmed: materialize selected state by default; retained history transfer is explicit.

Notes / conditions: ____________________

Code / record context:

- `src/storage/pool.rs :: store_subgraph / update_stored_subgraphs_remove_node`
- `src/api/graph.rs :: reset_to_snapshot`

## A02 - Checkpoints and storage evolution

Roadmap: 10, 12, 33 / AR6. Timing: BEFORE COMPACT RECOVERY.

**Current code / problem:** The journal recovers accepted inline writes and full-history backups. Opening and backup verification replay the full log, so their cost grows with retained operations. There is no compact checkpoint or format migration tool yet.

**Already agreed:** Use versioned storage, an append-only log and periodic snapshots. A checkpoint is an explicit immutable state, distinct from accepting a mutation.

**Suggested direction (provisional):** Use a manifest naming verified checkpoint and log segments. Publish a new manifest only after its files are synced. Start with explicit checkpoints and a configurable scheduling policy; choose default thresholds from measured recovery cost.

**Example:** A graph with ten million small updates should not require replaying every update just to open its latest state.

### A02.1 - What recovery-time and temporary-disk budgets should set the checkpoint schedule on your first real machine?

Suggested: measure first; set an opening-time target and a maximum log budget.

Decision (2026-10-22): Measure opening/recovery time. Defer checkpoint schedule and mandatory budget thresholds until MVP/first use.

### A02.2 - For a storage-format upgrade, is a verified side-by-side conversion acceptable before switching the manifest, even if it temporarily needs a second copy?

Suggested: side-by-side conversion, preserving the original until verification succeeds.

Decision (2026-10-22): Confirmed: verified side-by-side conversion; preserve original until verified. Checkpoint compression is optional, not its definition.

Notes / conditions: ____________________

Code / record context:

- `src/storage/journal.rs :: open / backup`
- `docs/api/durable-storage.md :: Current limits`

## A03 - Migrating legacy writes and names

Roadmap: 9, 12, 19 / AR3, AR5. Timing: BEFORE CHANGING DEFAULT APIS.

**Current code / problem:** Graph.writer and DurableGraph provide checked automatic publication. Legacy Graph methods still accumulate dirty changes for manual commit. The old commit name therefore has different semantics from the intended explicit checkpoint operation.

**Already agreed:** One accepted batch creates one version. Keep compatibility while introducing clearer public language.

**Suggested direction (provisional):** Add explicit version/checkpoint/state-switch names first. Keep manual grouping behind the existing legacy API during a documented transition. Never make an existing infallible constructor silently hide a publication error.

**Example:** Existing code adds two nodes and then commits once. A default change could otherwise create three versions or change what commit means.

### A03.1 - Should automatic publication become the default only in a major release, or remain selected through a durable/checked graph type indefinitely?

Suggested: explicit checked API now; change defaults only with a documented major release.

Decision (2026-10-23): Migrate defaults now: ordinary mutations publish checked changes automatically; commit denotes an explicit checkpoint. Preserve atomic failure and visible errors.

### A03.2 - Which existing scripts, notebooks or downstream APIs must be included as compatibility fixtures before renaming commit and checkout?

Suggested: collect your real examples and test them before deprecating any names.

Decision (2026-10-22): Audit real examples/fixtures; proceed with terminology/API changes now. A03.1 now confirms migrating automatic-publication defaults.

Notes / conditions: ____________________

Code / record context:

- `src/api/writer.rs :: GraphWriter`
- `src/api/graph.rs :: commit / checkout_branch`

## A04 - Temporal conflicts and topology

Roadmap: 11, 16 / AR3. Timing: BEFORE EFFECTIVE-TIME READS.

**Current code / problem:** Automatic deltas already retain engine-recorded time and per-change effective times in signed Unix microseconds. Effective-time reconstruction is still missing. Several writes may claim the same key and effective timestamp, and topology can be backdated too.

**Already agreed:** Resolve one value per key at a time. recorded_by is an explicit optional query cutoff. Each result pins its branch/version and times.

**Suggested direction (provisional):** Break equal-effective-time ties by accepted version order, not wall-clock recorded time. Use half-open validity intervals. Require active endpoints for an edge in a reconstructed view; retain all contributing records for inspection.

**Example:** Version 8 says score=3 effective at T; version 9 corrects it to 4 at the same T. An as-known-at-version-8 view still shows 3.

### A04.1 - Should later accepted changes win at the same effective timestamp, including corrections submitted with an earlier effective time?

Suggested: later accepted version wins; an explicit recorded cutoff can reveal the earlier value.

Decision (2026-10-22): Confirmed: explicit effective-time mutation events; later accepted version wins same-key/effective-time ties. Reads/computation do not create changes.

### A04.2 - If an edge is effective before one endpoint exists, should ingestion reject that combination or retain it but hide the edge outside endpoint validity?

Suggested: retain the record and expose only topology with active endpoints; provide a diagnostic.

Decision (2026-10-22): Reject unsupported endpoint validity, overriding the retain-and-hide suggestion. Validate proposed timelines atomically.

Notes / conditions: ____________________

Code / record context:

- `src/api/graph/publication.rs :: batch_publication_at`
- `src/temporal/snapshot.rs`

## A05 - Unset, null and deletion timelines

Roadmap: 7, 11, 16. Timing: BEFORE PROPERTY-HISTORY COMPLETION.

**Current code / problem:** Snapshots distinguish a present null from an absent property. Full unset operations and temporal deletion rules still need completion. Removing a graph entity and permanently purging its retained history are different operations.

**Already agreed:** Null is a value. Absence means no property assignment. Retained historical records are not implicitly erased by deletion.

**Suggested direction (provisional):** Record SetProperty and UnsetProperty separately. Let unset end an assignment from its effective time forward. Keep entity deactivation independent of property history, and require an explicit restore operation to reactivate an identity.

**Example:** A score is 5 at T1, explicitly null at T2, and unset at T3. These are three different observable states.

### A05.1 - After an unset at T3, should the key remain absent until another assignment, rather than falling back to its earlier value?

Suggested: absence persists until another set; never silently resurrect an old value.

Decision (2026-10-22): Confirmed: remain absent until another explicit assignment.

### A05.2 - When an entity is explicitly restored, should its previous properties return automatically, or must the caller choose a retained state/payload?

Suggested: restore from an explicit retained state, with an optional patch.

Decision (2026-10-23): Require an explicit retained state when restoring an entity. This corrects the earlier provisional default-restoration interpretation.

Notes / conditions: ____________________

Code / record context:

- `src/utils/strategies.rs :: create_change_set_resolved`
- `src/state/history.rs :: Delta`

## A06 - Native temporal types and precision

Roadmap: 7, 29. Timing: BEFORE FINAL PROPERTY FORMAT.

**Current code / problem:** Current integer properties are i64; floating properties and vectors are f32. The value bridge and journal preserve existing inline logical types. Native dates, times and durations, plus wider numeric types, remain unfinished.

**Already agreed:** Property values carry their type. Flexible mode permits type changes; enforced schema may constrain them.

**Suggested direction (provisional):** Keep existing values stable. Add explicit f64 and native temporal constructors if required. Separate UTC instants, local calendar dates and durations; encode them with distinct versioned tags rather than guessing from strings.

**Example:** A calendar birthday is not an instant in UTC. A numerical decomposition may need f64 even when stored embeddings use f32.

### A06.1 - Which first-class temporal types are essential for the next core release: UTC instant, date, local datetime, timezone-aware datetime, duration?

Suggested: UTC instant, calendar date and duration first; add local/timezone types with precise rules.

Decision (2026-10-22): Confirmed suggestion: UTC instant, calendar date and duration first; distinct typed/versioned representations.

Implementation (2026-10-23): 07.3b complete with exact microseconds, UTC normalization, distinct native types, typed schemas and lossless history/export/journal round trips. See [implementation record](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-10/temporal-properties-2026-10-23.md) for domains and verification.

### A06.2 - Should ordinary Python floats continue mapping to f32 for compatibility, with an explicit f64 constructor, or change default in a major release?

Suggested: preserve f32 compatibility and expose f64 explicitly before changing defaults.

Decision (2026-10-22): Confirmed: change ordinary Python float default to f64. Preserve existing typed data during migration; see answer record for memory discussion.

Notes / conditions: ____________________

Code / record context:

- `src/types.rs :: AttrValue`
- `src/storage/value_codec.rs :: StoredValue`

## A07 - Schema evolution across branches

Roadmap: 8, 10, 14. Timing: BEFORE ONTOLOGY MIGRATION.

**Current code / problem:** DurableGraph has a persisted global schema revision. A branch switch is checked against the current installed policy. Older branch data can therefore fail a policy introduced after that branch was created.

**Already agreed:** Schema is opt-in; flexible mode remains available. All matching labels apply. Semantic labels are independent of base/meta identity.

**Suggested direction (provisional):** Keep the current installed policy as the write gate, while recording migration provenance. Offer an explicit historical schema audit separately from enforcement. Never silently rewrite an old branch to fit a new policy.

**Example:** A new policy requires a name. A historical branch contains unnamed nodes and cannot currently become the working head under that policy.

### A07.1 - Should branches eventually carry their own schema revision, or should one installed graph-wide policy continue governing all working heads?

Suggested: retain a global write policy initially; add branch schema identity only with a concrete need.

Decision (2026-12-08): Confirmed owner answer: keep one installed graph-wide policy for 0.6.0. Branch-specific schema policies are explicitly deferred beyond 0.6.0 and retained as future work. Explicit compatible migration stages remain the write path; historical states remain readable. An incompatible working branch switch requires explicitly installing a compatible policy. This supersedes the tentative 2026-10-22 answer; remaining 08.3 implementation checks are not marked complete by this decision.

### A07.2 - When a migration cannot validate a whole graph, should it remain unpublished until complete, or use explicitly named intermediate compatible revisions?

Suggested: explicit compatible migration stages, each atomic and separately recorded.

Decision (2026-10-22): Confirmed: explicit compatible migration stages, each atomic and recorded.

Notes / conditions: ____________________

Code / record context:

- `src/storage/journal.rs :: set_schema / checkout_branch`
- `src/api/graph/schema.rs :: check_schema_at`

## A08 - Rewiring and merge conflict rules

Roadmap: 4, 13, 14. Timing: BEFORE REVERT AND THREE-WAY MERGE.

**Current code / problem:** Edge IDs preserve parallel instances. Ordinary edge upsert rejects changed endpoints. State diff is implemented, but explicit rewiring and three-way merge are not complete. Merge needs deterministic conflict boundaries.

**Already agreed:** Parallel facts may coexist. Caller-selected resolution governs conflicts; old recorded values remain inspectable.

**Suggested direction (provisional):** Use a dedicated RewireEdge event preserving edge ID. Merge independent property keys automatically, report competing writes to the same key, and treat delete/edit or incompatible rewires as conflicts. Record the chosen resolution.

**Example:** One branch rewires edge 7; another changes its weight. These can combine if both endpoint and schema rules remain valid.

### A08.1 - If two branches rewire the same undirected edge to reversed but equivalent endpoints, should merge coalesce them or report a stored-orientation conflict?

Suggested: coalesce equivalent undirected endpoints; directed endpoint order remains significant.

Decision: ____________________

### A08.2 - Should independently edited properties on the same entity merge automatically, with conflicts limited to overlapping fields and lifecycle changes?

Suggested: merge disjoint keys; report delete/edit, same-key and incompatible topology conflicts.

Decision: ____________________

Notes / conditions: ____________________

Code / record context:

- `src/api/graph/identity.rs :: edge upserts`
- `src/state/history.rs :: CommitDiff / Delta`

## A09 - Retention, purge and audit policy

Roadmap: 15, 33 / AR1, AR6. Timing: BEFORE DESTRUCTIVE MAINTENANCE.

**Current code / problem:** Identity aliases and allocated IDs remain reserved. Full-journal backups retain history. Compaction and garbage collection are not finished; removing a branch name alone does not define which storage may safely be reclaimed.

**Already agreed:** Deletion and purge are explicit separate operations. Retained branches, states and views must keep their referenced history.

**Suggested direction (provisional):** Trace reachability from branches, named checkpoints and active readers. Use a previewable purge plan, a grace period and verified replacement segments. Never reclaim referenced content as an incidental side effect of optimization.

**Example:** Deleting a branch must not remove a shared ancestor or data still needed by an open immutable view.

### A09.1 - Should named checkpoints or a separate audit pin keep history even after all branch names referencing it are deleted?

Suggested: named checkpoints pin history; optional explicit audit pins use the same retention mechanism.

Decision (2026-10-23): No extra permanent checkpoint/audit pins. Purge remains explicit and must preserve shared branches and open immutable views.

### A09.2 - What grace period and backup requirement should protect an explicit destructive purge, and should strict audit retention be an optional graph policy?

Suggested: configurable grace period and an optional strict audit policy; preview the affected states.

Decision (2026-10-23): No mandatory grace period or backup. Explicit purge must preserve shared branches and open immutable views. Current scope is a data science library, with production retention policies deferred.

Implementation (2026-10-26): `preview_purge`/`purge_unreferenced` now implement this
policy across entities, properties, group registrations and external names, with
all retained owner roots, immutable payload preservation and verified durable
replacement. History pruning remains separate; no new policy decision is needed.
See `retained-purge-2026-10-26.md` for gates and explicit cost/platform limits.

Notes / conditions: ____________________

Code / record context:

- `src/state/ref_manager.rs`
- `src/api/graph.rs :: gc_history / optimize`

## A10 - Table identity and explicit writeback

Roadmap: 26, 27 / AR4. Timing: BEFORE CONNECTED TABLE MIGRATION.

**Current code / problem:** Ordinary subgraphs retain IDs but can read live parent values; graph tables currently materialize columns. Joins can duplicate one source entity across several rows. Writing such a result needs a clear mapping back to graph identity.

**Already agreed:** Views are immutable and state-pinned. A join is a result until an explicit write. Stale writes conflict and successful writes produce a new state.

**Suggested direction (provisional):** Carry hidden source identity and state pins through table operations. Write back only unambiguous editable property columns. Keep topology edits on explicit graph operations. Require an explicit rule when rows map repeatedly to one target.

**Example:** Joining a person to three facts produces three rows for the same node. Assigning three different ages cannot be an implicit last-row-wins update.

### A10.1 - Should ambiguous or aggregated join results reject writeback unless the caller supplies an explicit target mapping or reduction?

Suggested: reject ambiguous writeback; allow explicit mapping/reduction with validation.

Decision (2026-10-22): Conditional yes: reject repeated-target/aggregated ambiguity without explicit mapping/reduction. Joins duplicate rows, not graph entities; see answer record.

### A10.2 - Should a table writeback be able to update nodes and edges together in one mixed batch, or should each source kind require a separate command?

Suggested: allow one mixed atomic writeback when every row has an unambiguous source identity.

Decision (2026-10-22): Confirmed: one mixed atomic node/edge writeback batch.

Notes / conditions: ____________________

Code / record context:

- `src/subgraphs/subgraph.rs`
- `src/storage/table/base.rs`

## A11 - Indexes and explicit rebuild control

Roadmap: 18, 32 / AR2. Timing: BEFORE SECONDARY INDEXES.

**Current code / problem:** Managed external identities remain durable. Explicit GraphQueryIndex now provides frozen global/selected property equality/range, label/type, endpoint/incidence and temporal-property queries. Ordinary Graph scan selection remains supported. EffectiveTimeIndex now provides retained effective event windows, structural activation and exact property-value/absence intervals, with explicit recorded cutoffs (2026-10-28). GroupMembershipIndex completes retained membership, nested revision links and selected root reverse references (2026-10-28). The fixed 18.2 family inventory is complete; broader legacy query migration remains 21.2.

**Already agreed:** Indexes are global rather than per label by default. **Owner decision 2026-10-27:** keep secondary indexes transient and rebuild explicitly. The prior incremental-publication/recovery suggestion below is superseded; it is not an accepted policy.

**Suggested direction (provisional):** Maintain declared indexes incrementally at publication. Keep user-requested rebuild distinct from cold recovery. An absent or unusable optional index should have explicit status and a correct scan fallback, never silently return incomplete results.

**Example:** An optional score index is missing after restore. Results must stay correct even if the engine scans until you explicitly rebuild it.

### A11.1 - Does the explicit-rebuild rule allow automatic restoration of persisted index state during open, while leaving any full reindex operation manual?

Suggested (superseded): restore/replay is automatic; deliberate full reindexing remains explicit.

Decision (2026-10-27): Keep indexes transient; rebuild explicitly. An immutable captured index remains readable after changes/owner closure. New working state or reopened storage requires an explicit capture/build; no persisted secondary-index definitions or automatic replay/rebuild. Managed external-ID reservations keep their separate durable contract.

### A11.2 - When an optional index is unavailable, should queries fall back to scans with an explain flag, or fail unless the caller opts into a scan?

Suggested: correct scan fallback with inspectable execution status and an optional require-index mode.

Decision (2026-10-22): Fail when the requested index is unavailable; scanning must be explicitly selected, not a silent fallback.

Notes / conditions: ____________________

Code / record context:

- `src/api/graph/identity.rs :: ExternalIdentityIndex`
- `src/query/query.rs; src/temporal/index.rs`

## A12 - Traversal and algorithm edge cases

Roadmap: 3, 21, 28 / AR2. Timing: DURING CORE ALGORITHM AUDIT.

**Current code / problem:** Core direction and parallel-edge paths have repairs. Individual algorithms still need complete rules for self-loops, ties, components and weight domains. A general undirected default does not settle each directed algorithm definition.

**Already agreed:** Keep the basic algorithm set as core. Preserve edge-instance identity and pin results to selected state. Dijkstra requires nonnegative weights.

**Suggested direction (provisional):** Use explicit weak/strong component methods for directed graphs. Count an undirected self-loop twice for degree but once in edge iteration. Resolve equally weighted path ties by a documented deterministic rule, without merging parallel edges.

**Example:** A directed A-to-B edge places the nodes in one weak component but two strongly connected components.

### A12.1 - Should an ambiguous directed components call require a weak/strong mode, or preserve a documented legacy default and add explicit methods?

Suggested: preserve compatibility with a clear default and add explicit weak/strong names.

Decision (2026-10-22): Confirmed suggestion: retain a documented compatibility default and add explicit weak/strong modes.

### A12.2 - Should shortest-path APIs return one deterministic optimum by default, with all equal optima available only through a separately bounded operation?

Suggested: one deterministic path by default; all-path enumeration requires caller bounds.

Decision (2026-10-22): Confirmed: one deterministic optimum by default; all-optima enumeration is separate and bounded.

Notes / conditions: ____________________

Code / record context:

- `src/query/traversal.rs`
- `src/algorithms/mod.rs; src/state/topology/csr.rs`

## A13 - Numerical shapes, sparse data and errors

Roadmap: 29. Timing: BEFORE NUMERICAL COMPLETION CLAIMS.

**Current code / problem:** Groggy has substantial array and matrix code. The roadmap identifies placeholder or incorrect identity, axis standard deviation, eigendecomposition and SVD behavior. CSR graph adjacency is not yet a full sparse numerical contract.

**Already agreed:** Complete Groggy's existing numerical design, using in-house implementations. NumPy API parity and Graphiti vector search are not the immediate goal.

**Suggested direction (provisional):** Specify shape/dtype rules per operation, accumulate sensitive reductions in f64, and expose convergence/unsupported-domain errors. Keep sparse-to-dense conversion explicit and test mathematical reconstruction/residuals against trusted references.

**Example:** Broadcasting two differently sized vectors or accidentally densifying a huge sparse matrix must not succeed with an unexplained shape or memory cost.

### A13.1 - Should the first repaired numerical release require exact-shape elementwise inputs plus explicit scalar operations, adding broader broadcasting only where already promised?

Suggested: exact shapes and explicit scalars first; preserve any verified existing broadcast promises.

Decision (2026-12-08): Confirmed: preserve verified existing shape/scalar/broadcast behavior and reject unsupported combinations explicitly. Broader automatic broadcasting is deferred beyond 0.6.0.

### A13.2 - What precision guarantees are essential: f64 computation/output support, per-operation tolerances, and explicit errors for nonconvergence or unsupported matrix domains?

Suggested: explicit f64 support, documented tolerances and residual-based verification; no placeholder answers.

Decision (2026-10-22): Confirmed f64 floating-point defaults/support (“S64/X64” clarified as f64); keep explicit errors and tolerance/residual verification.

Notes / conditions: ____________________

Code / record context:

- `src/storage/matrix/matrix_core.rs :: std_axis / svd / eigenvalue_decomposition`
- `src/storage/array/base_array.rs`

## A14 - Pipeline results, naming and caching

Roadmap: 30 / AR5. Timing: AFTER PRIMITIVE REPAIRS.

**Current code / problem:** The pipeline/builder already exists. Nine typed captured graph/table read stages and explicit named outputs now use its native interpreter, with local/outer atomic output rollback and preserved source provenance (`typed-pipeline-values-2026-11-11.md`). Explicit immutable selected pending captures, including graph/table reads after staged removals, are also implemented (`staged-graph-capture-2026-11-12.md`). Existing-edge endpoint revisions and captured degree-table computation are also implemented (`pipeline-endpoint-revisions-2026-11-12.md`, `captured-pipeline-degrees-2026-11-12.md`). Subsequent supported additions/topology and generated naming are implemented in the current priority ledgers; broader frontend/effect contracts and persistent-cache policy remain open. A14.1 naming is confirmed below. A14.2 already confirms transient runs by default; it is not an unanswered policy.

**Already agreed:** Pin each run to an input state. Keep pipeline execution on the corrected core and numerical operations.

**Suggested direction (provisional):** Give a run a typed result map and inspectable plan. Cache pure stages by graph/state, operation, parameters and implementation version. Keep recording run provenance opt-in so an ordinary read does not mutate its own input graph.

**Example:** Running a path analysis twice on state 12 can reuse a result. Running it on state 13 cannot reuse a state-12 answer as if it were current.

### A14.1 - Should pipeline intermediates be explicitly named typed values, or should names be optional labels over generated stable stage identifiers?

Suggested: generated stable stage IDs with optional readable names and typed outputs.

Decision (2026-12-05): Confirmed by the owner. Generated stable stage IDs, optional
readable names and typed outputs; naming every intermediate is not required.
Bounded implementation: [stage identity and edge insertion](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/stage-identity-edge-insertion-2026-12-05.md). This answer does not choose persistent
caching or require matching IDs across independently rebuilt plans.

Implementation: generated IDs use a shared monotonic allocator and survive IR
rebuilding/lowering. Nested/imported IDs are reserved before allocation; optional
labels and captured body identities are retained. Plan clones own their node
payloads. Wider pipeline and persistent cache contracts remain open under 30.1.

### A14.2 - Should a run be transient by default, with explicit persist-result/provenance operations rather than automatically creating history entities?

Suggested: transient by default; persisting results or provenance is explicit.

Decision (2026-10-22): Confirmed: transient runs by default; result/provenance persistence is explicit.

Notes / conditions: ____________________

Code / record context:

- `src/algorithms/builder.rs`
- `src/algorithms/pipeline.rs`

## A15 - Scale targets and service boundaries

Roadmap: 32, 33. Timing: BEFORE SCALE AND MULTIUSER CLAIMS.

**Current code / problem:** The ambition ranges from small graphs to a billion entities. DurableGraph currently has one OS writer lock and replay-based recovery; Python holds the GIL during I/O. Multiuser service coordination is still future work.

**Already agreed:** Support embedded use and a service wrapper. Begin with one serialized writer per graph and immutable snapshot readers.

**Suggested direction (provisional):** Pick one real machine and workload first. Measure ingest rate, p50/p95 retrieval latency, resident memory, retained history size and restart time. Expose queue limits and conflicts at the service boundary; keep core identity separate from user authentication.

**Example:** One million nodes with 384-component f32 vectors already need about 1.54 GB for vector payloads alone, before edges, history or indexes.

### A15.1 - What first benchmark fixture should we optimize for: node/edge counts, properties, vector dimensions, history depth, RAM and storage device?

Suggested: start with a measured million-node tier, plus tiny and stress fixtures; set budgets from your hardware.

Decision (2026-10-22): Add compute elapsed time and end-to-end wall time; label CPU time separately. Reuse the existing algorithm time/memory comparison scripts before adding infrastructure (owner clarification 2026-12-08). Current newer harness measures timing, not memory; older RSS samples are not peak measurements. Exact application workload/hardware/budgets remain open.

### A15.2 - Which limits should the first service enforce: maximum queued writes, timeout/cancellation rules, graph access boundaries and acceptable stale-read behavior?

Suggested: serialized bounded write queue, explicit timeouts, state-pinned reads and authorization in the wrapper.

Decision (2026-12-08): Embedded-first 0.6.0; multi-client service scheduling/isolation/deployment is deferred. Specific queue/timeouts/access policies remain future service decisions. Existing embedded guards and pinned reads remain required.

Notes / conditions: ____________________

Code / record context:

- `src/storage/journal.rs :: DurableGraph`
- `src/utils/config.rs`

## A16 - Duplicate inputs and retry identity

Roadmap: 5, 6, 9, 10. Timing: POLICY REVIEW / RETRY DESIGN.

**Current code / problem:** Current bulk setters and managed upserts reject duplicate targets within one call, even if repeated payloads match. That is a recorded implementation policy for review. A synced batch can also survive a crash before the caller receives its acknowledgement.

**Already agreed:** Invalid batches fail atomically. Separate identical managed upsert calls are idempotent. A missing acknowledgement does not prove that a durable write was rejected.

**Suggested direction (provisional):** Keep duplicate assignments within a batch as explicit errors; offer caller-side normalization separately. For mixed-write retry safety, consider an optional graph-scoped request key whose original result is returned on identical replay and whose reuse with different contents fails.

**Example:** Two rows assign different scores to node 7 in one batch. Separately, a network retry repeats an already accepted add-node batch after its reply was lost.

### A16.1 - Should bulk setters and upserts keep rejecting duplicate targets inside one call, or coalesce identical repeated assignments under an explicit option?

Suggested: reject by default; any coalescing is explicit and conflicting values still fail.

Decision (2026-10-22): Recorded interpretation: reject duplicates by default; coalescing identical repeats is explicit and conflicts still fail.

### A16.2 - Should generic mixed batches gain an explicit durable request key for safe retries, or should callers reconcile accepted state and external IDs themselves?

Suggested: optional graph-scoped request key with payload checking and replay of the original result.

Decision (2026-12-08): Confirmed: optional graph-scoped request IDs; identical retries return the original result and reuse with different contents rejects. Implementation, payload identity and retention/recovery details remain work under 09.4 / 10.4; this answer does not claim availability.

Implementation (2026-12-13): available on durable mixed `apply_batch` and its writer at `0a0ca70f`. Canonical versioned typed payloads, same-frame result recovery, conflicting reuse rejection, checkpoint/compaction/backup retention and explicit `forget_request` are qualified. Graph-only exports and other mutation entry points have distinct boundaries. [API](../../docs/api/durable-request-receipts.md) / [finite exit and receipts](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/durable-request-receipts-2026-12-13.md). The broader 10.4 parent remains partial; the owner decision itself is unchanged.

Notes / conditions: ____________________

Code / record context:

- `src/api/batch.rs :: GraphBatch preparation`
- `src/storage/journal.rs :: apply_batch_with_schema`

## A17 - Deferred Graphiti compatibility

Roadmap: 17, 20, 22-25. Timing: DEFERRED - NOT A CORE BLOCKER.

**Current code / problem:** Graphiti ingest, its driver and lexical/vector/hybrid retrieval are deferred until the Groggy core is ready. A compatibility target and lossless interchange fixture have not been selected. These questions are parked for later.

**Already agreed:** Keep raw evidence/provenance, support multiple embeddings under named attributes, start vector retrieval with exact search, and prefer operation interfaces over a Cypher translator.

**Suggested direction (provisional):** Freeze a specific Graphiti release only when integration work begins. Define a lossless fixture for episodes, entities, facts, IDs, groups, times and embeddings; then test idempotent ingest and explicit unsupported-operation errors.

**Example:** A corrected fact must preserve its earlier evidence and recorded/effective history rather than disappear during adapter translation.

### A17.1 - When integration resumes, which Graphiti release and representative ingest/search fixture should define the compatibility target?

Suggested: pin a released version at integration start and run its actual operation tests.

Decision (2026-10-22): Use a synthetic documented test example initially; select the real use case/release later. Graphiti remains deferred.

### A17.2 - What adapter-level identity rule distinguishes correcting an existing fact from adding a parallel fact, especially when its endpoints change?

Suggested: preserve explicit source fact IDs; endpoint changes require a declared correction or a new identity.

Decision: ____________________

Notes / conditions: ____________________

Code / record context:

- `notes/planning/graph-engine-implementation-roadmap.md :: deferred items`
- `notes/planning/graph-engine-design-responses-2026-10-20.md :: integration sequencing`

## Source records

- [Implementation roadmap](graph-engine-implementation-roadmap.md)

- [Owner answers and accepted recommendations](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-10/graph-engine-design-responses-2026-10-20.md)

- [Durable-storage guarantees and limits](../../docs/api/durable-storage.md)

The earlier decision record is chronological. Later implementation entries supersede earlier statements about what is still missing. The old focused-follow-up questions are not all still open. This appendix does not reopen the already accepted versioning, immutable-view or recorded-time model.

## GraphTable decisions confirmed — 2026-10-25

The owner confirmed internal-edge node subsets, separate node/edge shapes with
rectangular work through components, and to_nodes/to_edges returning table
components. These are implemented; see `graph-table-decisions-2026-10-25.md`.
The separate to_subgraphs grouping/ownership question was confirmed again on
2026-10-26: views grouped by a caller-supplied column. This is implemented by
`GraphTable.to_subgraphs(by=..., directed=...)`; see
`graph-table-grouped-views-2026-10-25.md`. It returns immutable views with internal
edges, preserving IDs and one frozen source capture. The field is required; missing
columns reject. Earlier workbook answers and unanswered schema/merge/index/service
choices stay as recorded.

## Owner decision: explicit restoration modes — 2026-10-27 (13.3)

The owner requested one restoration API instead of a separate revert_to_state
method and approved requiring an explicit mode. `restore_state(target,
mode="tracked")` publishes one new exact delta on the current branch, preserving
history, with explicit effective timestamps or one engine-clock default.
`mode="switch"` selects the retained state without publication. There is no default
mode. The target is not an implicit permanent audit/history pin; A09 remains in
force. The tracked version has the old current state as its sole parent.

A data-identical explicit tracked action still records one version with an empty
delta. Switch of an already-selected clean state is a no-op. Switch accepts no
change timestamps. This section supersedes the earlier pending tracked-revert
question and earlier reference-only restore signatures; existing history semantics
and explicit checkpoints are unchanged. Details: `docs/api/state-restoration.md`.

## Core provenance link decision — 2026-12-08 / 17.1

**Accepted:** each evidence link carries both stable node/edge fact identity and
the exact pinned fact version supported by that source. Later edits do not retarget
old evidence. This answers the core link question; it does not choose an external
adapter contract or close 17.1/17.2. See the
[finite provenance exit](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/provenance-exit-inventory-2026-12-08.md). Implementation
must preserve identity through explicit renames and distinguish independent owner
namespaces. Reserved identity aliases, frozen property names and source revision
IDs have different roles. No automatic recorded_by, read publication, permanent
audit pins or implicit retention policy is added.
