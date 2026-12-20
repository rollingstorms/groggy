# Owner-approved release split — 2026-12-15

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

The owner approved separating a dependable implemented core in **0.6.0** from
further hardening in **0.6.1**. This supersedes the earlier requirement to finish
all 29 then-in-scope broad rows before 0.6.0. The original vision, stable checklist
IDs, existing implementation and previously approved deferrals remain intact.
This decision changes release allocation; it completes no implementation row.

## Retained source/corpus hardening — 2026-12-18

[Current qualification](history/2026-12/frozen-source-typed-values-2026-12-18.md) completes bounded
retained workload/source components at b6742b0f, preserving old IDs/readers and
the same finite release gates/allocation. Both gains and small-call variation are
retained. No broader parent closure, new feature deferral or budget is implied.

## Typed archive hardening — 2026-12-17

[Typed pool/history payloads](history/2026-12/archive-typed-values-2026-12-17.md) are qualified
at bf8cff6a with lower measured requested peaks and scoped process-RSS results.
The same finite 0.6.0 gates, complete original vision and approved allocation
remain. No new gate, feature deferral or broad parent closure is implied.

## Subsequent compatible hardening — 2026-12-17

[Two archive-validation copy removals](history/2026-12/archive-validation-memory-2026-12-17.md)
are qualified at 8f971e98 within the same four finite gates. The paired results
retain mixed peak-RSS outcomes and larger-scale limits. This does not add a
release gate, alter the approved allocation, retire a feature or close a broader
parent. The original decision and initial estimate below remain historical.

## Implementation checkpoint — 2026-12-16

The [current release status](../../RELEASE_STATUS.md) records bounded exits for
all four implemented-core gates at qualified source dc5447d5. This is subsequent
implementation/qualification evidence; the original owner decision, row allocation
and initial planning estimate below remain unchanged historical records. Broad
original-vision parents stay open. The candidate is unreleased; final review and
publication remain explicit actions, and new runtime changes need requalification.

## Release rule and supported surface

**A known incorrect result, broken immutable read, partial rejected mutation,
unsafe ownership or lost saved data in a supported path blocks 0.6.0.** A parent
row's follow-up allocation never exempts such a defect. Fix material regressions
in the supported application workflow before release as well.

Freeze the 0.6.0 supported surface using the current
[capability matrix](../../docs/api/capability-matrix.md), linked method/domain
contracts and release examples. Partial families retain their explicitly supported
subsets. Ordinary documented entry points advertised as working belong to this
surface even when their implementation lies outside a central registry. Do not
silently drop an existing working API, weaken a guarantee, or reclassify an
advertised path as unsupported merely to pass a release gate. Previously explicit
unsupported/deferred capabilities retain their documented rejection behavior.

The current numerical array, matrix and decomposition exits stay completed.
The new split does not reopen them or require NumPy parity. Supported operations
still require correct results, types and ownership.

0.6.1 targets compatible fixes, wider certification, performance improvements and
internal consolidation. New algorithms or substantial custom/streaming pipeline
capabilities belong to an unscheduled later feature release. This does not assign
a version or deadline to previously deferred features.

## 0.6.0 release gates

These gates are separate from the full-vision checkboxes. Each needs a finite
supported-entry-point inventory and evidence on the final candidate. Passing a
release gate does not mark its broader parent complete.

| Gate | Required exit | Existing rows / evidence |
| --- | --- | --- |
| Public read consistency | Finish the four related-entity adapters below. Verify current/retained membership, properties, direction and snapshot lifetime on supported graph/query/table/algorithm paths. Preserve explicit live APIs and retained-history inspection. | 01.2, 02.2, 03.2, 19.2, 28.15, 28.16, AR1, AR2, AR7.11; current captured-reader and algorithm suites |
| Mutation, execution and ownership | Supported ordinary/bulk/meta/table writes and advertised pipeline routes use checked acceptance, timestamps, atomic rejection and safe ownership. Invalid input must preserve graph values, outputs and ID allocation. Already unsupported effects remain guarded. | 05.3, 09.4b, 09.4b.2, 30.1, AR3, AR7.8, AR7.11; current memory/durable execution and ownership suites |
| Supported storage and workflow baseline | Verify archive/journal save/reopen/recovery, retained properties/IDs/deltas, backup and integrity within the documented platform/format domain. Reuse the existing application workflow and benchmark scripts to check functionality and material regressions. Record sizes, payload/history scope and first/repeated read costs. | 10.4, 31.4, 32.1, 32.2, 33.2, AR6; current recovery/failure/workflow receipts |
| Documentation and release artifacts | Reconcile supported APIs and limitations, snapshot/write semantics, storage/platform bounds, examples, migration notes and release notes. Qualify the final candidate with applicable native/Python checks, source rebuilding and the existing wheel matrix. | 34.2, with 01.2/19.2/AR7.11 compatibility evidence; current release qualification workflow |

The immediate read target is **Subgraph.related_entities,
NeighborhoodSubgraph.related_entities, ComponentSubgraph.related_entities and
FilteredSubgraph.related_entities**. The empty Subgraph placeholder is not a
valid implementation for a nonempty selection. Preserve neighborhood central-only
semantics and explicit live behavior while reconciling frozen sources. The
[four-adapter inventory](history/2026-12/neighborhood-sampler-reads-2026-12-15.md#concrete-next-adapter-inventory)
records the starting behavior; it is not proof that this work is finished.

Implementation update: the [four-adapter component](history/2026-12/related-entity-reads-2026-12-15.md),
[composite readers](history/2026-12/composite-entity-reads-2026-12-15.md) and
[native conversions](history/2026-12/entity-conversion-reads-2026-12-16.md) now have their own
exact-source qualification. The [finite read inventory](release-read-inventory-2026-12-16.md)
records the subsequent bounded gate exit. The target above remains the original
specification; no broad original-vision parent is closed by these gate exits.

Broader backend parity, exhaustive domain/failure corpora, universal performance
budgets, billion-node claims and a multi-client service are not new 0.6.0 gates.
Existing guarantees and known supported-path defects still take precedence.

## Allocation of every currently open row

The stable inventory remains **228 checked / 40 open / 268 rows**. Of those open
rows, **22 span bounded 0.6.0 gates and follow-up work; six primarily target 0.6.1;
one targets a later feature release; 11 retain their previous unscheduled deferral**.
These are release allocations, not 22 new features or a completion percentage.

| Existing row | 0.6.0 obligation | Follow-up allocation |
| --- | --- | --- |
| 01.2 | Conformance for the frozen supported surface and final candidate | 0.6.1: wider combinations and compatibility corpus |
| 02.2 | Correct active/retained reads on supported paths, including the four adapters | 0.6.1: wider legacy reader certification |
| 03.2 | Correct direction, endpoints and edge instances for supported callers | 0.6.1: remaining adjacency consolidation and broader domain coverage |
| 05.3 | Atomic rejection and unchanged IDs/values for supported mutations | 0.6.1: extend coverage as compatible routes are added |
| 09.4b | Correct publication on advertised ordinary/meta/table mutation paths | 0.6.1: broader compatible mutation-route coverage |
| 09.4b.2 | One acceptance and rollback for supported compound/native routes | 0.6.1: compatible alternate-route parity; new effects later |
| 10.4 | Supported recovery/lifecycle correctness and documented format/platform bounds | 0.6.1: larger recovery-memory, migration and failure corpora |
| 19.2 | Correct public errors/types, snapshot lifetime, ownership and existing API compatibility | 0.6.1: broader parity and additional safe GIL release |
| 28.09 | Preserve the correct documented bounded two-level Infomap implementation | Later feature release: hierarchical optimization/acceleration; bounded behavior stays available |
| 28.15 | Fix known incorrect advertised analytics/layout behavior; retain existing domain limits | 0.6.1: wider audit/certification; genuinely new analytics later |
| 28.16 | Supported algorithm domains and relevant regression/reference checks | 0.6.1: complete wider option/shape/history/domain certification |
| 29.6 | Existing correctness/baselines remain required under the cross-cutting release rule | Primarily 0.6.1: numerical allocation/throughput improvements |
| 29.26 | Publish no unmeasured production-performance guarantee | Primarily 0.6.1: representative budgets, peak/SIMD/GIL performance gates |
| 30.1 | Advertised supported builders/facades compose correctly and reject unsupported effects | 0.6.1: compatible facade parity; new custom/streaming/cache/run-recording capabilities later |
| 31.3 | Existing independent correctness references remain release evidence | Primarily 0.6.1: broader Neo4j/NetworkX comparisons and divergence reports |
| 31.4 | Required failure/recovery checks for supported mutations/storage | 0.6.1: expanded scenarios; tests for future features accompany those features |
| 32.1 | Reuse existing fixtures; document tested scope and regression observations | 0.6.1: broader representative workloads and budget decisions |
| 32.2 | Supported workflow is usable; record measured scale/recovery limits | 0.6.1: larger/deeper/varied histories and payload optimization; no billion-scale promise |
| 33.2 | Required integrity checks, actionable supported-path errors and documented limits | 0.6.1: secondary-cache/index diagnostics and wider visibility |
| 34.2 | Complete 0.6.0 docs, limitations, examples, migration/release notes and artifact qualification | 0.6.1: broader documentation coverage and its release synchronization |
| AR1 | No supported-path liveness/source confusion | 0.6.1: finish wider ownership/liveness consolidation |
| AR2 | Supported adjacency consumers obey the declared semantics | 0.6.1: remaining internal consolidation and structural performance work |
| AR3 | Supported mutations share checked coordinated changes | 0.6.1: broader compatible route/coordinator migration |
| AR5 | Correctness-critical coordinator changes only when needed by a release blocker | Primarily 0.6.1: shrink/extract the Graph coordinator while retaining APIs |
| AR6 | Supported persistence paths meet their declared recovery boundary | 0.6.1: remaining compatible lifecycle/coverage work; service capabilities remain unscheduled |
| AR7 | Correctness-critical ownership changes only when needed by a release blocker | Primarily 0.6.1: remaining module consolidation and caller migration |
| AR7.7 | Preserve correct existing query/expression semantics | Primarily 0.6.1: further shared lowering/parser consolidation |
| AR7.8 | Supported execution routes retain capture, cancellation, rollback and acceptance semantics | 0.6.1: compatible alternate-plan parity; new execution capabilities later |
| AR7.11 | Compatibility and retirement checks for changes included in 0.6.0 | 0.6.1: remaining moves/retirements, each with its own compatibility evidence |

The 22 shared rows are **01.2, 02.2, 03.2, 05.3, 09.4b, 09.4b.2, 10.4, 19.2,
28.15, 28.16, 30.1, 31.4, 32.1, 32.2, 33.2, 34.2, AR1, AR2, AR3, AR6,
AR7.8, AR7.11**. The six primary 0.6.1 rows are **29.6, 29.26, 31.3, AR5, AR7,
AR7.7**. **28.09** is the later-feature row. The release-blocker rule applies
across all rows, irrespective of their primary target.

Previously deferred rows **09.5, 20.1, 20.2, 22.1, 23.1, 23.2, 24.1, 25.1,
25.2, 32.4, 33.3** remain unchecked and unscheduled beyond 0.6.0. They are not
automatically 0.6.1 commitments. Existing deferrals for additional numeric widths,
branch-specific schemas, broader broadcasting, machine-code JIT and automatic
checkpoint scheduling remain as recorded; none is silently accelerated or retired.

## Planning estimate and execution order

| Remaining 0.6.0 work | Agent-hours |
| --- | ---: |
| Related-entity adapters and supported public read consistency | 4–7 |
| Supported mutation/pipeline correctness and ownership gaps | 6–10 |
| Storage/recovery checks and representative performance verification | 5–9 |
| Release documentation, packaging and final gates | 3–5 |
| Contingency | 2–4 |
| **Total** | **20–35** |

Use **about 28 agent-hours** for planning 0.6.0, then **another 30–50 agent-hours**
for 0.6.1 hardening/coverage. Confidence is moderate to low. These are agent
planning estimates, not task-completion evidence, fixed delivery dates or a bound
on the full original vision. CI queues/waiting can extend elapsed time. The old
80–140-hour broad-scope estimate is superseded by completed work and this narrower
release boundary; it should not be added to these numbers.

Work in gate order: finish the four adapters; close the finite supported
mutation/execution inventory; verify supported storage/workflow behavior; then
qualify and document one release candidate. Reuse existing benchmark scripts and
receipts. Do not require every broad parent to close or open an unbounded audit
of unrelated future capabilities. New supported-path blockers are recorded under
their existing row with a reproducer and impact; re-estimate transparently rather
than silently expanding the release scope. Keep improvements that are not
blockers in the follow-up allocation.

## Evidence boundary

This is a planning/owner-decision update. It changes no runtime implementation,
test result, supported-platform guarantee or release publication state. The latest
sampler [implementation and qualification](history/2026-12/neighborhood-sampler-reads-2026-12-15.md)
remain pinned to runtime 243c9f0c: 1,936 native tests, 5,463 packaged Python tests,
347 examples and 21 required platform jobs/19 wheels. That evidence is not proof
that the remaining release gates are closed.
