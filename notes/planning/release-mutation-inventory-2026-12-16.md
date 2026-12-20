# 0.6.0 supported mutation/execution inventory — 2026-12-16

## Shared archive dependency collection — 2026-12-18

[Current qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/shared-source-walk-2026-12-18.md) at d6959170 preserves this
finite contract. Native 1,972 / packaged Python 5,463 / examples 347, all 21
required jobs / 19 wheels and source rebuild pass; downloaded source matches 510
production files. Earlier evidence below retains its own source boundary.

## Streamed source identity — 2026-12-18

The supported contract is unchanged at ba425a26. [Current native/local evidence,
compatibility and platform collection status](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/source-identity-streaming-2026-12-18.md)
record the identity-buffer removal. All 21 required platform jobs / 19 wheels
and source rebuild pass; downloaded source matches 510 production files. The
same four finite gates are qualified. Earlier exact-source evidence is historical.

**Requalified at b6742b0f after typed frozen-source consolidation.**
[Current native, packaged and platform evidence](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/frozen-source-typed-values-2026-12-18.md).
Earlier source-specific exits below remain historical.

**Requalified at bf8cff6a after typed portable payload consolidation.**
[Fresh source/platform evidence and limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-typed-values-2026-12-17.md).
Earlier exits below retain their historical source boundaries.

**Requalified 2026-12-17 at 8f971e98 under the same finite contract.**
[Current source evidence and execution/platform bounds](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-validation-memory-2026-12-17.md).
The original dc5447d5 exit below remains historical evidence.

**Passed for the bounded 0.6.0 supported mutation/execution inventory at dc5447d5.**
This is a release-gate exit, not a broad original-vision row closure.

This is the second finite gate in the [release split](release-split-2026-12-15.md),
not completion of broad 05.3 / 09.4b / 09.4b.2 / 30.1 / AR3 / AR7.8 / AR7.11.
It uses the existing supported contracts and their maintained failure/ownership
suites. It adds no new effects, transaction promise or unsupported classification.

| Supported routes | Required exit | Existing contract / conformance |
| --- | --- | --- |
| Graph scalar/bulk creation, property set/unset, IDs, endpoint revisions and removal; GraphWriter/GraphBatch | Checked whole-input preparation; one acceptance per publishing operation; explicit/default clocks; rejection preserves values and issued IDs | [Native defaults](../../docs/api/native-mutation-defaults.md), [publishing](../../docs/api/publishing-writes.md); tests/native_mutation_defaults.rs, tests/mutation_validation.rs, tests/atomic_batches.rs, tests/endpoint_revisions.rs, tests/test_mutation_validation.py, tests/test_endpoint_revisions.py |
| External identities/upserts and optional durable request IDs | Existing external identity rules within the owning graph; input conflicts reject; identical supported durable retries return the original result and changed content rejects | [Request receipts](../../docs/api/durable-request-receipts.md); tests/external_identity.rs, tests/test_durable_request_receipts.py |
| Captured selection/entity/table/GraphTable writeback and accessor bulk setters | Actual source/branch/head/domain/row identity revalidated; no retargeting by equal integer IDs; one mixed update; old reads stay immutable | [Default views](../../docs/api/default-immutable-views.md), [table attachment](../../docs/api/captured-table-attachment.md); tests/selected_mutation_scope.rs, tests/view_batch_complete_ops.rs, tests/table_source_pins.rs, tests/entity_conversion_reads.rs, tests/test_table_source_pins.py |
| Meta creation, composition, collection collapse and retained-source re-aggregation | Source plans and attributes prepared before publication; whole collection rejection; original group revision retained; one canonical change | [Meta composition](../../docs/api/meta-composition.md); tests/meta_creation_attributes.rs, tests/compound_composition.rs, tests/meta_reaggregation.rs, tests/test_atomic_collapse.py, tests/test_meta_creation_attributes.py, tests/test_meta_reaggregation.py |
| Ordinary/certified atomic builders, classic algorithms, loop/foreach and sampler facades | Shared pending selected frame; earlier writes visible as specified; immutable captures and outputs; one outer acceptance; later validation/execution failure or cancellation rolls back outputs, values and allocation | [Atomic map](../../docs/api/atomic-pipeline-capabilities.md); tests/classic_atomic_pipelines.rs, tests/outer_atomic_topology.rs, tests/root_topology_loops.rs, tests/test_pipeline_atomic_properties.py, tests/test_root_topology_loops.py, tests/test_builder_foreach_atomic.py, tests/test_atomic_sampler_pipeline.py |
| Supported detached durable execution and timed attachments | Sealed native preparation/execution, source revalidation and journal acceptance; pending captures have no accepted coordinate; validation/execution rejection preserves journal bytes and IDs | [Durable execution](../../docs/api/durable-pipelines.md), [attachment clocks](../../docs/api/builder-attachment-times.md); tests/durable_pipeline_execution.rs, tests/durable_loop_execution.rs, tests/pipeline_endpoint_revisions.rs, tests/test_durable_pipeline_execution.py, tests/test_pipeline_endpoint_revisions.py |
| Python owner access, immutable worker reads and destruction | Writable owners remain creator-bound; certified native work may release the GIL; immutable captures outlive owners; final destruction is safe | [Owner lifetimes](../../docs/api/python-owner-lifetimes.md); maintained artifact ownership gate and complete packaged suite |

## Scope retained from existing contracts

Durable I/O failures retain the existing storage poison/recovery contract; the
validation/execution rejection guarantees above do not promise unchanged disk
bytes after an indeterminate write. This gate does not strengthen documented
filesystem/power-loss guarantees.

An explicit manual Graph still stages pending changes; its acceptance boundary is
explicit. Low-level pool storage/metadata APIs and native execution constructors
retain their existing roles; this is not a new universal transaction wrapper for
arbitrary user code. A captured explicit setter uses its documented checked-owner
path. An ordinary non-atomic call retains its advertised acceptance boundaries;
only certified atomic composition promises one outer publication.

Unsupported custom/owner-only effects do not acquire atomic/durable support by
appearing in a program. Existing guards must reject before a committed prefix.
The deferred machine-code compiled decorator, streaming and broader custom/cache/
run-history capabilities remain deferred. Pure plan inspection and planner
estimates do not promise parallel machine execution. Existing numerical/domain
limits and the transient-computation versus explicit-attachment distinction remain.

The shared [application workflow](../../docs/api/core-release-workflow.md) adds a
concrete boundary spanning table writeback, invalid mixed input, one endpoint-
revision/removal rescue batch, explicit effective reads, checkpoint and tracked
restoration. Both archive and durable owner routes are exercised against the
unpacked artifact. Native and packaged suites additionally cover compound frame
rollback, pending/provisional identity, shared child scopes and ownership.

Candidate **dc5447d5** passes 1,962 native tests / 53 ignored (including eleven
doctests), strict Clippy/fmt and separate serial process recovery. The unpacked
root wheel passes 5,463 maintained Python tests / one skip / 347 documentation
examples; the alternate package entry point passes 36 workflow/ownership cases.
All 21 required platform jobs / 19 wheels pass, and downloaded source matches all
510 production files. Full Python/docs run on Linux 3.12; other wheels run the
bounded workflow/ownership gate. [Exact-source qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/entity-conversion-reads-2026-12-16.md).
This evidence qualifies the listed supported domains, not every future option,
raw history configuration or original-vision parent.

These are finite 0.6.0 supported-route obligations. Additional compatible routes,
wider custom/alternate-plan certification, internal coordinator consolidation and
future features retain their original follow-up allocation. A new known failure
in the supported inventory remains a release blocker; no original-vision checkbox
is completed merely by passing this release gate.
