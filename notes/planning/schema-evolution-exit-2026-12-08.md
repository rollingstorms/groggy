# 08.3 — Schema evolution finite exit

Status: **complete within the owner-approved 0.6.0 contract**. The installed
schema policy is global to a durable store; branch-specific policies are explicitly
deferred. Plain in-memory graphs retain explicit per-call/per-session policies,
not an implicit installed global policy. No runtime redesign or automatic migration
planner is introduced by this closeout.

Runtime: `9247a7aa2a1fd62c40fee6e2d685ef5092ceb421`, production fingerprint
`14f62ddd58744059763e35bb50aca9711f3c772d1c7b36c9b7cebcbe82fe3963`.
The new fixture adds enforcement evidence to the same production source.

## Bounded enforcement and migration inventory

| Supported boundary | Shared enforcement / existing evidence |
| --- | --- |
| Definition and audit | `GraphSchema` uses one validator for active/proposed/retained states. Strict definition fields and selectors, required/nullable distinctions, logical type families and all applicable labels: `tests/test_kinds_schema.py`, `tests/test_batch_schema.py`, `tests/batch_schema.rs`. Audit is nonmutating and does not install a policy. |
| Plain Graph direct compatibility | Automatic and manual owners stay flexible outside schema-bound calls; `tests/test_batch_schema.py` and the new writer fixture explicitly exercise this boundary. This is a documented supported mode, not a hidden enforcement claim. |
| Scalar and bulk writer creation/assignment | Native `GraphWriter` methods and Python `GraphWriter` convenience methods lower to the checked batch coordinator. `tests/publishing_writer.rs`, `tests/test_publishing_writer.py` and `tests/test_schema_writer_contract.py` cover manual/automatic sessions and durable installed policy. |
| Unsets, managed upserts and mixed allocations | The new fixture rejects required-key unsets, Null/type mismatches, existing/new upserts and mixed node-allocation/property/edge operations without partial values, consumed IDs, external-ID reservations or journal bytes. Exact/empty upserts still check current policy. Valid retries reuse the unconsumed numeric and external IDs. |
| Labels, relation types and property renames | `tests/test_schema_migration_workflow.py` changes the whole ontology data stage in one GraphBatch; invalid replacement fields reject all changes. Existing label/type APIs lower to the same property boundary; no separate ontology mutator bypasses it. |
| Endpoint revisions, removals and external IDs | Native/Python writer methods lower to GraphBatch. Proposed whole-state validation follows surviving/revised topology; `tests/test_batch_schema.py` covers removed invalid nodes/incident edges. Core identity and topology validity remain independent required checks. |
| Checkpoints | Graph writer passes its policy to `checkpoint_with_schema`; durable checkpoint accepts an additional policy, with installed-state validity maintained by the sealed durable owner. Empty/identical-upsert and checkpoint rejection after explicit flexible mutation/refresh is in the new fixture. |
| Merge | Graph writer passes its session schema to `finish_merge_with_schema`; durable acceptance checks current installed plus optional additional policy. Existing `tests/durable_merge.rs`, `tests/test_merge_publication.py` retain shared merge publication/recovery evidence. |
| Explicit reference/tracked restore | Graph writer passes its policy to the restore coordinator. Durable restoration checks current installed and optional additional policies. `tests/state_restore.rs`, `tests/durable_state_restore.rs`, `tests/durable_tracked_state_restore.rs`. |
| Durable policy installation/removal | `DurableGraph.set_schema` validates the current state and expected state/revision before append; recovery validates stored policy transitions. `tests/test_durable_graph.py` demonstrates no-policy/weaker-policy calls cannot bypass installed rules and explicit removal remains possible. |
| Branch switching and historical reads | Incompatible working heads reject under the installed global policy, before journal append. Historical snapshots remain readable; compatible intermediate policy installation is explicit. `tests/test_schema_migration_workflow.py`, `tests/durable_state_restore.rs`. Branch-specific schema policy is future work, per A07.1. |
| Native/durable execution boundary | Supported atomic effects are checked by the same proposed publication coordinator. `tests/test_durable_pipeline_execution.py` covers extra schema enforcement without replacing the installed policy. Broader alternate/custom execution is still under 09.4 / AR7.8; no unsupported execution route is certified by this exit. |
| Reopen and backup | Both property-type and label/relation/property migrations persist installed revision, original immutable state and converted values through actual journal replay and full backup. `tests/test_schema_migration_workflow.py`; new writer fixture also reopens accepted writes after failed calls. |
| Native ownership | Rust `GraphWriter.graph()` and `DurableGraph.graph()` expose shared references, not a mutable policy bypass. Raw pool mutation requires a mutable plain Graph and remains explicitly outside checked-writer enforcement. FFI parses types; validation stays in Rust. |

## Required migration behavior

1. Install an explicit compatible intermediate policy.
2. Apply one atomic caller-described data conversion batch.
3. Install the tighter policy after the complete current graph validates.

Each stage is independently accepted and durable. Interruption may leave the
intermediate policy or converted data stage installed; reopening exposes the exact
accepted revision so the caller can resume. This sequence is not one transaction
and does not infer conversions. Historical snapshots remain immutable.

Selectors govern matching entities; unspecified labels/types/properties remain
flexible. Changing selector names alone does not establish a closed-world ontology.
Schema constraints do not add endpoint-type or arbitrary user-defined validators.

## Verification

Focused Python enforcement/migration/identity/restore suite: **63 passed**, including
five new schema-writer mode cases. The first fixture run exposed an overly strict
test expectation about omitted default schema fields; recovered definitions
correctly include explicit required/nullable defaults. The assertion was corrected;
no production defect was observed or runtime change needed.

Existing source-pinned full native qualification: **1,844 passed / 53 ignored**,
ten doctests, strict all-target Clippy, formatting and separate serial process-kill
recovery. The source and original receipt remain unchanged. Fresh focused-native review: **27 passed** across eight schema/writer/merge/restore
suites. The unchanged production wheel freshly unpacked against the expanded
maintained suite passes **5,169 Python / one skipped / 52 established warnings**
and **334 documentation examples**. Python 3.8 grammar and scoped Black/isort pass.
All 505 production files match the pinned fingerprint and the wheel digest matches
the existing source-pinned artifact.

Receipts: `notes/benchmarks/schema-evolution-local-qualification-2026-12-08.json`
and `notes/benchmarks/schema-evolution-wheel-qualification-2026-12-08.json`.
Fresh final-source platform qualification remains a release gate. This local
closeout does not declare a published release or service database readiness.
