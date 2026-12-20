# 0.6.0 supported storage/workflow gate — 2026-12-16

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

[Supplemental repeated journal workflow/checkpoint/request baselines](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/journal-workflow-baselines-2026-12-18.md)
use unchanged qualified b6742b0f; measurements add no engine change or gate.

**Requalified at b6742b0f after typed frozen-source consolidation.**
[Current native, packaged and platform evidence](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/frozen-source-typed-values-2026-12-18.md).
Earlier source-specific exits below remain historical.

**Requalified at bf8cff6a after typed portable payload consolidation.**
[Fresh source/platform evidence and limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-typed-values-2026-12-17.md).
Earlier exits below retain their historical source boundaries.

**Requalified 2026-12-17 at 8f971e98 under the same finite contract.**
[Current source evidence and execution/platform bounds](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-validation-memory-2026-12-17.md).
The original dc5447d5 exit below remains historical evidence.

**Passed for the bounded 0.6.0 storage/workflow inventory at dc5447d5.**
The measured workload and format/platform bounds below remain part of this exit.

This is the bounded storage/workflow gate in the
[release split](release-split-2026-12-15.md), not completion of all 10.4 / 31.4 /
32.1 / 32.2 / 33.2 / AR6 scope. It retains the existing supported formats and
platform guarantees, with no new migration, power-loss or production-scale claim.

| Supported path | Required exit | Existing contract / conformance |
| --- | --- | --- |
| Retained Graph archive save/load and owned retained snapshots | Preserve accepted IDs, endpoints, properties, deltas, branches, explicit checkpoints and retained source identity; refuse corrupt/unsupported input | [Archives](../../docs/api/graph-archives.md); tests/graph_archive.rs, tests/test_graph_archive.py, tests/retained_integrity.rs |
| DurableGraph journal create/open, append/replay, close/reopen and optional request receipts | One checked acceptance for supported mutations; recover complete frames; reject bad frames; indeterminate I/O follows documented poison/recovery behavior | [Durable storage](../../docs/api/durable-storage.md), [request receipts](../../docs/api/durable-request-receipts.md); tests/durable_journal.rs, tests/test_durable_graph.py, tests/test_durable_request_receipts.py |
| Explicit checkpoint/backup, compaction/purge and verification | Preserve retained/shared branches and open immutable readers; explicit destructive policy only; corruption/incomplete publication cannot masquerade as a valid new archive | [Checkpoints](../../docs/api/storage-checkpoints.md), [verification](../../docs/api/storage-verification.md), [purge](../../docs/api/retained-purge.md); tests/storage_checkpoint.rs, tests/storage_compaction.rs, tests/storage_verification.rs, tests/retained_purge.rs and matching Python suites |
| Temporal/provenance/group reconstruction after recovery | Earlier effective/recorded values, exact fact/source pins, foreign retained groups and lifecycle changes remain readable | [Retained sources](../../docs/api/retained-subgraphs.md); tests/atomic_evidence.rs, tests/evidence_lifecycle.rs, tests/retained_integrity.rs and maintained Python conformance |
| Complete application and native scale workflow | Archive/journal read/write/restore/reopen works across the supported surfaces; record actual fixture size, payload/history domain and startup/reuse/storage costs | [Application](../../docs/api/core-release-workflow.md); tests/test_core_release_workflow.py; existing benches/core_workflow_scale.rs and benches/support/core_workflow.rs |

The separate serial killed-checkpoint-process test supplements the ordinary suite
on supported Unix process semantics. It does not simulate every filesystem,
hardware failure or power loss. Python/wheel platforms and format bounds remain
those in the [release runbook](../../docs/api/release-qualification.md). Active
exports are not substituted for retained backups. Unsupported older formats
continue to reject; format upgrades are not invented by this qualification.

## Candidate evidence

Candidate **dc5447d5** passes 1,962 native tests / 53 ignored (including eleven
doctests), strict Clippy/fmt and separate serial process recovery. The unpacked
root wheel passes 5,463 maintained Python tests / one skip / 347 documentation
examples; the alternate package entry point passes 36 workflow/ownership cases.
All 21 required platform jobs / 19 wheels pass, and downloaded source matches all
510 production files. Full Python/docs run on Linux 3.12; other wheels run the
bounded workflow/ownership gate. [Exact-source qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/entity-conversion-reads-2026-12-16.md).
This evidence qualifies the listed supported domains, not every future option,
raw history configuration or original-vision parent.

## Reused performance baseline

[Current raw report](../../benches/results/release-core-workflow-2026-12-16.json):
**three sizes / 15 independent workflow observations**, five per size with
alternating size order, using the unchanged existing native harness after local
builds/tests finish. Median operation durations and whole-process RSS ranges:

| Nodes / equal edges | Ingest ms | Cold capture ms | Indexed page µs | Archive save / recovery ms | Process peak RSS MiB range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 4.10 | 0.51 | 1.28 | 22.33 / 6.17 | 16.3–18.1 |
| 10,000 | 47.03 | 6.54 | 1.75 | 138.34 / 70.20 | 91.9–96.7 |
| 100,000 | 663.22 | 105.77 | 2.20 | 1495.39 / 893.50 | 787.7–856.1 |

Input is a directed ring with one bucket column plus built-in entity_type and two
accepted versions. Query/neighborhood values are nested medians of five batches
of 100 calls and favor warm reuse; they do not isolate cold first traversal.
Whole-process RSS includes setup, all stages and allocator/cache retention.
It is not per-phase or logical-heap usage. **December 17 correction:** the prepared
temporal plan is consumed by `read_view(self)`; it is not retained through
save/recovery. The historical/source views and index are dropped before save.
The [allocation investigation](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-validation-memory-2026-12-17.md) records
this interpretation correction without replacing any raw measurement.
Raw times, all samples, source/binary/toolchain/configuration hashes and host-load
observations are retained. No matched old/new artifact comparison or causal speed
claim is made. Historical numbers retain their own source and environment bounds.


This baseline is a small scalar, two-version directed ring. It does not certify
billion-node operation, deep or varied histories, large text/embedding payloads,
hub-heavy graphs, multi-client service behavior or journal throughput. No universal
memory/latency budget is chosen. Broader representative coverage and optimization
retain their approved follow-up rows. Existing guarantees and known material
regressions in supported application workflows still take precedence.
