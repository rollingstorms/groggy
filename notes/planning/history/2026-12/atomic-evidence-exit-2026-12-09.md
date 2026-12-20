# 17.1 first-class provenance — finite implementation exit

Source: **6b6feb5b** (atomic acceptance), following **4f5893f1** (qualified
identity and version lookup). **17.1 complete within this finite contract.** Local qualification passes;
platform qualification is tracked separately. No new master rows or deferrals.

Subsequent closeout: [17.2 lifecycle](evidence-lifecycle-exit-2026-12-09.md) is now
qualified separately. References below to its open boundary describe this original
17.1 source/receipt scope, not a current blocker.

## Accepted contract

An episode is an ordinary system meta-node with caller-supplied content and labels,
referencing an immutable qualified source graph. A stable fact key is a source
UUID, node/edge domain and allocated entity ID. A supporting reference also pins
its exact retained source revision. A selected source may include several facts;
several episodes may support the same fact/version. Parallel edges stay distinct.
This uses existing graph, property and typed SubgraphRef models; it does not add
an extraction service, automatic ontology, automatic history of reads or a second
recorded-by clock. Raw text and bytes remain explicit retained properties.

## Exit inventory

| Existing 17.1 requirement | Implementation and evidence |
| --- | --- |
| Native checked representation and public inventory | SourceId and FactIdentity in `src/api/graph/provenance.rs`; Graph/GraphView/TemporalSnapshot source-qualified identity accessors; retained group v2 namespace-qualified revision hashes. Public Graph/DurableGraph `create_evidence`; existing meta identity and SubgraphRef remain canonical. |
| Reuse core structures, thin FFI | Source metadata extends the existing external identity registry and pinned read metadata. Native group normalization, publication/schema preparation and journal coordinator own business logic. FFI parses controls, releases the GIL for source preparation and marshals outputs. |
| Atomic episode, source and initial content | `create_evidence` stages and validates source, user properties, managed meta identity, expected head and effective time before accepting one mutation. Durable acceptance syncs one Batch frame; repeated retained sources do not repeat payloads. Manual Graph staging follows existing explicit publication behavior. |
| Source-correct many-to-many reads | GroupMembershipIndex.fact_groups/fact_node_references/fact_edge_references use source namespace, domain and membership, returning exact version pins and direct/recursive root references. Distinct equal-valued owners, parallel edges, one episode/multiple facts and repeated episodes/one fact are covered. |
| Retention, clocks, schema and recovery | Native tests and `tests/test_atomic_evidence.py` cover one publication, failed/stale allocation, managed-field rejection, schema-required content, explicit/default clocks, prior immutable reads, nested independent sources, source owner closure/deactivation, effective/recorded pin preservation, archive/reopen/backup/checkpoint and explicit branch/purge reclamation. Journal unit tests cover four rolled-back append phases, indeterminate recovery, and complete forged/opaque source-frame rejection without byte repair. |
| Published API, limits and qualification | [Atomic API](../../../../docs/api/atomic-evidence.md), [identity API](../../../../docs/api/source-identity.md), source/wheel receipts and a fresh platform run pin this finite scope. The separately retained foundation receipt records true pre-identity archive/journal compatibility. |

## Test/code anchors

- `tests/source_identity.rs`, `tests/test_source_identity.py` and genuine old-source
  fixtures under `tests/data/source_identity_legacy/`.
- `tests/atomic_evidence.rs`, `tests/test_atomic_evidence.py` and
  `src/storage/journal.rs::{source_identity_tests,atomic_evidence_tests}`.
- `src/storage/retained_group.rs`, `src/query/groups.rs`, pinned read/temporal
  metadata and archive/journal version handling.
- [Foundation qualification](source-qualified-provenance-2026-12-09.md).

## Explicit boundaries

- Source UUID grants logical identity, never physical write authority. Full
  restores preserve the same logical source; independently materialized selected
  graphs receive a new source. This is not a distributed ID-allocation protocol.
- Legacy source identity is not guessed on load; explicit initialization affects
  the owner only, not already frozen foreign/legacy sources. First-class evidence
  rejects unqualified reachable sources; low-level legacy group reads remain.
- Indexes are transient immutable reads, rebuilt explicitly. Namespace postings
  add O(reachable revisions); fact lookup visits the source's retained versions,
  plus output and explicit recursive traversal. No all-history constant-time claim.
- Source normalization/encoding has selected-data cost and the existing 256 MiB
  journal-frame limit. No new throughput/RSS/production-scale guarantee is made.
- Ordinary Graph policy remains explicit by session/call; durable policy is
  installed globally. No implicit episode schema or automatic content expiry.
- Explicit prune/purge may reclaim unreferenced owner data; existing immutable
  views keep their own readable payloads. No permanent audit pins or grace period.
- Optional request IDs remain existing publication/recovery work. Evidence
  creation is not automatic retry deduplication.
- **17.2 correction/withdrawal remains open**, including its explicit public
  operation/policy and recovery/pruning exit. Source retention and immutable reads
  do not by themselves close it. Pipeline-run recording remains opt-in future work
  in existing builder scope. No unrelated numerical/execution/scale row closes.

## Qualification

**1,860 native passes** including ten doctests / **53 ignored**, strict all-target
Clippy, root formatting and separate serial checkpoint kill/recovery pass.
Fresh in-tree build and unpacked wheel: **5,248 maintained Python passes / one
skip / 52 established warnings**, **338 executable API examples**, **51 focused
Python passes**. All **506 production sources / 63 packaged Python files** match
source `6b6feb5b`. Python 3.8 grammar and scoped Black/isort pass. The two
established unrelated FFI warnings remain.

[Local receipt](../../../benchmarks/history/2026-12/evidence-local-qualification-2026-12-09.json),
[wheel receipt](../../../benchmarks/history/2026-12/evidence-wheel-qualification-2026-12-09.json).
Fingerprint: `8bdcefc47f1dfcda7cdfaa64418dcc6fd23849e0202e423df0fdd99713478808`.
[Fresh platform run](https://github.com/rollingstorms/groggy/actions/runs/48329212521)
targets this exact production commit. Its result is pending at local closeout;
no old result is reused and no release is published. Master: **222 checked /
46 open; 35 release-scope / 11 deferred**. The next bounded target is 17.2.

## Platform qualification completed

[Run 48329212521](https://github.com/rollingstorms/groggy/actions/runs/48329212521)
passes **21 required jobs / 19 wheel combinations / 506 production-source
comparisons**, with source rebuild passing and publication skipped.
[Verified receipt](../../../benchmarks/history/2026-12/evidence-ci-qualification-2026-12-09.json).
Its maintained suite is Linux CPython 3.12; other wheels run ownership/application
smoke. This qualifies 6b6feb5b, not subsequent changed ordinary-write sources.
