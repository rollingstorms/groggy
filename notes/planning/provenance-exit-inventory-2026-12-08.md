# 17.1 — First-class provenance finite exit inventory

Status: **17.1 complete at 6b6feb5b**, with the
[implementation/qualification exit](atomic-evidence-exit-2026-12-09.md).
Stable fact identity plus exact pinned supported versions are implemented; source,
meta identity and initial content now accept atomically. **17.2 remains separate.**
The inventory and probe below preserve the original pre-implementation review;
its stated missing features are resolved by the linked exit, not current blockers.

## Accepted link contract — 2026-12-08

Owner answer: **stable fact identity plus the exact pinned version**. Each evidence
link must identify the continuing node/edge fact and retain the particular source
version it supported. Editing the working fact must not retarget earlier evidence.
This is accepted, not a pending workbook question. It does not automatically add
`recorded_by`, record reads, or introduce a permanent audit retention policy.

Implementation must distinguish three existing concepts: owner-scoped allocated
identity (including reserved external-ID aliases), the external name in a selected
historical state, and a retained source revision. Neither a bare local number nor
matching a frozen current-name property alone establishes continuing identity.
Independent graph owners can allocate the same number; renaming an external ID
does not allocate a different fact. Cross-owner identity must be explicit rather
than inferred from coincident numbers or content-addressed group IDs.

## Existing foundations to reuse

| Requirement | Existing native/public support | Boundary |
| --- | --- | --- |
| Episodes as meta nodes | Graph and DurableGraph expose retained group creation and meta-node creation. System meta identity remains distinct from semantic labels. | No dedicated checked episode/evidence operation or typed provenance result is currently inventoried. Do not equate generic storage with a finished first-class API. |
| Exact supporting graph state | `retain_group`, `retain_group_revision` and typed `SubgraphRef` preserve immutable selected nodes, edges, values and nested source scopes. New membership/source revisions get new references. | A source-scoped edge/node number is not automatically the same entity in another owner. Links must preserve source identity, not compare bare numeric IDs. |
| Repeated evidence | The same entity/fact can be selected into multiple meta-node groups. GroupMembershipIndex exposes source-correct frozen membership and root property references, including edge references and nested groups. | A current fact-to-supporting-episodes query needs an explicit checked provenance contract; arbitrary fields or numeric ID arrays alone do not establish ownership. |
| Raw content | Typed text/bytes/JSON properties and retained property deltas already store content losslessly within their documented family. | Keep raw content until explicit owner retention/purge actions. Do not substitute embeddings for source text or add automatic expiry/audit pins. |
| Time and history | Atomic checked batches accept explicit effective times or one engine clock, separately recording acceptance. Immutable present/recorded/effective views already exist. | Ordinary reads/computations do not create provenance/history automatically. A new helper must lower through existing mutation/time rules. |
| Recovery and explicit reclamation | Retained archives, journals, backup, compaction and explicit purge carry qualified frozen references and scope identity. | Schema/identity/recovery guarantees must also cover new provenance operations. Do not silently weaken the existing purge/source-lifetime rules. |

Code anchors: `src/api/graph/composition.rs`, `src/api/graph.rs` meta creation,
`src/storage/journal.rs` group/meta methods, `python-groggy/src/ffi/api/graph.rs`,
`python-groggy/src/ffi/api/durable.rs`, `tests/property_type_portability.rs`,
`tests/group_membership_index.rs`, `tests/test_group_membership_index.py`.
Contracts: `docs/api/meta-composition.md`, `docs/api/group-membership-indexes.md`.
Some older prose in `docs/api/retained-subgraphs.md` predates retained journal
support; its historical “journal rejects meta contents” boundary is not current.

## Finite remaining deliverable

1. Define the checked native provenance representation and public operation/read
   inventory using the accepted episode-as-meta model. Make source identity and
   both the continuing fact identity and its supported retained version explicit.
   Preserve edge-instance facts as well as node entities and parallel
   facts; no external adapter or extraction service is part of this core milestone.
2. Reuse existing properties/groups/IDs where they already express the contract.
   Add only demonstrated missing typed link/operation/result support in Rust;
   keep FFI translation thin and Python convenience free of graph business logic.
3. Create episode identity, raw content and initial evidence links as one checked
   logical operation, with atomic schema/identity/failure behavior. Current
   `retain_group` and `create_meta_node` are separate calls; if a new helper
   combines them, qualify their combined acceptance/recovery boundary rather
   than assuming a Python sequence is a native transaction.
4. Provide source-correct reads for multiple episodes supporting one fact and one
   episode supporting several entities/facts. Preserve source pins after owner
   closure, updates, deactivation and explicit branch selection. Avoid hidden
   graph cloning or scanning by accidental numeric identity equivalence.
5. Verify native/Python parity, exact content, ID rejection/allocation behavior,
   one publication, immutable prior reads, journal replay/reopen, backup and
   explicit reclamation. Use a small library-native example with two sources
   supporting the same fact and distinct parallel facts; no external graph library.
6. Publish the supported API/limits and source-pinned exit. Close existing 17.1
   only when the complete inventory is implemented/evidenced. Record correction,
   withdrawal and their recovery/pruning semantics under 17.2, not as a new row.

## Accepted constraints retained

Subnode property edits and meta-node property edits target their own entities.
Membership/source revisions create new immutable references. Explicit effective
writes determine validity; later accepted writes win equal-time key conflicts.
Global identity follows the existing owner contract. Indexes remain transient and
rebuild explicitly. No mandatory retention grace period, backup or extra permanent
audit pins are introduced. Multi-client service remains deferred beyond 0.6.0.

## Identity probe and next implementation boundary

At source `e43cb8fb`, two independent Graph owners each upserting the same
`external_id="same-name", value=7` produce the same retained `kind="evidence"`
revision ID (`251235529421162142`). This is consistent with the existing
content-addressed group contract: equal frozen payloads may share storage. It
**does not establish that the independently allocated facts are one identity**.
The distinct-value/parallel/rename fixtures in `tests/test_provenance_foundations.py`
qualify existing foundations; they are not proof of a continuing-identity API.

The next implementation must give continuing fact identity an explicit persisted
source namespace, plus entity domain and allocation identity, independently of
its supporting revision. Display/external-name edits must not change that key;
reopening, backup and retained historical reads must preserve it. Physical writer
provenance remains separate: a portable identity must not grant write authority.
An old source lacking an identity proof cannot acquire one by guessing from
numeric IDs, an external name or equal retained content. Exact typed evidence
must preserve both its identity key and its source-version pin.

This is a concrete implementation requirement inside 17.1, not a new master row or
an unanswered repetition of the owner's link decision. A namespace/format change
needs a compatibility/recovery inventory before implementation. Full-state
restoration versus newly materialized graphs, legacy-source qualification,
parallel edge instances, endpoint revisions and explicit reclamation belong in
that finite identity inventory. Keep existing content sharing where safe.
