# Child topology execution plan — 2026-12-02

Historical implementation plan for the existing 09.4b.2 / 30.1 / AR7.8 remainder.
The [working-child implementation](working-child-topology-2026-12-03.md) now covers
native creation, selected accepted/new-entity removal/rewiring, scoped membership
and immutable outputs. [Provisional removal](provisional-removal-2026-12-03.md)
and [retained new-edge revisions](provisional-edge-revisions-2026-12-03.md) complete
the supported canonical topology domains. The six implementation steps below are
complete for certified native loops/foreach; unported/custom/streaming routes and
wider frontend lowering remain in their existing parent rows. Canonical conflicting
operations still reject intentionally. Later performance evidence is separate.
No new checklist row is added. The original plan and exit criteria follow.

## Settled owner contract

The owner accepted these rules on 2026-12-02:

- A working child includes its original surviving members and entities it creates.
  Sibling creations do not enter that child implicitly.
- Previously returned views remain immutable snapshots.
- If an earlier child removes an entity required by a later child, reject the whole
  atomic operation. Do not skip the child or partially accept the operation.

Use the established one-operation/delta, explicit/default effective clock, source,
schema, cancellation, ID and journal contracts. New frame bookkeeping is transient;
it is not persistent ownership of entities by groups or a new history model.

## Why a guard-only change is insufficient

The current implementation contains these coupled assumptions:

| Existing boundary | Required change |
| --- | --- |
| `steps/core.rs`: `nested_effect` rejects topology and `StepExecutor` rejects fixed-frame topology. | Enable only kernels and containers certified for the new frame contract, after the other boundaries below work. |
| `steps/read_scope.rs`: child executors use the selector's original fixed node/edge sets. | Carry explicit working-frame membership/creation attribution instead of expanding every child with all batch additions. |
| `property_batch/capture.rs`: fixed captures require every selected member to remain active. | Distinguish validating a child's required inputs at entry from refreshing its own working membership after its mutations. |
| `steps/sampling.rs`: `PreparedForEach` checks outputs against topology captured before the loop and against the original child sets. | Validate new captures against that child's current authorized membership. Preserve earlier read pins without silently rebinding them. |
| `property_batch.rs`: explicit `Added` endpoint positions can address any creation in the batch. | Retain global positions, while checking visibility within the calling frame before allowing a child to use a provisional endpoint. |
| `steps/read_scope.rs`: removal/revision target validation requires accepted IDs. | Extend supported provisional domains through canonical batch references and frame authority, without guessing accepted history for new IDs. |

Both the connected legacy and prepared detached foreach routes need the same
contract. Updating only one path, or allowing topology based only on an effect
label, would leave different behavior across entry points.

## Proposed implementation order

- [x] **1. Represent invocation-local frame authority.** Give execution frames a private
   identity and parent relationship. Record original authorized memberships and
   attribute provisional creation ranges to their creating frames. Root selection
   sees all creations in its execution subtree. A child sees its authorized original
   members plus its own subtree's creations; sibling creations are not imported.
   Explicitly constructed later selections may include entities visible to their
   parent. Entities remain shareable across views; this is not permanent ownership.
- [x] **2. Pass authority through one execution boundary.** Carry the frame token through
   `StepExecutor`, `ReadStepScope`, nested loops and foreach. Keep it separate from
   `GraphView`, accepted write coordinates and immutable source pins. New working
   membership must not mutate a previously emitted GraphView or give that read
   result an accepted write coordinate.
- [x] **3. Stage against current working visibility.** Creation, removals and endpoint
   revisions use canonical mixed-batch preparation and the existing allocation
   base. Keep explicit `Added` positions global, as they are today; reject sibling
   references outside the calling frame. Preserve existing numeric-ID versus
   explicit-added-reference rules unless an API change is separately documented.
   Preserve canonical node-cascade behavior, including owner edges outside a
   selection; do not invent a different child-specific cascade implementation.
- [x] **4. Refresh and validate at the correct moments.** Validate all initial selectors
   before any prefix. Recheck each child's required inputs immediately before its
   execution, after preceding children have staged changes. Refresh working values
   and membership as its body runs. A removal or rewire that makes a later child's
   required selection invalid fails the whole operation. A completed earlier read
   snapshot remains readable even if subsequent permitted work removes its entities.
- [x] **5. Finish outputs before acceptance.** Fresh child emissions can include its own
   creations and current values. Pass-through retains its prior immutable pin.
   Validate produced selections using the frame that authorized them, not the
   pre-loop topology. Preserve nested/outer Context output restoration and use the
   same finalizer/journal acceptance already shared by standalone durable samplers.
- [x] **6. Certify composition, then remove the guard.** Update effect/preparation
   metadata truthfully for supported leaves and recursive containers. Unsupported
   custom/streaming kernels still reject before a prefix. Share the implementation
   between memory/durable adapters and standalone/algorithm builders.

## Concrete exit fixtures

Use the same programs through connected atomic builders/samplers and durable
prepared execution, with directed/undirected, sparse-ID, loop and parallel-edge
variants where relevant:

- Two singleton children create entities: each fresh child output includes its own
  creations; the second excludes the first's implicit creations; the root includes
  both. Repeated/nested loops preserve global added positions.
- A nested child creates entities: enclosing working frames can observe their
  subtree; sibling frames do not grow implicitly. Fresh later explicit selections
  remain possible through an authorized parent.
- Added endpoint references within the frame succeed; sibling/out-of-scope,
  unknown and malformed references reject before publication.
- Removing an original member updates that child's working selection. Deleting an
  input needed by a later child fails the complete operation, including cascades
  and rewires that break a required endpoint closure.
- Captures before/after edits remain distinct; earlier emitted read views survive
  later permitted removal, acceptance, owner destruction and durable reopen.
- Late child/output errors, cancellation, stale source/allocation, schema rejection
  and journal failures leave state/IDs/bytes/prior outputs consistent with the
  existing atomic contract. One success publishes one delta.
- Provisional history queries retain their explicit rejection. Creation followed
  by removal and property writes to removed entities must obey actual canonical
  GraphBatch domains and lifetime validation; do not silently drop intermediate
  writes or infer clocks to force acceptance.

Measure work after structural revisions separately. The completed geometry cache
accelerates unchanged topology; repeated child creations invalidate that cache.
This plan claims no constant-time reconstruction or production performance budget.
Those measurements remain part of existing 32.1–32.3, not a new workstream.
