# Explicit compatible schema migration

Durable stores persist an installed policy and its revision. Policy installation
validates the current graph before appending a record. Data conversion is a
separate checked batch: choose an explicit compatible intermediate policy, convert
all affected values in one batch, then install the tighter policy.

```python
import tempfile
from pathlib import Path
from groggy import DurableGraph, GraphBatch

def policy(kind):
    return {"node_labels": {"Entity": {"code": {"type": kind}}}}

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "migration.ggj"
    with DurableGraph.create(path, schema=policy("int")) as store:
        node = store.writer().add_node(labels=["Entity"], code=10)
        original = store.current_state_id
        old = store.snapshot_at_commit(original)
        assert store.set_schema(policy("any"), original, 0) == 1
        batch = GraphBatch()
        batch.set_node_attr(node, "code", "10")
        converted = store.apply_batch(batch, original, "convert code", "example")["state_id"]
        assert store.set_schema(policy("text"), converted, 1) == 2
        assert old.node_attr(node, "code").value == 10
    with DurableGraph.open(path) as store:
        assert store.schema_revision == 2
        assert store.get_node_attr(node, "code") == "10"
        assert store.snapshot_at_commit(original).node_attr(node, "code").value == 10
```

`any` keeps required/nonnullable rules; it does not make missing or Null values
valid. An intermediate policy broadens the types accepted by writes during that
stage. Use the single-writer boundary to control those writes. Each policy change
and each conversion batch is separately recorded; the entire sequence is not one
transaction. On interruption, reopen, inspect the revision and current values,
and explicitly resume the remaining stages. No automatic conversion or coercion
occurs.

Rejected policy installations or batches preserve the journal and graph state.
Retained immutable reads keep their original values. The current installed policy
is global to the durable store: switching to an incompatible historical branch
rejects until the caller explicitly installs a compatible policy. Historical
reads remain possible. For 0.6.0, this single installed policy is the accepted
contract. Branch-specific schema policies are explicitly deferred beyond 0.6.0
(roadmap 08.3 / workbook A07.1). Automatic migration planning and arbitrary
storage-format upgrades remain separate open work.

The regression workflow also covers a rejected mixed conversion, incompatible
branch checkout, full backup and reopening both source and backup.

## Explicit ontology data stages

The same compatible-stage mechanism can rename node labels, edge relationship
types and their properties. Put the label/type replacements, new properties and
old-key unsets in **one GraphBatch**. Preflight evaluates the complete proposed
state under the intermediate policy: a missing required replacement field rejects
the entire batch before state or journal changes. Old immutable reads retain the
original labels, relation types and values after recovery and backup.

This is a caller-described migration, not an automatic ontology inference or
migration planner. Schema selectors constrain matching labels/types; undeclared
labels, relation types and properties retain the documented flexible semantics.
Changing the selector names alone does not prohibit all older labels. A policy
stage and its data stage remain separate accepted operations.

## Enforcement scope

For an in-memory `Graph`, a schema is explicit: `validate_schema` is a read-only
audit, a batch's `schema` applies to that call, and `graph.writer(schema=...)`
keeps a private policy for the writer session. This works with both ordinary
and `manual=True` graphs. It does not install a permanent policy on the owner.
Direct flexible writes outside the session remain supported; a session detects
stale coordinates, and after explicit refresh its next checked operation must
validate the whole proposed state. Repairing legacy invalid data in one valid
batch is supported. Empty/identical upserts and checkpoints also validate the
session policy rather than treating no-op status as a policy bypass.

For `DurableGraph`, the installed policy is owned by the store. Its checked
write boundary enforces that policy, including when a writer supplies no policy
or supplies a weaker one. A per-call/session policy is an additional constraint.
Use `set_schema` explicitly to change or remove the installed policy; its expected
state and schema revision guards reject stale installation attempts. The policy
revision is independent of data state IDs and survives journal recovery and backup.
Historical reads do not install historical policies or mutate current enforcement.

All matching labels constrain a node; a matching relationship type constrains an
edge. The complete proposed state is validated before allocation/publication,
including unchanged surviving entities, while explicitly removed entities are
excluded. Required absence, explicit Null and type mismatches retain distinct
validation rules. Rejection does not consume node IDs, external-ID reservations,
writer state or durable journal bytes.

This completes the supported 0.6.0 schema-evolution contract. Branch-specific
policies and automatic ontology migration planning remain future work. Raw native
storage access is a low-level interface, not a schema-enforcing graph writer.
Execution families that remain unsupported have their own roadmap work and do
not acquire schema guarantees merely from this contract.
