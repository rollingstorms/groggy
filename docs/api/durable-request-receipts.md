# Durable batch retry receipts

`DurableGraph.apply_batch(..., request_id="key")` and
`graph.writer().apply_batch(batch, ..., request_id="key")` optionally retain the
original batch result. A retry with the same key and typed contents returns the
original state ID and created IDs without appending, allocating, publishing,
changing clocks or restoring the old state. Different contents reject the whole
call. The existing mixed batch surface includes creations, endpoints, properties,
explicit absence, removals and external names, including bulk/timed changes.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from groggy import DurableGraph, GraphBatch

with TemporaryDirectory() as folder:
    path = Path(folder) / "graph.ggj"
    batch = GraphBatch(effective_at=10)
    batch.add_node(value=1.25)
    with DurableGraph.create(path) as graph:
        first = graph.apply_batch(batch, 0, "ingest", "example", request_id="input-1")
        clocks = graph.publication_metadata(first["state_id"])
        accepted = path.read_bytes()
        assert graph.apply_batch(batch, 0, "ingest", "example", request_id="input-1") == first
        assert path.read_bytes() == accepted
    with DurableGraph.open(path) as graph:
        assert graph.apply_batch(batch, 0, "ingest", "example", request_id="input-1") == first
        assert graph.publication_metadata(first["state_id"]) == clocks
        assert graph.current_state_id == first["state_id"]
```

## Identity and guards

Keys are exact, nonempty strings scoped across all branches of a durable store.
Identity uses versioned deterministic CBOR through the existing lossless property
codec: typed batch contents, explicit times, ordered operations, message, author,
and explicit additional schema. Column-map insertion order is normalized;
operation/row order, float families and IEEE signed-zero/NaN bits are significant.
Physical compact representations follow the existing logical-value codec rules.
Engine-assigned clocks, expected head and installed schema are not caller payload.
Keep caller-supplied metadata stable when retrying.

First execution enforces the usual current head, branch/owner coordinate, complete
input and installed/additional schema checks. A matching receipt is a read of the
original outcome: an explicit coordinate must still belong to this owner
incarnation, but its old head/branch can be read. Reopened owners reject old
coordinates; create a new writer or omit the optional coordinate. A writer tracks
the returned result state, so replaying an older result can leave its session
stale; use `writer.refresh()` explicitly before a new write. Replay never switches
or rewinds the graph. IDs/state in an old receipt need not remain active or retained
if the caller explicitly removed or purged them; replay does not resurrect them.

## Retention and recovery

The request ID is in the same checked, synced frame as the mutation. Recovery
replays that frame once and reconstructs its actual result. Failed preparation or
rolled-back append reserves neither the key nor graph IDs. An indeterminate append
requires reopening the owner before any receipt can be used. Partial trailing
frames recover neither partial mutations nor partial receipts.

Receipts survive branch switches, journal reopen, locked storage checkpoint,
compaction and durable backup. They hold canonical payload bytes and result IDs,
without graph-view/history pins. Purging a dead branch can therefore remove its
state while preserving the original result metadata. A graph-only archive or a
fresh `create_from_graph` does not copy durable receipt metadata; use durable backup
for this lineage. Independent mutable copies are not a distributed deduplication
service. Other durable entry points such as merge, restore, upsert and pipeline
calls do not accept request IDs through this API.

There is no automatic expiry. `graph.forget_request(key, expected_state)` explicitly
ends a key's retry guarantee and returns whether it existed. Reuse after forgetting
may execute again. Forgetting does not change graph history; old append frames
remain until explicit storage checkpoint replaces them. Payload bytes can retain
original values, so forgetting and physical maintenance are separate actions.
Opt-in identity encoding and receipt retention cost time/memory proportional to
the original typed input; ordinary unkeyed batches keep their existing path.

New readers accept existing receipt-free journals. Older readers reject unknown
receipt fields/records rather than silently discarding them. Receipts use a
versioned payload inside the current checksummed binary framing. Broader storage
migration and power-loss guarantees remain in the roadmap.
