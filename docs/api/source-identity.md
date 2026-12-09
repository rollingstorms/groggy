# Source-qualified fact identity

`Graph.source_id` is a persistent logical source UUID. A fact key is
`(source_id, "node" or "edge", allocated_id)`. External names, property edits,
endpoint revisions, branch selection and deactivation do not change that key.
An owner's `node_identity` / `edge_identity` can inspect retained inactive IDs;
unallocated or explicitly purged IDs reject. A `GraphView` resolves only its own
selected membership. Identity does not read current values or grant write access.

```python
from groggy import Graph

source = Graph(directed=True)
source.add_nodes(2)
fact = source.add_edge(0, 1, weight=1)
identity = source.edge_identity(fact)
old = source.read_view().select_edges([fact])
recorded = source.snapshot_at_commit(source.current_state_id)
episodes = Graph()
first = episodes.retain_group(old, kind="evidence")
a = episodes.create_meta_node(first, attrs={"content": "Original supporting text"})
b = episodes.create_meta_node(first, attrs={"content": "Independent support"})
source.set_edge_attr(fact, "weight", 9)
new = episodes.retain_group(source.read_view().select_edges([fact]), kind="evidence")
c = episodes.create_meta_node(new, attrs={"content": "Later supporting text"})
index = episodes.build_group_index()
assert index.fact_groups(identity) == sorted([first, new])
assert index.fact_node_references(identity) == sorted([
    (first, a, "contains_subgraph"), (first, b, "contains_subgraph"),
    (new, c, "contains_subgraph")])
assert index.group_view(first).edge_attr(fact, "weight") == 1
assert index.group_view(new).edge_attr(fact, "weight") == 9
assert recorded.read_view().edge_identity(fact) == identity
assert recorded.read_view().edge_attr(fact, "weight") == 1
assert old.edge_identity(fact) == identity
assert source.initialize_source_identity() == source.source_id
```

## Supporting version references

`GroupMembershipIndex.fact_groups(identity)` returns sorted exact retained source
revisions containing the fact. `fact_node_references` and `fact_edge_references`
return `(supported_revision, root_entity_id, property)` triples. Every result keeps
its exact version pin; a later working-fact edit does not retarget old evidence.
The root entity belongs to the index's captured selection, while the supported
fact belongs to the frozen source namespace. Edge facts remain distinct instances,
including parallel edges with identical endpoints and attributes.

`recursive=True` follows the existing ancestor-reference rules. Direct lookup
reports only direct root references; recursive lookup includes root properties
that reach the supported version through nested groups. Different supported
versions stay distinct even when the same root property reaches both. The method
identifies typed graph references; it does not infer evidence semantics from text,
classify every meta-node as an episode, or impose an application ontology. Filter
or select the intended root episode nodes before building the index when needed.

The index partitions reachable revisions by namespace, then checks membership
only in that source's versions. Building adds O(reachable revisions) namespace
postings; lookup visits versions for the requested namespace plus its output and,
for recursive references, the existing ancestor traversal. It does not build a
posting per fact in every revision. This is not a constant-time all-history lookup.
Indexes remain transient, immutable and rebuilt explicitly.

## Persistence and legacy sources

New graphs receive a UUID once. Complete retained archives, owned restoration,
durable reopen, backup and storage checkpoints preserve it. These copies retain
logical fact identity but keep separate physical write provenance: an old view
cannot authorize writes into a newly restored owner. Explicitly materializing a
new graph from selected data allocates a new namespace. Identity does not imply
synchronized replicas or automatic cross-owner updates. Writable restored copies
represent the same logical source, not independent distributed ID allocators.
Do not independently allocate divergent new facts in such copies and expect
globally distinct identities; explicitly materialize a new source for independent
allocation. Coordinating replicas is outside this embedded identity contract.

Archive document **version 6** preserves qualified owners/sources. Frozen group
document **version 2** includes the source UUID in its revision identity: equal
values and numeric IDs from independent owners no longer alias a source revision.
Sharing within one source/version remains; ordinary value deduplication is
unchanged. Old readers reject these newer records rather than silently dropping
identity. The journal keeps its framing and adds explicit source metadata records.

Legacy archives/journals and group version 1 remain readable with `source_id=None`.
Reading does not invent a UUID. Explicit `initialize_source_identity()` qualifies
the owning graph once; durable initialization syncs one metadata record before
exposing the UUID. Repeated calls return it without appending. It publishes no
property delta/checkpoint and leaves the graph state ID unchanged. A failed,
rolled-back append preserves the old namespace and bytes; an indeterminate write
requires reopening and inspecting the recovered identity before continuing.

Previously captured views and legacy nested source revisions remain unqualified.
Requalifying a destination does not prove the identity of its foreign sources.
Fact queries reject an index containing reachable unqualified revisions rather
than claim a complete negative. Explicitly retain/pin a qualified source revision
and replace/select its references before querying. Group-specific legacy reads
continue to work. Low-level raw snapshots without owner metadata remain
unqualified; no namespace is inferred from an external name or content hash.

Use [atomic evidence creation](atomic-evidence.md) to retain a new source, create
its episode identity and set content in one checked operation. The separate calls
above remain useful for explicit reuse and composition. [Correction/withdrawal](evidence-lifecycle.md) uses existing explicit timed property/reference changes.
