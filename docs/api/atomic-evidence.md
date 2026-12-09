# Atomic evidence creation

`Graph.create_evidence(source, *, attrs=None, expected_state=None,
effective_at=None)` and `DurableGraph.create_evidence` retain an immutable source
revision, create an evidence meta-node and set its initial properties as one
checked operation. The native API also accepts a separately prepared
`RetainedGroup::for_evidence` revision. Evidence uses the existing typed
`contains_subgraph` reference; no application ontology or automatic labels are
imposed. A source can contain several node and edge facts.

```python
from groggy import Graph

facts = Graph(directed=True)
facts.add_nodes(2)
edge = facts.add_edge(0, 1, weight=2)
identity = facts.edge_identity(edge)
supported = facts.read_view().select_edges([edge])
episodes = Graph()
before = episodes.read_view()
a = episodes.create_evidence(supported, attrs={"content": "Original source text"},
                             effective_at=10)
b = episodes.create_evidence(supported, attrs={"content": "Independent support"},
                             expected_state=episodes.current_state_id,
                             effective_at=20)
index = episodes.build_group_index()
revision, = index.fact_groups(identity)
assert index.fact_node_references(identity) == [
    (revision, a, "contains_subgraph"), (revision, b, "contains_subgraph")]
assert before.node_ids == []
assert episodes.read_view_at(15).node_ids == [a]
facts.set_edge_attr(edge, "weight", 99)
assert index.group_view(revision).edge_attr(edge, "weight") == 2
assert index.group_view(revision).edge_identity(edge) == identity
assert episodes.get_node_attr(a, "content") == "Original source text"
```

## Identity, clocks and reads

A fact identity is `(source_uuid, entity_domain, allocated_id)`; each reference
also pins the exact supported revision. Renames, property/endpoint edits and
working deactivation do not retarget accepted evidence. Independent graph owners
with identical numbers and values remain distinct. Parallel edges remain separate
facts. Several episodes may reference one revision; each call creates a distinct
meta-node while retained source payloads are reused. Nested sources keep their own
namespaces and version pins. Recursive fact lookup is explicit.

Both the destination and every reachable source revision must be qualified.
Legacy storage remains readable, but evidence creation rejects opaque sources;
qualify their owners explicitly and capture/replace their references as described
in [source identity](source-identity.md). Initialization does not retroactively
qualify an already frozen legacy child.

`effective_at` uses the existing signed-microsecond clock contract. Omitting it
uses one engine-clock default for automatic/durable publication. Manual Graphs
without an explicit time stage the complete change for later publication, matching
other ordinary mutations. `expected_state` rejects a stale accepted head before
acceptance; it is not a request ID. The source's own selected effective/recorded
coordinates remain independent of the evidence node's creation time. Reads and
computations never automatically create evidence or history.

`build_group_index()` captures an immutable transient index. Its `fact_groups`,
`fact_node_references` and `fact_edge_references` report source-correct supported
versions and root references. Rebuild explicitly after changes or reopening.
Captured views/indexes survive owner closure and later edits. Ordinary reference
lookup is broader than evidence: select the desired episode roots when other
application references exist. No per-fact all-history posting or constant-time
history guarantee is introduced.

## Acceptance and recovery

User properties, managed meta identity, source references, effective time and the
applicable schema validate before source registration, ID allocation or publication.
Managed `entity_type`, `external_id` and `contains_subgraph` fields cannot be
supplied as user overrides. In-memory Graph retains its existing explicit
session/call policy model; DurableGraph enforces its installed policy. Schema
labels and required content are caller policy, not an implicit episode schema.

Durable creation appends and syncs one checksummed batch frame containing the new
source documents and meta-node mutation. Repeated retained sources are referenced
without reappending their payloads. Replay validates namespace-qualified hashes,
nested dependencies, references and schema before exposing the recovered graph.
Rejected/rolled-back appends leave bytes, source registration, IDs and graph state
unchanged. An indeterminate write poisons the open owner: reopen and inspect the
recovered result before continuing. Optional retry request IDs are not implemented
by this method. Complete corrupt/forged frames reject without silently repairing
storage.

The existing 256 MiB journal-frame limit applies to the combined encoded payload.
Freezing, normalization, validation and serialization have costs proportional to
the selected data; this is not a streaming import API. FFI releases the GIL while
preparing the immutable source; acceptance uses the existing serialized owner
path. No new concurrency or production-scale performance guarantee is made.

Retained archives, backup, checkpoints and reopen preserve source identity,
content and pins. Explicit branch removal/purge follows existing shared-source and
open-view rules; there are no automatic expiry, permanent audit pins or mandatory
grace periods. Raw text/bytes are retained as supplied until explicit reclamation.
Explicit [correction/withdrawal](evidence-lifecycle.md) reuses timed bulk property/reference changes (checklist 17.2). Low-level
`retain_group` and `create_meta_node` are still available as separate operations;
a Python sequence of those calls is not this atomic acceptance boundary.
