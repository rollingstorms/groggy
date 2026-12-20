# Entity traversal and neighborhood reads

Rust `NodeOperations.neighborhood(hops)` and `shortest_paths(targets)` now use
shared immutable result adapters. Canonical Node, compatibility EntityNode and
inherited node-like defaults retain the same trait methods and result types.
The compatibility wrapper delegates to the shared trait implementations.
These helpers do not introduce new Python node methods.

Current traversal requires an active source. Unknown/inactive centers reject even
for zero hops, and unknown/inactive sources reject even for an empty target list.
Every explicit path target is checked before search. Historical inspection remains
available through retained views; this does not delete or reinterpret inactive IDs.

Neighborhoods retain their specialized type, metadata and existing transient ID.
Directed expansion follows outgoing incidence; undirected expansion follows both
orientations. The result retains induced internal edges, including parallel edges
and self-loops. It freezes its selected values/topology before returning.

Paths use the existing direct shortest-path kernel with its default unweighted
options and tie behavior. They preserve requested target order and repeated
reachable targets; unreachable active targets are omitted. Their names/content IDs
remain unchanged. One immutable default capture is kept alive for the whole batch,
so returned paths share one source instead of copying it for every target.
The existing weak cache introduces no permanent checkpoint or audit pin.

Both operations take a shared owner read rather than a mutable borrow. They work
under an existing shared owner read and do not publish deltas, consume graph node/edge IDs or
change the working graph. Selected subgraph property/topology reads retain old
values after owner edits, removals and branch switches. Current node handles remain
live handles; conversions into other live entities keep their separate contracts.

The owner is restricted to its creating thread. No user callback or asynchronous
yield intervenes between traversal and freezing. Existing explicit writes through
bound selections still use their established provenance/acceptance checks.

See the executable Rust example on `NodeOperations.shortest_paths` and
`tests/entity_traversal_reads.rs` for directed/undirected, loop/parallel, duplicate,
missing/inactive, shared-borrow, branch and value-retention regressions.

Capturing immutable data has a first-use cost. The native benchmark
`GROGGY_ENTITY_READ_CONTROLS=1 cargo bench --bench legacy_path_helpers`
compares cold calls with a caller-held default source on two chain sizes, with and
without properties. Both modes do the same correct frozen work; retained timing
excludes the initial capture. It is not a speed comparison with the former live
result, and it does not measure allocations/RSS or certify production budgets.

The node-helper component covers canonical/compatibility methods above. The direct
Graph and raw sampler routes are covered below; alternate entity conversions,
retained raw readers and broader liveness/adjacency certification remain in their
existing checklist rows.

## Graph and explicit pool/space samplers

Graph.neighborhood, multi_neighborhood, k_hop_neighborhood and unified_neighborhood
capture the receiver once and use the existing GraphView.within_hops traversal.
They bind frozen results directly, including when called under a shared owner's
mutable guard. Explicit seeds validate before statistics or partial output; mixed
valid/invalid batches reject. Multi retains seed order and duplicates, and every
result shares one captured source. Directed expansion follows outgoing incidence;
undirected expansion follows both orientations. Selected edges are induced.

Existing names, specialized IDs and successful-operation counter structure remain.
Statistics time prepared traversal/selection work; source capture is outside that
interval. End-to-end capture costs belong in the benchmark, not a subtraction of
these counters.
Single and k=1 share the existing content ID. The legacy k=0 form keeps only its
center and excludes edges (including loops); unified k=0 retains induced edges
among all centers. Empty multi returns no results and empty unified returns an
empty frozen selection. Python retains its existing empty-center rejection.

Raw NeighborhoodSampler methods capture the supplied GraphPool/GraphSpace and
retained group catalog, rather than reading values from an attached graph. Raw
captures have no checked write provenance. Shared Graph results retain their real
write owner and support the existing explicit checked write methods; old reads
stay immutable. Standalone Graph results and raw snapshots support frozen reads
without a write owner. GraphEntity's required legacy graph_ref slot still uses a
compatibility handle for such standalone results; it is not their data source or
write authority. Conversion to live related entities retains its separate scope.

The Python adapter passes the native frozen selection through rather than
rebuilding membership and capturing again. It keeps the existing return types.

```python
from groggy import Graph

graph = Graph()
graph.add_nodes([{"score": 7}, {"score": 8}])
graph.add_edge(0, 1)
neighborhood = graph.neighborhood([0], radius=1)[0]
graph.set_node_attr(0, "score", 99)
assert neighborhood["score"].to_list() == [7, 8]
```

Native regressions: tests/neighborhood_sampler_reads.rs. Python adapter regressions:
tests/test_neighborhood_sampler_reads.py. The sampler benchmark command is
GROGGY_SAMPLER_READ_CONTROLS=1 cargo bench --bench legacy_path_helpers. It compares
correct cold/retained calls through standalone/shared owners, with all checks and
source acquisition outside retained timing. No allocation/RSS or workload budget
is inferred.
