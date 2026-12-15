# Native entity traversal reads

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

Scope: the four canonical/compatibility node adapter routes. Direct low-level
NeighborhoodSampler/Graph sampler APIs, alternate native entity conversions,
retained raw readers and broader liveness/adjacency certification remain in their
existing checklist rows. This closes this adapter component, not those parents.
