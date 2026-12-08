# Checked raw CSR path readers

Rust callers with their own adjacency buffers can use
`groggy::algorithms::pathfinding::utils::{try_bfs_layers_csr, try_dijkstra_csr}`.
Both return `GraphResult<usize>` containing the number of reachable nodes.
They reuse the same traversal kernels as captured algorithm inputs.

| Input or result | Contract |
| --- | --- |
| CSR layout | Offsets start at zero, are nondecreasing, and end at the neighbor-buffer length; every neighbor is a valid row index. `Csr::validate()` checks the layout. |
| Node mapping | One unique node ID per row; IDs can be sparse and in any order. The source is a row index, not a node ID. |
| Empty topology | `Csr::default()` and offsets `[0]` are valid empty layouts, but neither has a valid traversal source. |
| Direction and edge instances | The supplied CSR determines direction. Parallel occurrences, self-loops and unsorted rows are permitted. |
| BFS distances | One distance per row; `usize::MAX` means unreachable. |
| Dijkstra weights | Pair-keyed weights; omitted pairs default to one. Every traversable weight must be finite and nonnegative, including edges in unreachable components. Unused map entries are ignored. |
| Parallel weights | Every occurrence of the same ordered node pair uses that pair's supplied weight. Use captured graph helpers for per-edge-property/minimum-parallel semantics. |
| Dijkstra distances | One distance per row; infinity means unreachable. Nonfinite accumulated costs fail the whole call. |
| Reusable buffers | Distance and queue/heap buffers clear on failure, retaining capacity. They may grow on successful execution. No partial traversal result is exposed after an error. |

`DijkstraState` is a public opaque queue-entry type so external crates can declare
`BinaryHeap<DijkstraState>`; its fields remain internal. Callers do not need to
construct entries. Both queue and heap are empty after a successful traversal.

The older `bfs_layers_csr` and `dijkstra_csr` signatures remain available. They
return zero and clear both buffers on invalid input; the checked variants expose
the error. Valid computations retain their result conventions.

## Captures and liveness

Raw CSR buffers carry no graph identity, retained-state coordinate, liveness mask,
or graph-type metadata. Structural validation cannot establish those properties.
Use `view.algorithm_input()` when reading graph-owned data: it validates and pins
the selected source, with original IDs and CSR rows available through
`node_ids()` and `csr()`. A retained input remains readable after its owner changes
or deactivates entities. It does not expand to include later creations.

The low-level `Csr::neighbors` accessor remains a trusted-buffer hot path. Validate
caller-owned buffers and check the row index before using it directly.

## Cost

Raw helpers validate the whole topology and unique node mapping on every call.
This costs O(nodes + incidences); ascending IDs validate uniqueness without an
identity allocation, while other row mappings use a temporary O(nodes) set. Dijkstra
also checks each supplied adjacency weight. Captured native execution keeps its
existing validated input boundary and does not repeat these raw-buffer checks.
Explicitly retained prepared inputs are the appropriate route for repeated
analysis of an immutable selection.
