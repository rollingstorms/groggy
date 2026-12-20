# Views and ownership

Groggy separates the graph that accepts writes from the captured state used by a read. A filter, table, matrix or algorithm can keep reading that capture while the graph owner changes.

It helps to name three boundaries:

- **Working state** is what a fresh owner read sees. In default mode a supported
  ordinary write is checked and published when it succeeds. In manual mode the
  working graph can also contain edits that have not been accepted into history.
- **Accepted state** is a state recorded in the graph’s history. A checkpoint
  can identify an accepted state; it is not a second write needed to make a
  default-mode edit visible.
- **Captured state** is what a view observes from a particular source. A capture
  of the working graph can include unpublished manual edits. A captured view
  does not by itself grant write authority or persist data to disk.

| What you hold | What it reads | How changes happen |
| --- | --- | --- |
| `Graph` | The owner's working state | Supported direct methods and checked batches publish through the owner. Manual mode has a separate publication contract. |
| Default `Subgraph` | Captured membership, topology and properties | Supported explicit writes use the associated owner and validate the captured source. The existing selection keeps its original read. |
| `GraphView` | An immutable capture without a write owner | Use an explicit graph operation such as `apply_view_batch` to request a checked change. |
| Explicit connected compatibility selection | The connected owner's state | Consult the connected operation's scope and lifetime contract. |
| Materialized independent graph | Its own state | Writes affect the independent graph. |
| Table or matrix projection | Owned analytical data, with source metadata where supported | An edit changes the analytical value. Graph publication requires explicit writeback. |

`graph.view()` produces the default captured `Subgraph`. `selection.pin_view()` exposes its owner-free `GraphView`. `graph.read_view()` and `graph.query()` also capture reads. The distinction between these types is ownership and supported effects, not whether only a subset of the graph is selected.

Read the [default immutable selection contract](../api/default-immutable-views.md) for the exact entry points and [checked view writes](../api/pinned-view-writes.md) for stale-source rejection. Use the [views and queries reference](../api/topics/views.md) to find filtering, ordering, traversal, set operations, indexes and patterns.

## Staged changes inside an operation

An atomic builder or pipeline can have changes that are staged but not yet published. Documentation that refers to **pending topology**, **pending properties** or **pending computation** describes that execution state. It is not a label for unfinished documentation.

Supported later steps can read earlier staged changes. On acceptance, the operation publishes at its documented boundary; on failure, its atomic changes are discarded. Support varies by execution route, so consult the [execution contracts](../api/topics/execution.md) and [capability matrix](../api/capability-matrix.md).

## Historical captures

An effective-time read reconstructs a state using the selected history context. It does not move the current graph owner. Branch checkout and restoration are separate operations with explicit effects.

See [effective-time reads](../api/effective-time-reads.md), [branches and restoration](../api/topics/history.md), and [retained groups](../api/topics/hierarchy.md). Retaining a group revision makes hierarchical expansion use that revision rather than whatever the owner contains later.
