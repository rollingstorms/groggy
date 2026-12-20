# Architecture Deep Dive

## The Three-Tier System

Groggy is an embedded engine, not a client for a separate graph service. The
Python API runs in the application process, PyO3 bridges to Rust, and the Rust
core owns graph state and the rules for reading and changing it.

```text
Python calls and integrations
          │
          ▼
PyO3 argument conversion, errors and ownership
          │
          ▼
Rust graph state, checked changes, algorithms and storage
```

## Layer 1: Rust Core

### Core Components

#### 1. GraphSpace

`GraphSpace` represents the graph's structural state: which entities are
present and how edges connect them. Allocation of an ID and membership in the
current state are different questions. An ID can be absent from the working
graph but still appear in retained history.

#### 2. GraphPool

`GraphPool` holds allocated graph data and property storage. Property columns
are kept separately from topology; the graph selects which values and entities
are visible in its current state. The public write APIs coordinate changes
rather than letting the conditions of a low-level storage operation dictate
graph-level publication.

#### 3. HistoryForest

`HistoryForest` tracks accepted history and branch relationships. The engine
can resolve retained graph states and effective-time reads without moving the
working graph. Branch checkout, tracked restoration, history collection and
storage maintenance are explicit operations, with distinct effects. See
[History, time and branches](../api/topics/history.md).

#### 4. Algorithm Implementations

Rust implements traversal, analytics, numerical operations and checked batch
execution. Which state an algorithm sees depends on its entry point: a capture
stays pinned, while a supported step inside an atomic operation can read changes
staged by an earlier step. The [execution contracts](../api/topics/execution.md)
give the scope of that support.

## Layer 2: FFI Bridge (PyO3)

The binding translates values and errors, selects the appropriate native
entry point, and manages Python object lifetimes. It can release the GIL for
supported detached computations. This is not a blanket promise of concurrent
access to a graph owner: checked writes and thread-confined objects retain
their ownership rules. See [Trait-backed delegation](trait-delegation.md) and
[Python owner lifetimes](../api/python-owner-lifetimes.md).

## Layer 3: Python API

### Core Objects

The Python API exposes working graphs, captured selections, tables, matrices,
and analysis results. A method name alone does not say what it can mutate.
A table projection may carry the identity needed for an explicit graph write;
that identity does not make editing the table a graph write. The
[object map](connected-views.md) and [ownership guide](views-and-ownership.md)
cover the distinction.

## Data Flow

### Example: Adding a Node with Attributes

In the default mode, a supported write goes through checked preparation and
publication: the graph accepts the topology and property changes together. A
fresh read can see an accepted ordinary write without a separate `commit()`.
An existing capture remains at the state it read, and a rejected atomic
operation does not partially update the owner. Read the
[publication contract](../api/publishing-writes.md) for manual mode and
checkpoint behavior.

### Example: Running Connected Components

A component computation uses the topology in the scope supplied to it. The
returned grouping can be inspected or turned into tables; it is not itself a
published change. Where an algorithm offers a supported explicit write, follow
that entry point's output and effect contract. See the
[algorithm guide](../guide/algorithms.md).

## Performance Characteristics

Bulk operations can avoid per-item calls across the Python/Rust boundary.
A read capture may retain source storage, and another view may share that
capture. It does not follow that initial capture, projection, conversion,
archive or recovery is zero-copy or constant time. Use the
[benchmarks](../benchmarks/index.md) for measured workloads and their limits.

## Memory Management

A captured selection can keep its source state alive after the graph changes;
dropping the working owner is not the same as dropping all captured data.
Separately, retained history or archive roots can keep durable data reachable.
For storage maintenance, start with [Persistence and reclamation](../api/topics/storage.md).

## Key Design Decisions

1. Keep graph semantics in the native core and translation at the FFI boundary.
2. Store structure and properties separately so graph and column operations can
   use data suited to each operation.
3. Make the source of a read and the owner of a write explicit. Reuse captured
   data when supported; materialize an independent object when that is the
   intended result.

## Next Steps

Read [Views and ownership](views-and-ownership.md), then compare
[immutable reads](../immutable-read-views.md) with the
[end-to-end core workflow](../api/core-release-workflow.md).
