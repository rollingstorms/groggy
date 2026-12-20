# Temporal Extensions Guide

Run the Python examples in order: the later patterns reuse the graph from Pattern 1.

## Overview

Start with the question you need to answer. “What did accepted state 7 contain?”
is not the same as “What was effective at time T?” A correction can be recorded
today and take effect yesterday. Groggy keeps these coordinates distinct.

## Core Concepts

### 1. Temporal Snapshots

- `snapshot_at_commit(state_id)` selects a retained accepted version by ID.
  Use the ID when you must be able to name the exact version later.
- `snapshot_at_timestamp(seconds)` selects the latest eligible accepted version
  on the current branch's first-parent lineage by recorded Unix **seconds**.
- `read_view_at(effective_at, recorded_by=...)` reconstructs the selected lineage
  at an application time. Both coordinates are signed Unix **microseconds**;
  the optional recorded cutoff excludes changes recorded after that instant.

See [selected state reads](../api/branch-state-reads.md) and
[effective-time reads](../api/effective-time-reads.md) for empty results, branches
and equal timestamps.

### 2. Temporal Index

Build `g.build_effective_index()` when you need repeated effective-time reads,
event windows or activation intervals on one frozen lineage. It does not pick
up later writes. Build it again when you need a new capture.
`build_temporal_index()` addresses recorded states instead; do not substitute
one index for the other. See the [effective-time index contract](../api/effective-time-indexes.md).

### 3. Temporal Scope

An effective-time view pins a branch, accepted head and time coordinates. Pick
that view first, then use supported filters, traversal or table projections on
it. This is a read: it does not check out a branch, publish a delta or grant
write authority over the current head.

### 4. Temporal Delta

A version's typed delta records accepted changes. A materialized state is the
graph those changes describe at a chosen coordinate. Effective-index event rows
identify changes and their clocks; they are not before/after value records.
See [publication metadata](../api/publishing-writes.md#effective-and-recorded-time)
and [property history](../api/property-history.md).

## Common Patterns

### Pattern 1: Time-Travel Queries

This example uses small, synthetic microsecond timestamps to keep the
difference between acceptance order and effective order visible.

```python
from groggy import Graph, GraphBatch

g = Graph(directed=True)
initial = GraphBatch(effective_at=10)
source = initial.add_node(score=1)
target = initial.add_node()
initial.add_edge(source, target)
first = g.writer().apply_batch(initial)["state_id"]

g.writer().set_node_attr(0, "score", 3, effective_at=30)
index_before_correction = g.build_effective_index()
g.writer().set_node_attr(0, "score", 2, effective_at=20)

assert g.snapshot_at_commit(first).node_attr(0, "score").value == 1
assert index_before_correction.read_view_at(25).node_attr(0, "score") == 1
assert g.read_view_at(25).node_attr(0, "score") == 2
assert g.read_view_at(35).node_attr(0, "score") == 3
```

### Pattern 2: Change Detection

Compare equivalent selections at two coordinates when you need to know whether
an outcome differs. Use an event query when you also need to account for
intermediate changes that cancel out. See [temporal diffs](../api/topics/history.md)
for the supported graph diff and lifecycle contracts.

### Pattern 3: Attribute Timelines

An absent attribute and an explicitly stored null are different. For intervals
of presence or value, use the [property interval APIs](../api/property-intervals.md)
rather than assuming a gap in an event list is a stored null.

### Pattern 4: Temporal Neighbor Queries

Read topology at the intended effective time before running a graph operation.
This finds reachability in one snapshot; it is not a traversal that advances
time along its edges.

```python
assert g.read_view_at(25).bfs_distances(0) == [(0, 0), (1, 1)]
```

### Pattern 5: Window Aggregations

Count matching event rows if the question is how many changes occurred.
Do not treat an event count as a count of entities active throughout a window.

```python
index = g.build_effective_index()
changes = index.node_events(0, 20, 30)
assert [item["effective_at"] for item in changes] == [20, 30]
assert all(item["name"] == "score" for item in changes)
```

## Best Practices

- Use a state ID to reproduce a specific accepted version and explicit
  effective/recorded coordinates to reproduce a time-based analysis.
- Keep pinned results as long as their exact inputs matter. Rebuild a historical
  index when inputs change; do not assume a pinned index is a live cache.
- Qualify performance with the history length, selected lineage, property
  payload, and cold versus repeated reads. See the
  [performance cookbook](performance-cookbook.md).

## Temporal Contract

Captured reads remain stable across later writes and branch switches. Effective
event-window bounds are inclusive; activation intervals are half-open, with
`None` for an open end. A recorded cutoff applies only if explicitly supplied.
For persistent recovery, use the supported [archive or journal format](../api/topics/storage.md),
not a table bundle treated as a history backup.

## Troubleshooting

If a timestamp unexpectedly finds no version, verify the clock, its units and
the branch's lineage. If a result misses a late correction, check whether you
are using an older pinned index or an explicit recorded cutoff. If memory grows
while exploring history, check how many views, projections and indexes you
retain at once, in addition to the graph's retained history.

## Examples

Use the workflow above to compare a backdated correction with the earlier
accepted state, then see the [embedded release workflow](../api/core-release-workflow.md)
for a complete checked-write, restore and reopen example.

## Integration with Algorithms

For a historical algorithm or a pipeline, pin the read coordinate separately from
any explicit write destination. Supported temporal producers have narrower
execution domains than arbitrary Python callbacks; check the
[execution contracts](../api/topics/execution.md) before composing a pipeline.

## See Also

- [History, time and branches](../api/topics/history.md)
- [Temporal window intervals](../api/property-intervals.md)
- [Views and ownership](../concepts/views-and-ownership.md)
