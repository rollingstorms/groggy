# Effective timestamps for direct builder attachments

`core.attach_node_attr` and `core.attach_edge_attr` accept an optional
`effective_at` signed integer in Unix microseconds. Node maps, ordered node columns
and edge maps use the existing canonical property staging boundary. Explicitly
timed attachments require `atomic=True` and `persist=True`. Omitting the parameter
retains existing execution and default batch-clock behavior.

```python
from groggy import Graph, GraphBatch
from groggy.builder import step_pipeline


def timed_attachment_step(kind, **params):
    return {"id": kind, "params": params}


graph = Graph()
initial = GraphBatch(effective_at=0)
a = initial.add_node()
b = initial.add_node()
initial.add_edge(a, b)
graph.writer().apply_batch(initial)
head = graph.current_state_id
operation = step_pipeline("timed computed properties", [
    timed_attachment_step("core.init_nodes", target="scores", value=9),
    timed_attachment_step("core.attach_node_attr", source="scores", attr="score", effective_at=40),
    timed_attachment_step("core.init_edges", target="weights", value=2),
    timed_attachment_step("core.attach_edge_attr", source="weights", attr="weight", effective_at=80),
], atomic=True)
graph.apply(operation)
assert graph.current_state_id == head + 1
assert graph.read_view_at(39).node_attr(0, "score") is None
assert graph.read_view_at(40).node_attr(0, "score") == 9
assert graph.read_view_at(79).edge_attr(0, "weight") is None
assert graph.read_view_at(80).edge_attr(0, "weight") == 2
```

Each attachment sets one effective time for its supplied rows. Different attachment
stages may supply different times within the same publication. The canonical
coordinator retains its existing temporal rules: topology clocks must preserve
endpoint lifetimes; property changes outside an entity's effective active lifetime
remain retained in accepted history but do not carry into a later activation in
effective-time reconstruction. Accepted-state and effective-time reads remain
distinct. Provisional rows use the same rule. A later assignment to the same
key replaces its pending value **and** clock; omitting its time restores the batch
clock. This is one final assignment per key, not a history record for every
intermediate computation. Separate accepted writes at an identical effective time
use the established later-accepted-write tie rule.

All targets are validated before staging, including fixed child-frame confinement.
Invalid clocks, timeline conflicts, unsupported logical values, late errors and
cancellation retain whole-run rollback. Existing immutable views keep their prior
values; archive/history reconstruction retains accepted explicit clocks.

The only supported attachment parameters are `source`, `attr`, and `effective_at`.
Unknown keys and noninteger clock values reject during construction rather than
being ignored. Omit an unused optional clock; an explicit null is not a timestamp.
Ordinary untimed/transient attachments retain their existing behavior. Direct
non-atomic timed computation remains explicit through ordinary graph writer/batch
APIs, or by making the builder atomic.

## Public edge-value builder methods

`builder.init_edges(value)` and `builder.graph().edges(value)` initialize values
for the selected edge instances. `builder.attr.save_edge(name, values)` lowers
to the existing native edge attachment. The native kernels own value typing,
selection checks, transient outputs and publication; Python only records and
translates the plan.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph(directed=True)
graph.add_nodes(2)
graph.add_edges([(0, 1), (0, 1), (1, 1)])
prior = graph.read_view()
builder = AlgorithmBuilder("edge values")
weights = builder.graph().edges(1.0000000000000002)
builder.attr.save_edge("weight", weights)
graph.view().apply(builder.build(atomic=True), persist=True)
assert graph.get_edge_attr(1, "weight") == 1.0000000000000002
assert prior.edge_attr(1, "weight") is None
```

These facade methods retain the existing default batch-clock behavior. Explicit
per-attachment timestamps continue through the native step interface above.
`persist=False` returns owned edge output columns without writing properties;
`persist=True` follows the selected ordinary or atomic publication mode. A
persistent call need not retain an extra transient output column in its profile.
Legacy and IR builders use the same native operations. Nested loops use ordinary
native body execution when the register compiler cannot encode an operation.
Passing a node map to `save_edge` rejects through native type checking; atomic
runs discard earlier staged writes. Foreign builder handles reject before a save
step is recorded. General grouping, convergence and other unported facade routes
retain their documented current boundaries.

## Public bulk setters

The attribute facade forwards the same optional clock on node and edge updates:
`builder.attr.save(name, values, effective_at=...)` and
`builder.attr.save_edge(name, values, effective_at=...)`. The timestamp applies
to all rows in that stage. Omit it or pass `None` to use the engine clock.
Boolean, non-integer and out-of-i64-range timestamps reject before recording.

```python
from groggy import Graph, GraphBatch
from groggy.builder import AlgorithmBuilder

graph = Graph()
initial = GraphBatch(effective_at=0)
initial.add_node()
graph.writer().apply_batch(initial)
builder = AlgorithmBuilder("timed bulk update")
with builder.iterate(2):
    builder.attr.save("score", builder.init_nodes(9), effective_at=40)
graph.apply(builder.build(atomic=True), persist=True)
assert graph.read_view_at(39).node_attr(0, "score") is None
assert graph.read_view_at(40).node_attr(0, "score") == 9
```

Explicitly timed facade setters retain the same persistent-atomic requirement as
the direct native API. An unsupported execution mode rejects before publication.
Ordinary loop lowering keeps attribute attachments on the canonical native
attachment path. The current register `StoreNodeProp` instruction stores a named
intermediate binding, not a graph attribute; automatic compilation therefore
refuses bodies containing attribute attachment instead of silently substituting
that instruction. The ordinary body preserves actual writes, exact imported
values, timestamps and the existing one-acceptance boundary. Compiled aliases
and other supported register operations remain available.
