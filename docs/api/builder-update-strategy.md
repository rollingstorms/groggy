# Builder update strategy

`builder.iter.strategy("sync")` selects synchronous visibility for subsequent
`builder.message_pass(...)` contexts that omit `ordered`. Each node reads the
block input, including values of neighbors updated earlier in the same sweep.
`strategy("async")` selects ordered visibility: later nodes see earlier updates.
Both modes currently execute serially; `async` does not start background tasks
or make updates concurrent.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph(directed=True)
graph.add_nodes([{"score": 1}, {"score": 2}, {"score": 3}])
graph.add_edges([(0, 1), (1, 2)])
builder = AlgorithmBuilder("synchronous sweep")
builder.iter.strategy("sync")
values = builder.attr.load("score")
with builder.message_pass(values, include_self=False, direction="in") as messages:
    messages.apply(builder.graph_ops.neighbor_agg(values, "sum"))
builder.attr.save("answer", values)
graph.apply(builder.build(atomic=True))
assert [graph.get_node_attr(i, "answer") for i in range(3)] == [0, 1, 2]
```

For the same graph, `"async"` produces `[0, 0, 0]`: the first zero propagates
through the ordered sweep. These are the existing native Jacobi/Gauss-Seidel
kernels; the setter now selects their recorded default.

## Scope and precedence

- Explicit `message_pass(..., ordered=True/False)` takes precedence. `None` or
  omission captures the builder's current default when the context is created.
- Without a strategy call, the historical ordered default remains. Calling
  `strategy()` explicitly selects its documented `"sync"` default.
- A change affects subsequently created contexts in that builder. Previously
  recorded contexts/plans and other builders retain their modes. The mode is
  serialized into the ordinary execution block, so durable execution has the
  same behavior without retaining a Python builder.
- Strategy does not alter ordinary column arithmetic, loop iteration limits,
  explicit neighbor-mode operators or transaction/publication policy. It is a
  message-visibility default, not a scheduler for every operation.
- Unknown/non-string modes fail without changing the current selection. Calling
  the setter inside a per-node message block rejects before changing it.

Normal/atomic and transient/persistent execution retain the existing coordinated
update guarantees. This adds no executor, scheduler, thread pool or hidden state
on the graph owner.
