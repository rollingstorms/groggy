# Grouped builder values

`builder.attr.groupby(labels)` captures the labels at that statement. Its
`sum(values)`, `mean(values)`, `min(values)`, `max(values)` and `count(values)`
methods return ordinary node-valued handles. Each node receives its group's
aggregate. Arithmetic, subsequent grouping and explicit attribute updates can
consume those results. A compact one-row-per-group result uses the existing
table grouping API instead.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph()
graph.add_nodes(3)
for node, team, value in [(0, "a", 2), (1, "b", 8), (2, "a", 4)]:
    graph.set_node_attr(node, "team", team)
    graph.set_node_attr(node, "value", value)

builder = AlgorithmBuilder("center within team")
teams = builder.attr.groupby(builder.attr.load("team"))
values = builder.attr.load("value")
builder.attr.save("centered", values - teams.mean(values))
graph.apply(builder.build(atomic=True))
assert [graph.get_node_attr(i, "centered") for i in range(3)] == [-1., 0., 1.]
```

## Identity, keys and missing values

- Labels and values must contain exactly the same unique node IDs. Alignment is
  by identity, never row position. Results are node maps like ordinary
  loaded attributes; emitted pairs use sorted IDs. A subset is allowed, but every ID must belong
  to the invocation's working selection.
- Keys are integer, finite f64, boolean, text or null. Equality and hashing use
  the table engine's typed attribute rules. Null forms its own group. Lists,
  JSON and nonfinite numeric keys are rejected. No key is stringified or
  narrowed to f32.
- Numeric reductions follow table grouping: null and nonnumeric values are
  skipped. An all-nonnumeric group returns null. `count` counts all rows,
  including null and nonnumeric cells. Nonfinite floating values are rejected.
- Sum and extrema preserve integer outputs where the table engine does;
  overflowing sums fail. Mean uses the shared checked f64 reduction.
- Empty inputs produce an empty node map. Missing IDs, duplicates, invalid
  keys, numeric failures and cancellation never install a partial result.

## Execution and ownership

Grouping and aggregation run in Rust through the shared native table kernels.
Python records handles and stage parameters. Label aliases retain immutable
values if their original logical variable is rebound later. Each aggregation
reads the supplied values when its stage executes.

The stage runs in ordinary native bodies, including nested loops and the memory
and durable pipeline adapters. Grouping is a standalone builder operation, not
an operation inside a per-node message block. Until numeric IR models grouped
values, the builder preserves the submitted statement order rather than
optimizing these stages through that IR.

`persist=False` emits transient attribute outputs; it does not publish history.
An atomic persistent application accepts its explicit updates together or fails
without accepting them. Grouping creates no implicit cache, checkpoint or run
record. The group handle is a reusable binding within the plan, not a persisted
index; group partitions are computed for each aggregate.
