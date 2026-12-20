# Algorithm Builder DSL

Use the Builder when you want to **combine graph operations into a reusable
computation**. For example, you might count each node's neighbors, combine that
count with an attribute, and save the resulting score. For a single operation,
try the [built-in algorithms](../guide/algorithms.md) first.

## Quick Start

Run this with [Groggy 0.6](../install.md). On a three-node path, the two
endpoints have degree 1 and the middle node has degree 2.

```python
import groggy as gr

graph = gr.Graph()
left, middle, right = graph.add_nodes(3)
graph.add_edges([(left, middle), (middle, right)])

builder = gr.builder("save_degree")
nodes = builder.init_nodes(default=0)
degree = builder.node_degrees(nodes)
builder.attach_as("neighbor_count", degree)

result = graph.view().apply(builder.build())
assert [result.get_node_attribute(node, "neighbor_count")
        for node in (left, middle, right)] == [1, 2, 1]
```

The Builder calls above describe the work; `apply()` runs it. The
`attach_as()` step writes the computed counts back to the graph. Read the
returned selection to see those counts: views captured before the write do
not change.

Next, [normalize the degree scores](QUICKSTART.md), or
[combine topology with node attributes](tutorials/04_custom_metrics.md).

## Key Concepts

### Subgraph-First Philosophy

A builder plan runs against a selection. On a subgraph, degree and neighbor
calculations use that selection's topology, not edges outside it. Start with
`graph.view()` if the plan should see the whole graph. Apply a writing plan to
a fresh working-graph selection, not an old capture.

### VarHandle: The Core Abstraction

Builder calls such as `b.init_nodes(default=0)` return handles to values the
plan will produce. A handle is not a Python list or a computed value. Compose
it with builder operations such as `b.core.mul(...)`; read the values from
the result after applying the plan.

### Trait-Based Operations

A plan may combine graph, arithmetic, selection, and attachment operations.
Whether a step accepts a particular value, or can run atomically or durably,
depends on its documented contract. A name appearing in the API reference is
not a guarantee that every combination is supported.

## Architecture

1. Define steps with `gr.builder(name)`.
2. Use `build()` for an algorithm or `build_sampler()` for a sampler.
3. Apply the resulting handle to a selection. Read the returned result, not
   the older capture, for newly attached properties.

`attach_as()` requests a graph write; it is not a temporary variable assignment.
An ordinary held selection keeps reading captured values after the owner changes.
Use a fresh selection for the next write. Request `build(atomic=True)` when
supported steps must be accepted together, or not at all. See [atomic
pipelines](../api/atomic-pipelines.md) and [durable pipelines](../api/durable-pipelines.md)
for the allowed effects and entry points.

## Documentation Structure

- [Quick Start](QUICKSTART.md) for a first plan.
- [Tutorials](tutorials/README.md) for iteration, async updates, custom scores, and sampling.
- [Builder DSL and Batch Executor](../guide/builder.md) for execution and compatibility.
- [Execution reference](../api/topics/execution.md) for supported steps, clocks, and results.

## Performance Characteristics

Supported loops can lower to native register plans. Other supported ordinary
bodies can run as native steps. That is distinct from machine-code JIT, which
is deferred. Plan construction, graph shape, attribute effects, and iteration
count all matter; measure your workload before drawing performance conclusions.

## Migration from Old Syntax

Some older tutorials define algorithms with a decorator and fluent subgraph
expressions. The reader-facing examples here use `gr.builder(...)` directly
so you can see which steps the plan records, which results it attaches, and
when it runs. When porting an older example, verify the result on a small
graph rather than assuming a similarly named helper has identical behavior.
