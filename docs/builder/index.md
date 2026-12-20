# Algorithm Builder DSL

The Builder lets you describe a graph computation in Python and run its supported
steps in Rust. Reach for it when a built-in algorithm is only one part of the job:
for example, load an attribute, combine it with node degree, then save a score.
If you only need PageRank, use the [native implementation](../api/pagerank.md).

## Quick Start

Start with the [Builder Quick Start](QUICKSTART.md) for a complete example.
For a shorter walkthrough of the same approach, see
[Hello World](tutorials/01_hello_world.md).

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
