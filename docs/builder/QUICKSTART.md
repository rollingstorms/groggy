# Builder DSL Quick Start

Build a normalized degree score for a three-node path. This example uses the
plain builder API; you don't need a decorator.

## Installation

Use Groggy 0.6. For an unpublished candidate or a supported Python and platform
combination, follow the [installation guide](../install.md).

## Your First Algorithm

```python
import groggy as gr

graph = gr.Graph()
left, middle, right = graph.add_nodes(3)
graph.add_edge(left, middle)
graph.add_edge(middle, right)

b = gr.builder("degree_score")
nodes = b.init_nodes(default=0)
degree = b.node_degrees(nodes)
max_degree = b.core.reduce_scalar(degree, op="max")
score = b.core.mul(degree, b.core.recip(max_degree, epsilon=1e-9))
b.attach_as("degree_score", score)

result = graph.view().apply(b.build())
assert result.get_node_attribute(left, "degree_score") == 0.5
assert result.get_node_attribute(middle, "degree_score") == 1.0
assert result.get_node_attribute(right, "degree_score") == 0.5
```

`degree` and `score` are plan variables, not Python arrays. The result is
available only after execution. Here, the three degrees are 1, 2, and 1, so
the middle node gets the maximum normalized score.

## Core Concepts

- **Inputs are scoped.** Run the plan on a selected subgraph to compute degree
  within that selection. Use a fresh `graph.view()` for the whole active graph.
- **Computation and publication are separate.** Arithmetic produces a
  working value; `attach_as` asks the plan to write a graph property.
- **Results are captured.** Applying a plan with an attachment leaves earlier
  views unchanged. Read the returned selection for its new properties.
- **Use explicit iteration.** `with b.iterate(k):` records a native loop rather
  than building the same steps repeatedly in a Python loop. When carrying a
  named value forward, use the pattern in the
  [PageRank tutorial](tutorials/02_pagerank.md).

## Common Patterns

| Goal | Start here |
| --- | --- |
| Score nodes from topology | [Degree score](tutorials/01_hello_world.md) |
| Carry values across iterations | [PageRank](tutorials/02_pagerank.md) |
| Update nodes in place during an iteration | [Label propagation](tutorials/03_lpa.md) |
| Combine attributes and topology | [Custom metrics](tutorials/04_custom_metrics.md) |
| Return selections rather than scores | [Sampler pipelines](tutorials/05_sampler.md) |

## Next Steps

The [execution guide](../guide/builder.md) explains when to request an atomic
plan and how durable execution differs. Look up exact operations in the
[execution reference](../api/topics/execution.md).
