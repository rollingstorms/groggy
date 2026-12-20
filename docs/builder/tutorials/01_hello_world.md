# Tutorial 1: Hello World — Your First Builder Algorithm

## What You’ll Build

Give each node a score equal to its degree divided by the maximum degree in the
selection. On a three-node path, the middle node receives 1.0 and the ends each
receive 0.5.

## Step 1: Create the Builder

```python
import groggy as gr

b = gr.builder("node_popularity")
```

## Step 2: Compute Degrees

```python
nodes = b.init_nodes(default=0)
degrees = b.node_degrees(nodes)
```

These calls record operations. They return plan handles, so use builder
arithmetic on them rather than Python's `sum()` or `max()`.

## Step 3: Normalize and Attach

```python
max_degree = b.core.reduce_scalar(degrees, op="max")
score = b.core.mul(degrees, b.core.recip(max_degree, epsilon=1e-9))
b.attach_as("node_popularity", score)
algorithm = b.build()
```

The attachment asks the plan to write a node property. `build()` does not run
the plan or write the graph.

## Step 4: Run It

```python
graph = gr.Graph()
left, middle, right = graph.add_nodes(3)
graph.add_edge(left, middle)
graph.add_edge(middle, right)

result = graph.view().apply(algorithm)
assert result.get_node_attribute(left, "node_popularity") == 0.5
assert result.get_node_attribute(middle, "node_popularity") == 1.0
assert result.get_node_attribute(right, "node_popularity") == 0.5
```

Read the returned capture for the new score. A selection held before the
attachment still reflects the old graph state.

## Try This Next

Run the same plan on a selection that excludes one of the edges but keeps at least one; the score
depends on degree *in the selection*. To run the plan again after changing the
graph, obtain a fresh selection first.

Next: [PageRank](02_pagerank.md) carries a named value between iterations.
For plans that return subgraphs rather than scores, see [samplers](05_sampler.md).
