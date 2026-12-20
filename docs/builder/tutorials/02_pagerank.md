# Tutorial 2: PageRank — Iterative Algorithms with `builder.iterate()`

Use a small PageRank-style exercise to see how values carry between iterations.
For application use, prefer [native PageRank](../../api/pagerank.md), which
documents weighted and personalized behavior, directed edge handling, and
convergence controls. The builder example here uses an unweighted,
directed cycle with a separate isolated node and a fixed iteration budget.

## What You’ll Learn

Initialize every node to `1/n`, distribute scores to neighbors, and carry the
next scores into the following iteration. A damping value of 0.85 follows links
with probability 0.85; the uniform reset probability is 0.15. A node with no
links contributes its score to the dangling mass, which is redistributed
uniformly.

## Complete Example

```python
import groggy as gr

g = gr.Graph(directed=True)
left, middle, right, isolated = g.add_nodes(4)
g.add_edge(left, middle)
g.add_edge(middle, right)
g.add_edge(right, left)

damping = 0.85
b = gr.builder("uniform_pagerank")
nodes = b.init_nodes(default=1.0)
inv_n = b.core.recip(b.graph_node_count(), epsilon=1e-9)
rank = b.var("rank", b.core.broadcast_scalar(inv_n, nodes))
degree = b.node_degrees(nodes)
inv_degree = b.core.recip(degree, epsilon=1e-9)
is_dangling = b.core.compare(degree, "eq", 0.0)
inv_n_nodes = b.core.broadcast_scalar(inv_n, nodes)
reset = b.core.mul(inv_n_nodes, 1 - damping)

with b.iterate(40):
    share = b.core.where(is_dangling, 0.0, b.core.mul(rank, inv_degree))
    incoming = b.graph_ops.neighbor_agg(share, agg="sum")
    dangling = b.core.where(is_dangling, rank, 0.0)
    dangling_total = b.core.reduce_scalar(dangling, op="sum")
    redistribution = b.core.mul(inv_n_nodes, dangling_total)
    next_rank = b.core.add(b.core.mul(b.core.add(incoming, redistribution), damping), reset)
    rank = b.var("rank", next_rank)

b.attach_as("tutorial_rank", rank)
result = g.view().apply(b.build())
scores = {node.id: node.tutorial_rank for node in result.nodes}

assert abs(sum(scores.values()) - 1.0) < 1e-6
assert max(scores[left], scores[middle], scores[right]) - min(
    scores[left], scores[middle], scores[right]
) < 1e-9
assert scores[left] > scores[isolated] > 0
```

## Understanding the Flow

- Degree and the dangling-node mask do not change in this plan, so compute
  them once.
- The loop reads the previous rank, then writes the next rank with
  `b.var("rank", next_rank)`. Rebinding a normal Python name alone does not
  define how a value is carried across runs of a recorded loop.
- Attach only the final score. The intermediate register values do not become
  separate graph edits.

## Performance Note

A compatible `iterate()` body can lower to a native register plan. The example
is about expressing the update, not a speed or convergence guarantee.
Compare results and timings on your own workload if execution mode matters.

Next: [Label propagation](03_lpa.md) shows a different rule, in which a node
can observe changes already made earlier in the same iteration.
