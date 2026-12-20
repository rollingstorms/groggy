# Tutorial 3: Label Propagation — Async Updates with `map_nodes`

Use label propagation to see what an asynchronous update means in a recorded loop. With `async_update=True`, a node can see labels changed earlier in the same pass. This is an update rule, not a promise of convergence or acceleration.

## What You’ll Learn

- Initializing unique labels with `init_nodes(unique=True)`
- Using `map_nodes` with `async_update=True` for in-place iteration
- Running iterative community detection with `subgraph.apply(algo)`

## Prerequisites

- [Tutorial 2: PageRank](02_pagerank.md)
- Basic sense of community detection

## Step 1: Builder Setup

```python
import groggy as gr

b = gr.builder("lpa_builder")
max_iter = 10
```

## Step 2: Unique Starting Labels

```python
labels = b.init_nodes(unique=True)  # each node gets a distinct ID
```

## Step 3: Async Label Updates

```python
with b.iterate(max_iter):
    labels = b.map_nodes(
        "mode(labels[neighbors(node)])",
        inputs={"labels": labels},
        async_update=True,  # nodes see earlier updates in the same pass
    )
```

- `mode(...)` picks the most common neighbor label.
- `async_update=True` applies updates in-place during the iteration—closer to classic LPA behavior and batchable when supported.

## Step 4: Attach and Build

```python
b.attach_as("community", labels)
lpa_algo = b.build()
```

## Step 5: Run on a Graph

```python
graph = gr.Graph()
left, right = graph.add_nodes(2)
graph.add_edge(left, right)
result = graph.view().apply(lpa_algo)
labels = {node.id: node.community for node in result.nodes}
assert labels[left] == labels[right]
```

## Variations

- **Synchronous update:** set `async_update=False` to update all nodes simultaneously each iteration.
- **Iteration budget:** increase `max_iter` for tougher graphs; LPA often stabilizes quickly.
- **Post-processing:** attach sizes per community by running a follow-up builder that counts labels and writes a size attribute.

## Tested Reference Snippet (from tests)

```python
def build_lpa(builder, iterations=10):
    labels = builder.init_nodes(unique=True)
    with builder.iterate(iterations):
        labels = builder.map_nodes(
            "mode(labels[neighbors(node)])",
            inputs={"labels": labels},
            async_update=True,
        )
    builder.attach_as("community", labels)
    return builder

repeat = build_lpa(gr.builder("lpa_factory"), iterations=10).build()
second_result = graph.view().apply(repeat)
assert {node.community for node in second_result.nodes} == {labels[left]}
```

## Performance Note

Compatible native loop bodies can use the Batch Executor. A fixed iteration budget is not a convergence test; node order and tie handling can also affect community labels. For built-in options, see the [algorithms guide](../../guide/algorithms.md).

## Recap

- Use `init_nodes(unique=True)` for seed labels.
- `map_nodes(..., async_update=True)` allows later nodes in a pass to see earlier updates.
- Attach with `attach_as` and run with `subgraph.apply`.

Next: [Tutorial 4: Custom Metrics](04_custom_metrics.md) to compose multi-step pipelines and wrap them in reusable factories.
