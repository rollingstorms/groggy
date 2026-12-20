# Tutorial 5: Sampler Pipelines

A sampler selects graph subsets. This example expands one 1-hop neighborhood
per seed, then samples within each root's neighborhood. Sampling reads the
selected graph; this plan does not attach properties or publish a graph version.

## What You’ll Build

One sample containing up to two nodes for each node in a three-node path.

## Steps 1–4: Build and Emit Neighborhood Samples

```python
import groggy as gr

b = gr.builder("sample_each_neighborhood")
seeds = b.iterate_nodes()
neighborhoods = b.neighbors(seeds, hops=1)
samples = neighborhoods.map(lambda child: child.sample_nodes(count=2, seed=42))
b.emit_subgraphs(samples, mode="per_item")
sampler = b.build_sampler()
```

The callback defines one child plan. At execution, that plan is applied within
each selected neighborhood, so a sampled node cannot come from an unrelated
part of the graph. Use `mode="unified"` when you want one output selection
combining the selected items instead.

## Step 5: Run the Sampler

```python
g = gr.Graph()
left, middle, right = g.add_nodes(3)
g.add_edge(left, middle)
g.add_edge(middle, right)

before = g.current_state_id
result = g.view().sample(sampler)
assert len(result) == 3
assert all(1 <= len(sample.node_ids) <= 2 for sample in result)
assert g.current_state_id == before
```

Each sample is an immutable read. Later edits do not change its contents; run
again from a fresh selection when you want to see those edits.

## Key Takeaways

- `iterate_nodes()` creates seed selections; `neighbors(...)` expands them
  within the parent selection.
- `map(...)` records a scoped child pipeline, not a Python callback for every
  node during execution.
- `build_sampler(atomic=True)` is available for the supported atomic subset;
  on a durable store, use `sampler.run_durable(store)`. That method returns a
  list of immutable `GraphView` objects rather than a `SubgraphArray`.

See [bounded selector contracts](../../api/builder-subgraph-sampling.md) for
exact edge scope, ownership, and durable behavior.
