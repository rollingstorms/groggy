# Builder DSL Tutorials

Hands-on walkthroughs for Groggy’s Builder DSL. You’ll build real algorithms using the current builder API (`gr.builder(...)`, `builder.iterate`, `map_nodes`, `attach_as`) and run them with `subgraph.apply(algo)`. Examples use Rust-backed steps. Compatible loops can lower to native register execution; sampler APIs return selections rather than scores.

## Tutorial Series

### [1. Hello World - Your First Algorithm](01_hello_world.md)
**Time:** 15 minutes · **Difficulty:** Beginner  
Build a normalized degree score using `init_nodes`, `node_degrees`, checked arithmetic, and `attach_as`.

### [2. PageRank - Iterative Algorithms](02_pagerank.md)
**Time:** 30 minutes · **Difficulty:** Intermediate  
Use `builder.iterate()` plus neighbor aggregation to express iterative PageRank with an explicit carried rank and reset term.

### [3. Label Propagation - Asynchronous Updates](03_lpa.md)
**Time:** 25 minutes · **Difficulty:** Intermediate  
Implement LPA with `map_nodes(async_update=True)` to model in-place label changes per iteration.

### [4. Custom Metrics - Advanced Compositions](04_custom_metrics.md)
**Time:** 45 minutes · **Difficulty:** Advanced  
Combine steps into multi-part metrics, wrap builder factories for reuse, and mix pre/post-processing around native algorithms.

### [5. Sampler Pipelines](05_sampler.md)
**Time:** 20 minutes · **Difficulty:** Intermediate  
Build a subgraph sampler with neighborhoods and per-item mapping.

## Learning Path

```
Start → Hello World
   → PageRank (iterative) ↘
   → Label Propagation      ↘ either order
   → Custom Metrics → API / your own pipelines
```

## Quick Reference (Builder API)

- Create builder: `b = gr.builder("name")`
- Initialize: `vals = b.init_nodes(default=1.0, unique=False)`
- Load attrs: `weights = b.load_attr("weight", default=1.0)`
- Neighbor map: `sums = b.map_nodes("sum(ranks[neighbors(node)])", inputs={"ranks": ranks})`
- Async map: `labels = b.map_nodes("mode(labels[neighbors(node)])", inputs={"labels": labels}, async_update=True)`
- Arithmetic: `b.core.add/mul/sub/div(vals, scalar_or_var)`
- Reduce: `denominator = b.core.reduce_scalar(vals, op="max")`
- Attach: `b.attach_as("attr_name", vals)`
- Loops: `with b.iterate(k): ...` (enables Batch Executor when compatible)
- Run: `algo = b.build(); result = graph.view().apply(algo)`
- Samplers: `sampler = b.build_sampler(); samples = graph.view().sample(sampler)`

## Prerequisites

- A supported interpreter and Groggy 0.6; see [installation](../../install.md).
- Basic graph concepts and Python familiarity

## Getting Help

- [Builder guide](../../guide/builder.md)
- [Algorithms guide](../../guide/algorithms.md)
- [Execution reference](../../api/topics/execution.md)
- [GitHub issue tracker](https://github.com/rollingstorms/groggy/issues)

Ready? Start with [Tutorial 1: Hello World](01_hello_world.md).
