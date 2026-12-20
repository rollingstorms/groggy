# Builder DSL and Batch Executor

Use the Builder to compose graph and numerical operations without moving their
intermediate results through Python. Use a [built-in algorithm](algorithms.md)
directly if it already does what you need.

## When to Reach for the Builder

A plan makes sense when the work combines graph structure with values: loading
a signal, propagating it through neighbors, normalizing it, then attaching a
result. A sampler is a separate use of the same builder: it yields selections
rather than a single algorithm result.

## How Execution Works

| Route | What to expect |
| --- | --- |
| `view.apply(b.build())` | Run a plan against a working-graph selection. Explicit attachments write properties; read the returned selection for updated values. |
| `view.apply(b.build(atomic=True))` | Stage the supported effects together. An invalid atomic plan rejects rather than partially publishing. |
| `Pipeline([b.build(atomic=True)]).run_durable(store)` | Run the supported detached subset against a journal-backed owner. Durable execution is a distinct entry point, not an option on an arbitrary plan. |
| `view.sample(b.build_sampler())` | Return immutable sample selections. A selection-only plan does not change graph history. |

An already held view stays readable after the graph changes but can no longer
authorize a write from a stale capture. Select again before applying another
writing plan. See [default immutable views](../api/default-immutable-views.md),
[atomic pipelines](../api/atomic-pipelines.md), and
[durable pipelines](../api/durable-pipelines.md) for exact boundaries.

## Batch Executor at a Glance {#batch-executor-at-a-glance}

`builder.iterate(count)` records structured iteration. Supported loop bodies can
lower to native register plans. A valid ordinary body that cannot be lowered can
still run as native steps; invalid input and unsupported atomic or durable
effects are errors, not fallback paths. A working register assignment is not a
graph publication. Machine-code JIT is deferred and is not the same as native
register execution.

## Quick Start (non-iterative)

Run the [degree scoring example](../builder/QUICKSTART.md) to see construction,
attachment, and result reads in one small graph.

## Iterative Algorithms with `builder.iterate()`

The [PageRank tutorial](../builder/tutorials/02_pagerank.md) explains a fixed
iteration budget, resetting, and redistributing dangling-node mass.
[Label propagation](../builder/tutorials/03_lpa.md) instead uses asynchronous
updates: a node can see labels changed earlier in the same pass. Choose
synchronous or asynchronous updates for the behavior you need, not for a
guaranteed speedup.

## Sampler Pipelines

The [sampler tutorial](../builder/tutorials/05_sampler.md) expands one
neighborhood per seed and demonstrates per-item outputs. For atomic and
`run_durable` support, and the difference between ordinary and durable return
types, see [bounded subgraph sampler selectors](../api/builder-subgraph-sampling.md).

## Compatibility and Pitfalls

- Defaults when loading attributes are part of the calculation. Pick them to
  match the meaning of missing data.
- Do not reuse an old capture as write authority after a graph edit.
- Keep attachment and effective-time semantics explicit. Supported ordinary
  loop bodies can attach values; automatic register lowering does not turn
  those effects into register assignments.
- Benchmark the full workflow and verify results before comparing timings.
  See [benchmarks](../benchmarks/index.md) for measured scopes.

## See Also

[Builder tutorials](../builder/tutorials/README.md) ·
[Checked numeric loop plans](../api/checked-numeric-loop-plans.md) ·
[Attachment times](../api/builder-attachment-times.md)
