# Find your way around Groggy

## Start here

1. [Install a matching version](install.md), then [build your first graph](quickstart.md).
2. Read [views and ownership](concepts/views-and-ownership.md) before mixing
   graph writes with captured reads.
3. Use the [language atlas](reviews/index.md) when you want to see how several
   operations fit together.

## Learn by working with data

| I want to… | Start here |
| --- | --- |
| Create a graph and update it | [Graph core](guide/graph-core.md) · [Accessors](guide/accessors.md) |
| Select a region or compare several regions | [Subgraphs](guide/subgraphs.md) · [Subgraph arrays](guide/subgraph-arrays.md) |
| Inspect, join, or compute with attributes | [Tables](guide/tables.md) · [Arrays](guide/arrays.md) · [Matrices](guide/matrices.md) |
| Analyze structure or build a custom computation | [Algorithms](guide/algorithms.md) · [Pipelines](guide/pipeline.md) · [Builder tutorials](builder/index.md) |
| Prepare numerical inputs or exchange data | [Neural primitives](guide/neural.md) · [Integration](guide/integration.md) |
| Reconstruct an earlier state or reopen saved data | [History and time](api/topics/history.md) · [Persistence](api/topics/storage.md) |

## Look up precise behavior

Use the [API reference by topic](api/index.md) for signatures and per-operation
contracts, the [flat API reference](appendices/current-public-api-inventory.md)
to search public names in one page, and the
[capability matrix](api/capability-matrix.md) to check which cases are supported.

A contract whose filename contains `pending` documents staged state before
publication. The filename does not mark an unimplemented feature.

## Read context or contribute

- [Concepts](concepts/overview.md) explain why the interfaces are organized this way.
- [Release status](releases/status.md), [release notes](releases/0.6.0.md), and the
  [upgrade guide](releases/upgrade-0.6.0.md) distinguish qualification from availability.
- [Implementation checklist](roadmap/checklist.md) and
  [benchmarks](benchmarks/index.md) show unfinished work and measured results.
- [Historical reviews](reviews/history.md) preserve earlier inspections; follow
  the [documentation maintenance guide](contributing/documentation.md) to add
  or update a page.
