# Find your way around Groggy

Choose a route based on what you need to do.

| Your question | Start here |
| --- | --- |
| How do I install Groggy and build a graph? | [Installation](install.md), then [quickstart](quickstart.md) |
| What can I express in a few lines? | [Executable language atlas](reviews/index.md) |
| What is a view, and who owns a write? | [Views and ownership](concepts/views-and-ownership.md) |
| Where is a class, method or detailed contract? | [API reference by topic](api/index.md) |
| Where can I look up every signature? | [Flat API reference and full download](appendices/current-public-api-inventory.md) |
| Which capabilities work, and under what limits? | [Capability matrix](api/capability-matrix.md) |
| How do I combine steps or find a custom subgraph? | [Builder tutorials](builder/index.md), [sampler tutorial](builder/tutorials/05_sampler.md), [execution reference](api/topics/execution.md) |
| How do I query or reconstruct past state? | [History and time](api/topics/history.md) |
| How do I save, recover or reclaim storage? | [Persistence](api/topics/storage.md) |
| Is 0.6.0 qualified, and what does it include? | [Release status](releases/status.md), [release notes](releases/0.6.0.md) and [release scope](releases/scope.md) |
| Where are maintained benchmarks and measurements? | [Benchmarks](benchmarks/index.md) |
| Where do plans and unfinished work live? | [Implementation checklist](roadmap/checklist.md); detailed records remain in the repository's `notes/planning/` directory |

## Learn by working with data

The guides introduce [graphs](guide/graph-core.md), [subgraphs](guide/subgraphs.md), [accessors](guide/accessors.md), [subgraph arrays](guide/subgraph-arrays.md), [tables](guide/tables.md), [arrays](guide/arrays.md), [matrices](guide/matrices.md), [algorithms](guide/algorithms.md), [pipelines](guide/pipeline.md), [neural computation](guide/neural.md), and [integration](guide/integration.md).

Use the reference contracts alongside older guide examples when ownership or execution details matter. The [immutable-selection contract](api/default-immutable-views.md) describes the current defaults; explicitly connected compatibility views have a different read model.

## Look up precise behavior

The API reference groups class pages and detailed contracts into graph properties, views and queries, columns, tables, matrices, differentiation, algorithms, execution, history, hierarchy, storage and visualization. Each topic offers a short starting route and a complete list of its contracts. The site menu follows the same structure.

A contract whose filename contains `pending` documents **staged state before publication**. Read its supported operations and limits; the filename does not mark planned work.

## Read context or contribute

[Concepts](concepts/overview.md) explain the design. [Appendices](appendices/index.md) collect terminology and supporting reference. [Historical reviews](reviews/history.md) preserve dated inspections. [Documentation maintenance](contributing/documentation.md) explains where to put new pages and how to regenerate the catalogue.
