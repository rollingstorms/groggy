# Builders and atomic execution

Builders and pipelines compose computation and explicit writes. Their contracts describe which routes share staged changes, roll back together and publish at one boundary.

[All API topics](../index.md) · [Support and evidence](../capability-matrix.md)

## Start here

- [Builder DSL API Reference](../builder.md)
- [Pipeline API Reference](../pipeline.md)
- [One property publication for a whole pipeline](../atomic-pipelines.md)
- [Atomic pipeline capability map](../atomic-pipeline-capabilities.md)
- [Typed graph and table pipeline values](../typed-pipeline-values.md)

## All contracts

Pages are grouped here by subject. A page's presence does not imply that every execution route or numerical domain is supported.

**Staged state:** filenames containing `pending` refer to changes inside an operation before publication. These pages document implemented behavior and its limits; `pending` is not a draft or roadmap status. See [views and ownership](../../concepts/views-and-ownership.md).

- [Atomic property builder runs](../atomic-builder-properties.md)
- [Atomic pipeline capability map](../atomic-pipeline-capabilities.md)
- [One property publication for a whole pipeline](../atomic-pipelines.md)
- [Checked builder aggregations](../builder-aggregations.md)
- [Effective timestamps for direct builder attachments](../builder-attachment-times.md)
- [Checked community builder helpers](../builder-community.md)
- [Builder component labels](../builder-component-labels.md)
- [Native bounded convergence loops](../builder-convergence.md)
- [Checked elementary builder math](../builder-elementary-math.md)
- [Nested sampler for-each execution](../builder-foreach.md)
- [Grouped builder values](../builder-grouped-values.md)
- [Mask-selected immutable builder graphs](../builder-mask-subgraphs.md)
- [Explicit message-block results](../builder-message-apply.md)
- [Builder nearest-source distances](../builder-multi-source-paths.md)
- [Builder neighbor-ID lists](../builder-neighbor-ids.md)
- [Builder optimization and statement order](../builder-optimization-order.md)
- [Checked path builder helpers](../builder-paths.md)
- [Checked builder power](../builder-power.md)
- [Checked builder mask sampling](../builder-sampling.md)
- [Bounded subgraph sampler selectors](../builder-subgraph-sampling.md)
- [Retained snapshot diffs](../builder-temporal-diffs.md)
- [Retained temporal windows and lifecycle queries](../builder-temporal-windows.md)
- [Checked temporal builder primitives](../builder-temporal.md)
- [Checked builder expressions and transformations](../builder-transformations.md)
- [Builder update strategy](../builder-update-strategy.md)
- [Builder DSL API Reference](../builder.md)
- [Degree tables from captured pipeline inputs](../captured-pipeline-degrees.md)
- [Checked flow-map computation](../checked-flow-compute.md)
- [Checked numeric and topology loop plans](../checked-numeric-loop-plans.md)
- [Composer presets, explicit targets and contraction](../composer-options.md)
- [Durable computed writeback and topology edits](../durable-pipeline-writeback.md)
- [Durable pipeline execution](../durable-pipelines.md)
- [Nested computation over staged graph state](../nested-pending-execution.md)
- [Atomic topology across pipeline algorithms](../outer-atomic-topology.md)
- [Classic centrality over staged selected graph state](../pending-classic-centrality.md)
- [Classic community algorithms over staged selected graph state](../pending-classic-communities.md)
- [Classic path algorithms over staged graph state](../pending-classic-paths.md)
- [Core computation after staged topology changes](../pending-core-compute.md)
- [Subgraph computation over one staged graph](../pending-subgraph-frames.md)
- [Temporal decay over staged selected values](../pending-temporal-decay.md)
- [Properties after staged topology](../pending-topology-properties.md)
- [Structural, neighbor and path reads after staged topology](../pending-topology-readers.md)
- [Edge endpoint revisions in atomic step pipelines](../pipeline-endpoint-revisions.md)
- [Pipeline API Reference](../pipeline.md)
- [Sequential root loops with staged topology](../root-topology-loops.md)
- [Immutable captures of staged graph state](../staged-graph-captures.md)
- [Staged creation and captured algorithm tables](../staged-topology-additions.md)
- [Terminal removals in atomic builders](../terminal-topology-pipelines.md)
- [Nonpersistent builder attribute outputs](../transient-builder-outputs.md)
- [Typed graph and table pipeline values](../typed-pipeline-values.md)

<!-- Generated from notes/documentation/reference-topics.json. -->
