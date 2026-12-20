# 0.6.0 supported-read gate inventory — 2026-12-16

## Shared archive dependency collection — 2026-12-18

[Current qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/shared-source-walk-2026-12-18.md) at d6959170 preserves this
finite contract. Native 1,972 / packaged Python 5,463 / examples 347, all 21
required jobs / 19 wheels and source rebuild pass; downloaded source matches 510
production files. Earlier evidence below retains its own source boundary.

## Streamed source identity — 2026-12-18

The supported contract is unchanged at ba425a26. [Current native/local evidence,
compatibility and platform collection status](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/source-identity-streaming-2026-12-18.md)
record the identity-buffer removal. All 21 required platform jobs / 19 wheels
and source rebuild pass; downloaded source matches 510 production files. The
same four finite gates are qualified. Earlier exact-source evidence is historical.

**Requalified at b6742b0f after typed frozen-source consolidation.**
[Current native, packaged and platform evidence](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/frozen-source-typed-values-2026-12-18.md).
Earlier source-specific exits below remain historical.

**Requalified at bf8cff6a after typed portable payload consolidation.**
[Fresh source/platform evidence and limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-typed-values-2026-12-17.md).
Earlier exits below retain their historical source boundaries.

**Requalified 2026-12-17 at 8f971e98 under the same finite contract.**
[Current source evidence and execution/platform bounds](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-validation-memory-2026-12-17.md).
The original dc5447d5 exit below remains historical evidence.

**Passed for the bounded 0.6.0 supported-read inventory at dc5447d5.**
This is a release-gate exit, not a broad original-vision row closure.

This is the finite read gate in the [owner-approved split](release-split-2026-12-15.md),
not completion of every original-vision reader/algorithm/architecture row.
The supported surface is the [capability matrix](../../docs/api/capability-matrix.md)
and its existing linked method/domain contracts. Nothing previously working is
reclassified as unsupported here. Future defects in supported paths remain
release blockers, and final platform/artifact qualification is a separate gate.

## Entry-point families and authorities

| Supported entry points | Required read behavior | Qualified regression/conformance sources |
| --- | --- | --- |
| Graph.view/read_view/query; explicit selections, filters, neighborhoods and lazy components; GraphView entity adapters | Creation-time membership, typed values, edge instances/direction, capture lifetime; derivations cannot expand parent scope | [Default views](../../docs/api/default-immutable-views.md); tests/test_default_immutable_views.py, tests/test_immutable_graph_view.py, tests/test_current_read_reuse.py, tests/active_state_contract.rs |
| Native Node/EntityNode traversal; Graph/raw neighborhood helpers; four selected related adapters; two composite meta readers | Whole-input validation, captured selected source, order/duplicates and explicit live exceptions; no silently successful partial expansion | [Node helpers](../../docs/api/entity-traversal-reads.md), [related entities](../../docs/api/related-entity-reads.md); tests/entity_traversal_reads.rs, tests/neighborhood_sampler_reads.rs, tests/related_entity_reads.rs, tests/meta_related_reads.rs |
| Native edge conversion/parallel lookup; ordinary node group expansion | Exact captured edge selection; directed parallel identity; canonical/legacy group references, retained foreign source and specialized metadata | [Native conversions](../../docs/api/native-entity-conversions.md); tests/entity_conversion_reads.rs and retained expansion unit control |
| Query scan/filter/page/order; explicit transient indexes | Same captured values/IDs, exact scalar/null behavior and parent membership; no implicit index persistence/rebuild | [Captured query](../../docs/api/query-capture.md), [indexes](../../docs/api/query-indexes.md); tests/query_capture.rs, tests/captured_query_indexes.rs, tests/graph_view_query.rs, tests/test_query_capture.py |
| Node/edge tables; GraphTable components, subsets, joins and explicit converters | Captured row identity and values; selected internal edges; owned editable cells do not retarget graph IDs; joined identity remains explicit | [Table components](../../docs/api/graph-table-components.md); tests/graph_view_table.rs, tests/graph_table_subsets.rs, tests/graph_table_component_sharing.rs, tests/table_source_pins.rs, tests/test_table_source_pins.py |
| Retained/effective/recorded state, lifecycle/window/index readers, branch state | Explicit retained source/clock; endpoint/property revisions and histories remain readable; unsupported provisional history does not invent records | [Effective reads](../../docs/api/effective-time-reads.md), [reader coordinates](../../docs/api/temporal-reader-coordinates.md); tests/effective_time_reads.rs, tests/temporal_reader_coordinates.rs, tests/branch_lifecycle_reads.rs, tests/retained_integrity.rs |
| Published traversal/path/community/centrality/layout routes within their existing domains; selected matrix/numerical inputs | Current or chosen captured selection as specified; checked direction/weight/options; no owner-wide leakage; computation alone creates no delta | [Captured traversal](../../docs/api/captured-view-traversal.md), [community](../../docs/api/captured-community.md); tests/graph_view_traversal.rs, tests/graph_view_matrix.rs, tests/frozen_components.rs, tests/frozen_betweenness.rs, tests/frozen_closeness.rs, tests/unweighted_algorithm_domains.rs and capability-specific suites |
| Public raw CSR helpers; established export/visualization/table adapters | Raw-buffer validation rather than invented graph liveness; preserve supplied mappings and selected identity/values through marshalling | [CSR readers](../../docs/api/raw-csr-readers.md), [visualization](../../docs/api/checked-visualization-readers.md); tests/raw_csr_readers.rs, tests/legacy_export_readers.rs, tests/legacy_visualization_readers.rs, tests/legacy_table_exports.rs |

The raw CSR APIs intentionally validate caller-owned topology; they do not own
GraphSpace liveness. Raw pool inspection retains allocated-storage semantics;
explicit retained-state APIs supply historical values. These are existing
low-level contracts, not substitutes for checked Graph reads. Native Subgraph::new and explicit specialized constructors remain
live execution scopes; default-facing conversions must capture their actual source.

The twelve related-entity implementations are enumerated in the
[four-adapter closeout](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/related-entity-reads-2026-12-15.md). Canonical/compatibility
live node and edge handles remain live; their returned default-facing graph
selections are immutable. Whole captured comparisons need no owner borrow;
comparisons involving live arguments retain creator/borrow requirements.

## Candidate evidence and exit

The named sampler, selected related-entity, composite and native conversion
repairs each retain baseline counterexamples and focused controls. Their bounded
contracts are explicit, not new exclusions. The complete maintained native,
packaged-Python and documentation gates rerun those sources plus the existing
query/table/history/algorithm suites on the candidate; they are not inferred
from counts on an older runtime.

The shared archive/journal [application workflow](../../docs/api/core-release-workflow.md)
adds one cross-surface check: retained queries, explicit indexes, tables, BFS,
weighted distances, path selections and matrices keep exact values/topology after
mixed rewiring/removal, restoration and owner close/reopen. No analysis accepts
a state. No scale or service-concurrency guarantee follows from that fixture.

Candidate **dc5447d5** passes 1,962 native tests / 53 ignored (including eleven
doctests), strict Clippy/fmt and separate serial process recovery. The unpacked
root wheel passes 5,463 maintained Python tests / one skip / 347 documentation
examples; the alternate package entry point passes 36 workflow/ownership cases.
All 21 required platform jobs / 19 wheels pass, and downloaded source matches all
510 production files. Full Python/docs run on Linux 3.12; other wheels run the
bounded workflow/ownership gate. [Exact-source qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/entity-conversion-reads-2026-12-16.md).
This evidence qualifies the listed supported domains, not every future option,
raw history configuration or original-vision parent.

Broader original-vision parents remain open, including wider compatibility/domain
corpora and structural consolidation allocated to 0.6.1. Machine-code JIT,
streaming/custom capabilities and all previously explicit deferrals keep their
recorded scope. Stable inventory remains 228 checked / 40 open / 268 rows.
