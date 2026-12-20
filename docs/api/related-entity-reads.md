# Related entities retain their read source

The native GraphEntity.related_entities methods on Subgraph, ComponentSubgraph,
FilteredSubgraph and NeighborhoodSubgraph share one selected-node adapter.
Subgraph now returns its contained nodes rather than an empty placeholder.
Set-backed selections return ascending node IDs. Neighborhoods return only their
centers, preserving supplied order and duplicates. Empty selections return empty
results; unknown/out-of-selection centers and stale connected selections reject.

A frozen parent produces captured node handles backed by the existing
GraphViewEntity. Property reads preserve null versus absence and remain readable
after owner mutation, deactivation, branch switches or loss of a standalone owner.
Recursive neighbors use the same captured selection, retain parallel occurrences
and self-loops, and do not expand into excluded owner-wide neighbors. is_active
on those captured nodes means membership at the captured state. Explicitly
connected parents retain ordinary live EntityNode handles and live properties.

GraphEntity.captured_view() is an additive Rust trait accessor, defaulting to None
for existing live implementations. The four frozen parents and captured node
handles expose their read source through it. graph_ref remains a write/legacy
compatibility handle, including for standalone snapshots; it must not be treated
as the captured property source. No new Python method or Python return type is
introduced by this native compatibility adapter.

Captured set_attribute calls publish through Graph.apply_view_batch. They target
only that node, use the existing engine clock and preserve the original read.
Foreign, stale, dirty, same-head/different-branch and unowned raw-source writes
retain checked rejection. A caller needing explicit property clocks can use the
captured view and an explicit GraphBatch through the actual Graph owner.
Live handles keep their existing ordinary mutation behavior.

contains_entity compares allocation kind/ID and logical source, rather than
assuming equal integers from different graphs are the same fact. Qualified views
use the persistent namespace. Legacy graph captures can use verified in-process
history identity without assigning a persistent namespace. Anonymous raw snapshots
need the exact same capture; an attached compatibility owner supplies no identity
or write authority. Comparisons involving a live argument inherit its creator/
borrow requirements; wholly captured comparisons do not borrow the live owner.

Tests: tests/related_entity_reads.rs and the legacy-identity unit control in
src/subgraphs/related_entities.rs. Core and specialized handles retain their
existing imports/types; the captured GraphEntity bridge is internal. Pooled group
attributes, hierarchical/meta composite-reader behavior, wider source/caller
certification and other release gates retain their separate tracked scope.

The benchmark `cargo bench --bench related_entities` measures construction and
property scans against canonical owned GraphViewEntity handles. Both paths use
one retained capture and warmed membership ordering. Construction includes owned
handle vectors; scans include owned value vectors. Fixtures/capture/warmup/checks/
final destruction are excluded. Boxes, validation and dispatch are real costs;
the old empty result is not a valid performance baseline. No allocation/RSS/peak
or universal throughput guarantee is inferred.

Composite meta-node readers preserve their established composition: the entity
wrapper returns live neighbors followed by pinned contents, while the hierarchical
wrapper uses pinned contents when present and live neighbors otherwise. Absent
groups permit fallback; failed expansion or contained-entity conversion rejects
the complete result. Both legacy integer representations identify a group rather
than treating SmallInt as absence. Large legacy IDs retain their existing mapping.
[Composite evidence](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/composite-entity-reads-2026-12-15.md).
