# 09.4 — Ordinary mutation migration finite exit inventory

Status: **open**. This inventory narrows the existing 09.4 obligation; it adds no
master rows and does not conflate ordinary mutation defaults with all custom,
streaming or alternate-plan builder work. 17.1/17.2 are closed in their own exits.

## Existing contract and route inventory

Ordinary Rust/Python Graph writes publish checked deltas automatically. Bulk and
compound calls accept once; errors remain visible; rejected inputs consume no
IDs/values/publication. Commit is an explicit checkpoint. Deferred/manual assembly
is explicit. Reads and metadata/physical maintenance do not invent graph deltas.

| Public family | Native routes and existing qualification |
| --- | --- |
| Constructors and mode | Graph::new/default/directed/undirected/with_config and explicit manual variants; ordinary.rs policy guards. `tests/native_mutation_defaults.rs`, `tests/test_automatic_publication.py`. |
| Node/edge creation | add_node(s), insert_nodes, row/attribute constructors; common GraphWriter/GraphBatch row lowering and prepared storage executor. `tests/manual_creation_batches.rs`, `tests/test_manual_creation_batches.py`, accessor creation fixtures. |
| Removal and endpoints | Scalar/bulk removals, try_remove_edge, cascade, set_edge_endpoints(_bulk), reverse_edges; automatic dispatch enters writer/coordinator; manual path validates before storage. Existing topology/endpoint/time/rejection fixtures. |
| Properties and kinds | Scalar/bulk/column node assignments, scalar/bulk edge assignments, unsets, labels and relationship type; kinds delegate to ordinary checked properties. `tests/mutation_validation.rs`, property/unset/publication-time suites. |
| External identity | Rename, node/edge upsert and duplicate handling use prepared publication and canonical ID registry. `tests/external_identity.rs`, Python identity/upsert suites. |
| Explicit graph/view batches | apply_batch(_with_schema), GraphWriter and selected apply_view_batch(_with_schema); expected-head/schema/domain checks precede execution. Existing publishing_writer/view-writeback/schema fixtures. |
| Root copy and meta creation | add_graph, create_meta_node(_at/_with_attrs), create_evidence(_revision); shared compound native preparation and source-safe references. Graph copy, atomic meta/evidence and lifecycle exits. |
| Compositions and writeback | Selection collapse/extract/contract, graph/table update methods, accessor assignments, algorithm inplace paths and supported pipeline attachment. Existing finite qualified components are retained; final public-entry-point mapping still needs completion. |
| Explicit history controls | Restore/reference-switch versus tracked restore, merge, branch selection and explicit checkpoints have their own accepted semantics; they are not ordinary property setters. Reuse their existing exits; never force a delta for a reference-only switch. |
| Metadata and maintenance | Retain/pin group revisions, source identity initialization, branch/prune/purge, compaction and storage verification have explicit metadata/physical contracts. Their documented non-delta behavior is intentional, not a missing automatic setter route. |
| Mutable readers/caches | find/filter/traversal/neighborhood/adjacency methods may take &mut self to update caches/stats; they remain reads. Ownership attachment also is not a data mutation. |

## Demonstrated gap repaired in this slice

Before this change, native `Graph::load_from_path` called the private manual
active-export decoder directly. Python default loading separately called the
publishing adoption adapter. Ordinary native callers therefore unexpectedly
received dirty manual state. The native default now validates then adopts one
published import; explicit `load_manual_from_path` preserves deferred assembly.
`load_publishing_from_path` is a compatibility alias, and the Python manual branch
calls the explicit native manual loader. Empty imports remain state zero; malformed
files are unchanged. Native sparse/typed/default/manual continuation fixtures are
`tests/native_import_defaults.rs`. New acceptance clocks do not claim retained
history recovery. This is the owner's already approved A03 default migration.

## Finite remaining exit

1. Complete the public caller map for the composition/writeback row above,
   including specialized selections, accessors and legacy inplace algorithm
   adapters. Reuse existing finite component exits; name any concrete uncovered
   public path rather than broadening into unrelated reader/numerical audits.
2. Account for automatic/manual, bulk/no-op/rejection, visible failure and old-view
   behavior at each shared operation boundary; fixture reuse is sufficient where
   callers share one implementation. Preserve unsupported checked rejections.
3. Qualify the active-import repair with native, thin FFI, packaged Python/docs and
   fresh final-source platform evidence. Then evaluate the complete inventory for
   09.4 closure. Do not check off wider 09.4b.2/30.1 custom/alternate execution scope
   merely because an ordinary mutation closes.

Optional graph-scoped request IDs remain approved, unimplemented work under
09.4/10.4's publication/recovery scope; they do not retrospectively invalidate
already qualified one-acceptance mutation semantics. Keep their atomic receipt,
conflicting-payload and recovery/retention requirements explicit. No service
concurrency is reintroduced; its owner-approved deferral remains.

## Second concrete gap: accessor column assignments

Public `graph.nodes[name] = values` / `graph.edges[name] = values` used a FFI
size threshold. Inputs of at most ten entities invoked scalar setters in a loop:
two rows published two versions, and an invalid later semantic label/relation
left an accepted prefix. Larger inputs round-tripped values through Python
before calling bulk setters. Both branches now marshal one typed native column
and delegate to Graph.set_node_attrs/set_edge_attrs. No native business logic or
new mutation abstraction is added. Empty/manual/failure cases and sizes 1/2/10/11
are covered by `tests/test_accessor_column_publication.py`; the executable API
contract is `docs/api/accessor-column-writes.md`. Both repairs are qualified at f544c375 in
[the slice receipt](ordinary-mutation-slice-2026-12-09.md). This is an existing 09.4 requirement, not a new row.

## Additional caller checks within the same finite inventory

`src/traits/graph_entity.rs::set_attribute` delegates node/meta-node/edge scalar
writes to Graph setters. Its pooled selection-attribute branch reaches explicit
NotImplemented rejection in `src/storage/pool.rs`, not an untracked write; callers
must use meta-node properties or a frozen source revision. The deprecated stored-
group membership removal hooks are documented no-ops preserving immutable groups.
`src/traits/subgraph_operations.rs::set_node_attrs/set_edge_attrs` validates selected
domains and delegates one native bulk operation. `src/subgraphs/subgraph.rs`
bulk convenience methods delegate to those traits. These inspected paths are
accounted for; do not reclassify their explicit unsupported/rejected behavior as
silently successful mutation. The remaining composition/writeback public caller
map still governs the 09.4 exit; broader reader and planned API scope stays in its
existing rows.
