"""Build the historical implementation-review notebook.

The current flat API reference has a separate generator: build_public_api_inventory.py.

Run from the repository root with the in-tree Groggy environment.
"""

from __future__ import annotations

import pathlib

import nbformat as nbf


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "reviews"
OUT.mkdir(exist_ok=True)


def md(value: str):
    return nbf.v4.new_markdown_cell(value.strip())


def code(value: str):
    return nbf.v4.new_code_cell(value.strip())


cells = [
    md("""
# Groggy: implementation snapshot — 27 October 2026

> Historical review. Ownership descriptions predate current immutable-selection defaults. See the [language atlas](index.md), [API reference](../api/index.md), and [capability matrix](../api/capability-matrix.md) for current contracts.

**Scope:** repository checkout, 27 October 2026. This executable tour follows twelve models that meet in one graph. `Implemented and demonstrated` means a cell below executed; `exposed` in the inventory means a callable exists in the installed in-tree extension, without claiming that every argument combination was tested here. `Restricted` marks an important domain or ownership boundary. Roadmap items are identified separately.

**Navigation:** [1 Property graphs](#1-property-graphs) · [2 Columnar analytics](#2-columnar-analytics) · [3 Relational tables](#3-relational-tables) · [4 Linear algebra](#4-linear-algebra) · [5 Differentiable computation](#5-differentiable-computation) · [6 Graph algorithms](#6-graph-algorithms) · [7 Composable execution](#7-composable-execution) · [8 Versioned temporal state](#8-versioned-temporal-state) · [9 Hierarchical graphs](#9-hierarchical-graphs) · [10 Shared immutable reads](#10-shared-immutable-reads) · [11 Embedded persistence](#11-embedded-persistence) · [12 Visualization](#12-visualization-and-exploration) · [API appendix](#api-appendix).

The [separate searchable API inventory](../appendices/current-public-api-inventory.md) lists root exports, public class members, Python module definitions, and Rust public declarations, with source links and implementation status. The current inventory is maintained separately by `notes/scripts/build_public_api_inventory.py`.
"""),
    code("""
import groggy as gr
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

print('Groggy', gr.__version__, 'from', gr.__file__)
"""),
    md("""
## 1. Property graphs

`Graph` owns node and edge instances. IDs are stable identities; parallel edges have separate IDs. Directed traversal and typed node/edge attributes live in the Rust core (`src/api/graph.rs`, `src/entities/`). Python's `Graph` and `GraphBatch` translate calls through FFI. Mutations affect the working graph and, in automatic mode, publish a new state. Explicit `GraphBatch` gives one checked publication. `labels` and `relationship_type` are typed structural conventions, and external IDs support upserts. A `Subgraph` selects connected members of the owner and is not a frozen snapshot.

The shared example is a small collaboration graph. Its `score` and `weight` fields will flow into tables, matrices, algorithms, and history.
"""),
    code("""
g = gr.Graph(directed=True)
ada = g.add_node(name='Ada', team='research', score=4.0)
bea = g.add_node(name='Bea', team='research', score=2.0)
cy = g.add_node(name='Cy', team='design', score=3.0)
dan = g.add_node(name='Dan', team='design', score=1.0)
e0 = g.add_edge(ada, bea, weight=2.0)
e1 = g.add_edge(ada, bea, weight=1.0)
e2 = g.add_edge(bea, cy, weight=3.0)
e3 = g.add_edge(cy, dan, weight=1.0)
assert e0 != e1 and g.edge_endpoints(e0) == g.edge_endpoints(e1)
assert g.read_view().neighbors(ada) == [bea, bea]
print('nodes', g.node_ids, 'edge instances', g.edge_ids, 'state', g.current_state_id)
"""),
    code("""
batch = gr.GraphBatch()
batch.set_node_attr(ada, 'role', 'lead')
batch.set_edge_attr(e0, 'kind', 'collaborates')
accepted = g.apply_batch(batch, g.current_state_id, 'annotate', 'notebook')
assert g.get_node_attr(ada, 'role') == 'lead'
print('one publication', accepted['state_id'])
"""),
    code("""
g.set_node_labels(ada, ['Person', 'Researcher'])
g.set_edge_relationship_type(e0, 'collaborates')
g.set_node_external_id(ada, 'person:ada')
assert g.node_by_external_id('person:ada') == ada
assert ada in g.nodes_with_label('Researcher')
print('typed labels', g.node_labels(ada), 'edge kind', g.edge_relationship_type(e0))
"""),
    md("""
## 2. Columnar analytics

`NodesArray`, `EdgesArray`, `BaseArray`, and `NumArray` expose attribute columns, bulk reads, masks, reductions, and conversion. `graph.nodes['score']` is an attribute-oriented read; bulk setters live on graph/entity collections. Arrays are derived values and changing one does not implicitly publish graph properties. Use an explicit graph write or table writeback. Nulls and mixed types have domain-specific conversion rules; numeric operations require compatible values.
"""),
    code("""
scores = g.nodes['score']
assert sorted(scores.to_list()) == [1.0, 2.0, 3.0, 4.0]
print(type(scores).__name__, 'sum', scores.sum(), 'mean', scores.mean())
numeric = gr.num_array([1.0, 2.0, 3.0])
print(type(numeric).__name__, 'dot', numeric.dot(numeric))
"""),
    code("""
bulk = g.get_node_attrs([ada, bea], ['score', 'team'])
print('bulk property read', bulk)
assert len(bulk) == 2
"""),
    md("""
## 3. Relational tables

`GraphTable` packages `NodesTable` and `EdgesTable`; `BaseTable` supplies filter, join, group, aggregate, and reshape operations. `GraphView.table()` exports owned rows from the pin. Tables are analytical values: editing them does not change a graph. `update_graph` needs explicit identity mappings and an expected state; `update_source_graph` uses verified source provenance and refuses stale/temporal sources. Joins can duplicate rows, so writeback requires a unique mapping or reduction.
"""),
    code("""
frozen_table = g.read_view().table()
nt = frozen_table.nodes
print('node columns', nt.base_table().column_names)
print('teams', nt.group_by(['team']).count())
assert set(nt.node_ids()) == set(g.node_ids.to_list())
"""),
    code("""
left = nt.base_table().select(['node_id', 'team'])
right = nt.base_table().select(['node_id', 'score'])
joined = left.join(right, on='node_id')
assert joined.nrows == 4
print('joined columns', joined.column_names, 'source views', len(joined.source_views()))
"""),
    code("""
table_copy = g.read_view().table()
source_state = g.current_state_id
node_rows = table_copy.nodes.base_table()
node_rows['score'] = [5.0, 2.0, 3.0, 1.0]
edited = gr.GraphTable(gr.NodesTable.from_base_table(node_rows), table_copy.edges)
assert g.get_node_attr(ada, 'score') == 4.0
publication = edited.update_source_graph(g, node_columns=['score'], edge_columns=[])
assert publication['state_id'] == source_state + 1 and g.get_node_attr(ada, 'score') == 5.0
print('explicit table publication', publication['state_id'])
"""),
    md("""
## 4. Linear algebra

`GraphMatrix` holds dense or CSR numeric matrices, offers arithmetic, graph transforms, factorization, and numerical solvers. `GraphView.adjacency_matrix()` and `.to_matrix()` are owned projections with sorted node IDs in labels. Parallel weighted edges sum in the adjacency matrix. Sparse operations support a documented subset of domains; a method may materialize dense data or reject an unsupported operation. Matrix edits do not write back to graph properties.
"""),
    code("""
pin = g.read_view()
adj = pin.adjacency_matrix(sparse=True, weight_attr='weight')
features = pin.to_matrix()
assert adj.is_sparse and adj.get(ada, bea) == 3.0
assert 'score' in features.columns
print('adjacency', adj.shape, 'feature columns', features.columns)
print('CSR row pointers', adj.to_csr()[2] if isinstance(adj.to_csr(), tuple) else 'CSR matrix retained')
"""),
    code("""
dense_adj = adj.to_dense()
print('Laplacian', dense_adj.to_laplacian().shape, 'rank', dense_adj.rank())
small = gr.GraphMatrix.from_data([[4.0, 1.0], [1.0, 3.0]])
print('determinant', small.determinant(), 'solve shape', small.solve(gr.GraphMatrix.from_data([[1.0, 2.0]])).shape)
"""),
    md("""
## 5. Differentiable computation

`GraphMatrix.requires_grad_`, tracked arithmetic/activations, and `backward` record supported numerical derivatives. `groggy.neural` and matrix methods expose neural primitives such as activations and dropout. Gradients belong to matrix tapes, not to graph attributes. Some factorizations require simple spectra, nonsingular matrices, or distinct singular values; unsupported sparse or nonnumeric domains raise errors. The matrix test suite covers derivative boundaries (`tests/test_matrix_*derivatives.py`, `tests/test_matrix_arithmetic_autodiff.py`).
"""),
    code("""
x = gr.GraphMatrix.from_data([[2.0, 3.0]]).requires_grad_(True)
loss = (x * 2.0).relu()
loss.backward()
assert x.grad.to_list() == [[2.0], [2.0]]
print('gradient', x.grad.to_list(), 'tracked', loss.requires_grad)
"""),
    code("""
sparse_x = gr.GraphMatrix.from_data([[2.0, 0.0], [0.0, 3.0]]).to_csr().requires_grad_(True)
(sparse_x * 3.0).backward()
assert sparse_x.grad is not None
print('sparse tracked gradient', sparse_x.grad.to_list())
"""),
    md("""
## 6. Graph algorithms

Traversal/path methods on `Graph` and `GraphView` return paths or node-distance results; centrality and component methods return arrays/results, or can publish attributes through classic algorithm handles. `groggy.algorithms` registers centrality, community, and pathfinding handles. Pinned view algorithms consume captured topology and properties; the older `Graph`/`Subgraph` API reads the live owner. Directedness, weights, edge multiplicity, and output persistence matter; inspect individual method contracts in the inventory.
"""),
    code("""
path = pin.bfs_distances(ada)
pr = pin.pagerank(max_iter=100)
print('BFS', path, 'PageRank result', type(pr).__name__)
assert path[0] == (ada, 0)
"""),
    code("""
weighted = pin.dijkstra_distances(ada, weight_attr='weight')
components = pin.connected_components()
print('weighted distances', weighted, 'components', components)
"""),
    md("""
## 7. Composable execution

`Pipeline` sequences classic algorithm handles; `AlgorithmBuilder` builds custom steps from an IR. `apply(..., persist=False)` returns transient outputs/profile, while persisted application publishes node/edge properties. `atomic=True` stages certified property algorithms into a checked publication. Compatibility paths and builder step domains have limits; validation happens when building/running.
"""),
    code("""
algo = gr.algorithms.centrality.pagerank(max_iter=40, output_attr='page_rank')
pipe = gr.Pipeline([algo])
before_pipeline = g.current_state_id
result, profile = pipe(g.view(), persist=True, return_profile=True, atomic=True)
assert g.current_state_id == before_pipeline + 1
assert g.get_node_attr(ada, 'page_rank') is not None
print('pipeline steps', len(pipe), 'profile keys', sorted(profile)[:6])
"""),
    code("""
b = gr.AlgorithmBuilder('degree_feature')
nodes = b.init_nodes(default=0.0)
b.attach_as('degree_feature', b.node_degrees(nodes))
built = b.build(atomic=True)
g.view().apply(built, atomic=True)
assert g.get_node_attr(ada, 'degree_feature') is not None
print('builder result', g.get_node_attr(ada, 'degree_feature'))
"""),
    md("""
## 8. Versioned temporal state

Automatic `Graph` writes publish accepted states; manual mode allows dirty work followed by `commit`. Deltas describe changes, while checkpoints are materialized restoration anchors. `snapshot_at_commit` and `HistoricalView` address recorded history; `read_view_at(effective_at, recorded_by=...)` reconstructs a pinned effective-time state from accepted ancestry. Branches and merges are explicit. A temporal pin is read-only and cannot silently write to the current head. `TemporalSnapshot` is a separate temporal utility.
"""),
    code("""
temporal = gr.Graph()
initial = gr.GraphBatch(effective_at=10)
initial.add_node(value=1)
first = temporal.apply_batch(initial, 0, 'initial', 'notebook')['state_id']
change = gr.GraphBatch(effective_at=30)
change.set_node_attr(0, 'value', 3)
temporal.apply_batch(change, first, 'later', 'notebook')
correction = gr.GraphBatch(effective_at=20)
correction.set_node_attr(0, 'value', 2)
temporal.apply_batch(correction, temporal.current_state_id, 'correction', 'notebook')
assert temporal.read_view_at(25).node_attr(0, 'value') == 2
assert temporal.read_view_at(35).node_attr(0, 'value') == 3
print('states', temporal.current_state_id, 'checkpoints', len(temporal.checkpoints()))
"""),
    code("""
historical = temporal.snapshot_at_commit(first)
assert historical.node_attr(0, 'value').value == 1
temporal.create_branch('review')
assert any(branch.name == 'review' for branch in temporal.branches())
print('recorded snapshot', historical.node_attr(0, 'value').value, 'branches', [b.name for b in temporal.branches()])
"""),
    code("""
old_pin = g.read_view()
old_score = old_pin.node_attr(ada, 'score')
g.set_node_attr(ada, 'score', 6.0)
assert old_pin.node_attr(ada, 'score') == old_score
assert g.read_view().node_attr(ada, 'score') == 6.0
print('captured/current', old_score, g.get_node_attr(ada, 'score'))
"""),
    md("""
## 9. Hierarchical graphs

`Subgraph.collapse` composes a meta node from selected members and can aggregate boundary edges. `retain_group` stores a group revision from a captured view; `create_meta_node` points at that retained group. `GraphView.meta_subgraph` follows the retained contents. `node_strategy='extract'` retains originals in the owner; `'collapse'` removes them from the outer graph. These are graph mutations and may publish one accepted state. A connected `Subgraph` is different from the immutable retained group revision.
"""),
    code("""
h = gr.Graph()
h.add_nodes([{'x': 2}, {'x': 4}, {'x': 9}])
h.add_edges([(0, 1), (0, 2, {'w': 2}), (1, 2, {'w': 4})])
meta = h.induced_subgraph([0, 1]).collapse(node_aggs={'total': ('sum', 'x')}, edge_aggs={'w': 'sum'}, node_strategy='extract')
assert h.get_node_attr(meta.id, 'total') == 6
assert set(meta.expand().node_ids) == {0, 1}
print('meta node', meta.id, 'retained members', meta.expand().node_ids)
"""),
    code("""
retained = h.retain_group(h.read_view().select_nodes([0, 1]), kind='team')
retained_meta = h.create_meta_node(retained)
assert set(h.read_view().meta_subgraph(retained_meta).node_ids) == {0, 1}
print('retained group', retained, 'meta', retained_meta)
"""),
    md("""
## 10. Shared immutable reads

`Graph.read_view()` freezes current dirty or published values. Selection and filtering produce child `GraphView`s sharing the same captured state. Their tables, matrices, indexes, and algorithms read that pin; results remain stable after owner mutation. An index is explicit (`build_index`) and tied to its pin; missing indexed domains reject queries unless `allow_scan=True`. `Subgraph.pin_view()` converts a current connected selection into this immutable model. `apply_view_batch` is a checked, scoped mutation through the owner and returns a new pin.
"""),
    code("""
captured = g.read_view()
selected = captured.select_edges([e0])
idx = captured.build_index(node_properties=['team', 'score'], edge_properties=['weight'])
assert idx.find_nodes('team == "research"') == [ada, bea]
assert selected.edge_ids == [e0]
before_pin = captured.node_attr(ada, 'score')
g.set_node_attr(ada, 'score', 7.0)
assert captured.node_attr(ada, 'score') == before_pin
assert idx.find_nodes('score >= 6') == [ada]
print('captured score', before_pin, 'live score', g.get_node_attr(ada, 'score'))
"""),
    code("""
write_pin = g.read_view().select_nodes([ada, bea])
write = gr.GraphBatch()
write.set_node_attr(ada, 'reviewed', True)
published = g.apply_view_batch(write_pin, write, 'reviewed selection', 'notebook')
assert published['view'].node_attr(ada, 'reviewed') is True
assert write_pin.node_attr(ada, 'reviewed') is None
print('old/new state', write_pin.write_state_id, published['state_id'])
"""),
    md("""
## 11. Embedded persistence

`DurableGraph` owns a recoverable journal. `create/open`, `writer`, `backup`, `checkpoint_storage`, `compact_storage`, `verify`, and `close` distinguish accepted journal writes, materialized storage checkpoints, validation, and explicit reclamation. Closing forbids later mutation through that owner, but already captured immutable views remain readable. `Graph.save_archive/load_archive` is a portable archive path with different lifecycle semantics. Journal tail recovery, checksums, and lock behavior are covered in `tests/test_durable_graph.py` and Rust storage tests.
"""),
    code("""
with TemporaryDirectory() as directory:
    journal = Path(directory) / 'tour.ggj'
    with gr.DurableGraph.create(journal, directed=True) as store:
        writer = store.writer(author='notebook')
        saved_id = writer.upsert_nodes([{'external_id': 'ada', 'score': 5.0}])[0]
        saved_state = writer.state_id
        store.checkpoint_storage(expected_state=saved_state)
        stored_pin = store.read_view()
    with gr.DurableGraph.open(journal) as reopened:
        assert reopened.node_by_external_id('ada') == saved_id
        assert reopened.get_node_attr(saved_id, 'score') == 5.0
    assert stored_pin.node_attr(saved_id, 'score') == 5.0
    print('recovered state', saved_state)
"""),
    md("""
## 12. Visualization and exploration

The `viz` accessors on graph, subgraph, and tables connect Rust display/streaming code and the Python widget layer. Rich `_repr_*_` methods also format tables, arrays, and matrices in notebooks. Visualization reads a graph selection; layout and interactive servers are presentation layers, not persistent graph mutations. A server or widget requires a compatible frontend. The cell below builds a display representation without launching a browser or server, so headless notebook execution remains deterministic.
"""),
    code("""
print('visualization accessor', type(g.viz).__name__)
print('table preview', type(g.read_view().table().nodes.rich_display()).__name__)
"""),
    md("""
## Integrated workflow: one graph across the models

The same `g` flowed through property writes, an owned table with explicit writeback, a sparse adjacency projection, a PageRank pipeline, temporal publications, a frozen index, and a checked view-scoped update. Its graph identity stayed in `g`; tables and matrices were derived values. Read views retained earlier values while later writes advanced the owner.
"""),
    code("""
latest = g.read_view()
summary = latest.nodes_table().base_table()
print('nodes', latest.node_count(), 'edges', latest.edge_count())
print('score column', summary['score'].to_list())
print('adjacency shape', latest.adjacency_matrix().shape)
print('current state', g.current_state_id, 'recorded states', len(g.commit_history()))
"""),
    md("""
## API appendix

The [current public API inventory](../appendices/current-public-api-inventory.md) is the searchable appendix for this notebook. It groups every root `groggy.__all__` binding and the public members of those classes, plus Python public definitions in `groggy` modules and Rust public declarations by source module. Each row records signature, short description or role, status, and source link. "Exposed; not exercised here" is deliberately narrower than "verified." The source links resolve from the appendix within `docs/`.

### Status and limits

| Status | Meaning |
|---|---|
| Implemented and demonstrated | A notebook cell above executes against the in-tree build. |
| Implemented with restrictions | Available but bounded by ownership, numeric type, sparse domain, source pin, or checked publication rules. |
| Experimental/compatibility | `Graph.experimental`, legacy aliases such as `StatsArray`, compatibility adapters, and some visualization frontends. |
| Planned/deferred | Roadmap material is not treated as implemented; see `notes/planning/` separately. |

**Known documentation discrepancy:** `docs/guide/neural.md` contains conceptual examples using `Graph.adjacency_matrix()`, `GraphMatrix.matmul()`, and `g.neural.message_pass()` while the runtime presents `Graph.read_view().adjacency_matrix()`, `GraphMatrix.multiply()`, and the actual neural/matrix surface. Those snippets are conceptual rather than executable API examples. The legacy `docs/guide/pipeline.md` states all pipelines execute entirely in Rust; Python still validates/builds handles and profiles calls, with computation delegated to Rust. Some guide examples use old accessor patterns. See the executable cells and inventory for current calls.
"""),
]

notebook = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(notebook, OUT / "groggy_current_implementation.ipynb")


print(f"Wrote historical review notebook with {len(cells)} cells; the current API inventory is maintained separately")
