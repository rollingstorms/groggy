"""Build an executable, recipe-oriented atlas for Groggy's Python graph language."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/reviews/groggy-language-atlas.ipynb"


def md(source):
    return nbf.v4.new_markdown_cell(source.strip())


def py(source):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    md("""
# Groggy language atlas: many abilities, a few lines each

This is an **executable dictionary of primitives**, not a single showcase story. Each recipe asks a question, shows the shortest useful expression, identifies its result type, and says whether it reads or changes the graph. The same six-person graph makes the expressions comparable; built-in generators, temporal batches, hierarchy, and durable storage provide additional contexts.

**Execution target:** the in-tree Groggy 0.6.0 Python extension. Run top to bottom. The cells deliberately use Groggy for all graph operations. NumPy is used only to inspect numerical results.

The guiding grammar is:

```text
Graph (owner) → capture → GraphView (frozen state + selected nodes/edge instances)
GraphView → select / filter / traverse / pattern → GraphView or ID list
GraphView → table / matrix / algorithm → owned analytical value
Graph + checked batch / explicit writeback → new accepted state
```

Use the [primitive dictionary](#primitive-dictionary) to jump to a feature. The [capability matrix](../api/capability-matrix.md) tracks the current supported surface and its limits; this atlas demonstrates how representative primitives compose.
"""),
    py("""
import groggy as gr
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

assert gr.__version__.startswith('0.6')
print('Groggy', gr.__version__)
"""),
    md("""
## 1. Generate a graph in one line

**Question:** How much structure can Groggy create before we write an edge loop? The generator functions return independent mutable `Graph` owners. The named examples below are deterministic; `social_network` also accepts a seed. Generators are convenient starting points, not a special graph type.
"""),
    py("""
path = gr.generators.path_graph(6)
grid = gr.generators.grid_graph([3, 3])
karate = gr.generators.karate_club()
social = gr.generators.social_network(12, communities=3, seed=7)
assert (path.node_count(), grid.node_count(), karate.edge_count()) == (6, 9, 78)
print('path/grid/karate/social:', [(x.node_count(), x.edge_count()) for x in (path, grid, karate, social)])
"""),
    md("""
## 2. Build one typed graph in bulk

**Question:** What is the smallest useful property graph? `add_nodes` and `add_edges` take rows; each edge has its own ID, even when endpoints repeat. Direction, properties, labels, relationship types, and external IDs belong to the graph owner. This cell creates the shared dataset for the rest of the atlas.
"""),
    py("""
g = gr.Graph(directed=True)
people = [('Ada', 'research', 9), ('Bea', 'research', 7),
          ('Cy', 'design', 6), ('Dee', 'design', 4),
          ('Eli', 'ops', 3), ('Fay', 'ops', 8)]
ids = g.add_nodes([{'name': name, 'team': team, 'score': score}
                   for name, team, score in people])
edges = g.add_edges([
    (0, 1, {'weight': 1.0, 'relationship_type': 'works_with'}),
    (0, 1, {'weight': 2.0, 'relationship_type': 'works_with'}),
    (1, 2, {'weight': 1.0, 'relationship_type': 'handoff'}),
    (2, 3, {'weight': 1.0, 'relationship_type': 'works_with'}),
    (3, 4, {'weight': 1.0, 'relationship_type': 'handoff'}),
    (4, 5, {'weight': 1.0, 'relationship_type': 'works_with'}),
    (5, 0, {'weight': 1.0, 'relationship_type': 'works_with'}),
    (1, 5, {'weight': 2.0, 'relationship_type': 'handoff'}),
    (2, 2, {'weight': 1.0, 'relationship_type': 'review'}),
])
assert ids == list(range(6)) and edges == list(range(9))
assert g.edge_endpoints(0) == g.edge_endpoints(1) == (0, 1)
print(g.node_count(), 'nodes;', g.edge_count(), 'edge instances')
"""),
    md("""
### Property, label, kind, and external identity

`labels` is a validated text-vector node property, and `relationship_type` is a validated edge property. Their convenience setters and finders speak the property-graph vocabulary. External IDs have lookup/uniqueness semantics beyond an arbitrary attribute. These methods **mutate and publish** in automatic mode.
"""),
    py("""
g.set_node_labels(0, ['Person', 'Researcher'])
g.set_node_external_id(0, 'person:ada')
assert g.node_by_external_id('person:ada') == 0
assert g.nodes_with_label('Researcher') == [0]
assert g.edges_with_relationship_type('handoff') == [2, 4, 7]
print('labels', g.node_labels(0), 'first edge kind', g.edge_relationship_type(0))
"""),
    md("""
## 3. Capture a graph: the central idea

**Question:** What do I hold when I query? `g.query()` and `g.read_view()` return `GraphView`: immutable selected membership plus captured state. They create no publication. The view can survive later owner changes and can be passed between readers. The owner `g` remains the mutation authority. `g.connected_view()` is the explicit live compatibility selection.
"""),
    py("""
q = g.query()
assert isinstance(q, gr.GraphView)
assert q.node_ids == ids and q.edge_ids == edges
print('captured state', q.write_state_id, 'nodes', q.node_ids, 'edges', q.edge_ids)
"""),
    md("""
## 4. Read entities, aligned columns, and property presence

**Question:** How does a view act like a graph and a column store? `q.nodes[id]` and `q.edges[id]` are readonly entity handles. `q.nodes['score']` is a column aligned to ascending `q.node_ids`; `presence` distinguishes missing from explicit null. Column extraction does not publish.
"""),
    py("""
assert q.nodes[0].name == 'Ada'
assert q.edges[0].endpoints == (0, 1)
assert q.nodes['score'].to_list() == [9, 7, 6, 4, 3, 8]
assert q.nodes.presence('score').to_list() == [True] * 6
print('Ada', q.nodes[0].to_dict(), 'scores', q.nodes['score'].to_list())
"""),
    md("""
## 5. `WHERE`: filter nodes and edges

**Question:** Which people score at least seven? `filter_nodes` returns a **GraphView**, with the edges from the parent view whose endpoints remain selected. `filter_edges` selects exact edge instances and their endpoints. The same predicate can be written as a string or a typed `NodeFilter`/`EdgeFilter`. Filtering never mutates the owner.
"""),
    py("""
high = q.filter_nodes('score >= 7')
handoffs = q.filter_edges('relationship_type == "handoff"')
assert high.node_ids == [0, 1, 5] and high.edge_ids == [0, 1, 6, 7]
assert handoffs.edge_ids == [2, 4, 7]
print('high-score graph', high.node_ids, high.edge_ids)
print('handoff graph', handoffs.node_ids, handoffs.edge_ids)
"""),
    py("""
typed = q.filter_nodes(gr.NodeFilter.has_attribute('score'))
assert typed.node_ids == ids
assert q.filter_edges(gr.EdgeFilter.connects_nodes(0, 1)).edge_ids == [0, 1]
print('typed predicates select', typed.node_count(), 'nodes and both parallel edges')
"""),
    md("""
## 6. `ORDER BY`, `LIMIT`, then a graph

**Question:** Who are the top two scores? `query_nodes` returns an **ordered ID list**. The view itself keeps canonical ID order. `select_nodes(page)` turns a page of IDs back into a frozen graph selection with induced edges. `query_edges` provides the corresponding edge IDs.
"""),
    py("""
page = q.query_nodes('score >= 7', order_by='score', descending=True, limit=2)
top_two = q.select_nodes(page)
assert page == [0, 5] and top_two.node_ids == [0, 5]
print('ordered IDs', page, 'selected graph', top_two.node_ids, top_two.edge_ids)
"""),
    md("""
## 7. Select exact identity and preserve scope

**Question:** Can we keep one parallel edge but exclude the other? `select_edges` uses original edge IDs. Any later node selection stays inside the parent edge scope; it cannot reintroduce a parallel edge that the parent excluded.
"""),
    py("""
one_edge = q.select_edges([0])
assert one_edge.node_ids == [0, 1] and one_edge.edge_ids == [0]
assert one_edge.select_nodes([0, 1]).edge_ids == [0]
print('one edge', one_edge.edge_ids, 'weight', one_edge.edge_attr(0, 'weight'))
"""),
    md("""
## 8. Traverse: the graph equivalent of repeated joins

**Question:** Who is reachable within two handoffs from Ada? `within_hops` returns a selected graph, not merely distances. `bfs`/`dfs` also return graph selections; `bfs_distances` and `dijkstra_distances` return calculated rows. Direction is explicit for bounded traversal. All respect the parent view's selected edge instances.
"""),
    py("""
near = q.within_hops([0], 2, direction='outgoing')
incoming = q.within_hops([0], 1, direction='incoming')
assert near.node_ids == [0, 1, 2, 5]
assert incoming.node_ids == [0, 5]
print('two outgoing hops', near.node_ids, 'one incoming hop', incoming.node_ids)
"""),
    py("""
bfs_graph = q.bfs(0, max_depth=2)
unweighted = q.bfs_distances(0)
weighted = q.dijkstra_distances(0, weight_attr='weight')
assert bfs_graph.node_ids == near.node_ids
print('BFS graph', bfs_graph.node_ids)
print('unweighted', unweighted, 'weighted', weighted)
"""),
    md("""
## 9. Paths are selected graphs

**Question:** Which *specific edge instances* form a route? `shortest_path_subgraph` returns a `GraphView` for the path or `None` when no route exists. It retains the original IDs and properties. This is more useful for further queries than a bare path length.
"""),
    py("""
route = q.shortest_path_subgraph(0, 4)
assert route is not None and route.node_ids == [0, 1, 2, 3, 4]
assert route.edge_ids == [0, 2, 3, 4]
assert one_edge.shortest_path_subgraph(0, 4) is None
print('route edge instances', route.edge_ids)
"""),
    md("""
## 10. View algebra: `AND`, `OR`, and `EXCEPT`

**Question:** Which high-score people are also nearby? Views from one captured state support intersection, union-like merge, and subtraction. These combine selected membership, including edge scope. The methods reject incompatible captures instead of guessing that equal numeric IDs mean the same state.
"""),
    py("""
close = q.within_hops([0], 1)
both = high.intersect_with(close)
either = high.merge_with(close)
far_high = high.subtract_from(close)
assert both.node_ids == [0, 1] and far_high.node_ids == [5]
print('AND', both.node_ids, 'OR', either.node_ids, 'EXCEPT', far_high.node_ids)
"""),
    md("""
## 11. Group and sample graph selections

**Question:** Can a query return several graphs? `group_by_nodes` returns views induced by each property value. `sample` returns a bounded, seeded view. Both remain pinned to the same captured state and are useful as algorithm inputs.
"""),
    py("""
teams = q.group_by_nodes('team')
sample = q.sample(3, seed=13)
assert sorted(sorted(v.node_ids) for v in teams) == [[0, 1], [2, 3], [4, 5]]
assert sample.node_ids == q.sample(3, seed=13).node_ids
print('team views', [v.node_ids for v in teams], 'sample', sample.node_ids)
"""),
    md("""
## 12. Build a captured secondary index

**Question:** What changes when the same frozen query is repeated? `build_index` creates an explicit transient index over named properties/topology. It returns `GraphQueryIndex`; it is not a graph mutation or a persistent database index. `find_nodes` gives IDs; `filter_nodes` gives a view. An unindexed query requires `allow_scan=True`.
"""),
    py("""
index = q.build_index(node_properties=['team', 'score', 'labels'],
                      edge_properties=['relationship_type', 'weight'])
assert index.find_nodes('team == "research"') == [0, 1]
assert index.filter_nodes('score >= 7').node_ids == high.node_ids
assert index.nodes_with_label('Researcher').node_ids == [0]
print('indexed researchers', index.find_nodes('team == "research"'))
"""),
    md("""
## 13. Match a finite graph pattern

**Question:** Which research person hands work to a design person? `GraphPattern` names node and edge variables. `match_pattern` returns bindings with exact edge IDs; `match_view(row)` turns one match into a GraphView. This is a finite conjunctive matcher, not a general Cypher parser.
"""),
    py("""
pattern = gr.GraphPattern(
    nodes=[{'name': 'researcher', 'filter': 'team == "research"'},
           {'name': 'designer', 'filter': 'team == "design"'}],
    edges=[{'name': 'handoff', 'source': 'researcher', 'target': 'designer',
            'filter': 'relationship_type == "handoff"'}],
)
matches = index.match_pattern(pattern)
assert matches.bindings == [{'nodes': {'researcher': 1, 'designer': 2},
                             'edges': {'handoff': 2}}]
assert matches.match_view(0).edge_ids == [2]
print('binding', matches.bindings[0], 'as graph', matches.match_view(0).node_ids)
"""),
    md("""
## 14. Compare structural and algorithmic answers

**Question:** What can be calculated directly from the pin? GraphView exposes degrees, components, PageRank, centrality, community methods, and structural summaries. These return owned calculations or views; they do not publish attributes. The example compares centrality on the entire graph and a filtered subgraph. The clustering summary shown below currently requires an undirected graph, so it uses the generated karate graph.
"""),
    py("""
whole_rank = dict(q.pagerank(max_iter=100).scores)
local_rank = dict(high.pagerank(max_iter=100).scores)
assert set(whole_rank) == set(ids) and set(local_rank) == set(high.node_ids)
print('whole graph PageRank', sorted(whole_rank.items(), key=lambda row: -row[1])[:3])
print('selected PageRank', local_rank)
"""),
    py("""
components = q.connected_components()
degrees = [(node, q.degree(node)) for node in q.node_ids]
clustering = karate.read_view().clustering_coefficient(0)
assert len(components) == 1 and clustering >= 0
print('components', [v.node_ids for v in components], 'degrees', degrees,
      'karate clustering', clustering)
"""),
    md("""
## 15. Project to a table

**Question:** How do graph selections enter relational analysis? `nodes_table`, `edges_table`, and `table` export owned rows with structural IDs. `BaseTable` then supports query, group, aggregate, join, and reshaping. Editing a table does not mutate `g`; source-pinned writeback is explicit and checked.
"""),
    py("""
node_table = q.nodes_table().base_table()
edge_table = q.edges_table().base_table()
assert node_table['score'].to_list() == [9, 7, 6, 4, 3, 8]
assert edge_table['edge_id'].to_list() == edges
print('node columns', node_table.column_names)
print('edge columns', edge_table.column_names)
"""),
    py("""
team_counts = node_table.group_by(['team']).count()
chosen_rows = node_table.filter('score >= 7').select(['node_id', 'name', 'score'])
joined = node_table.select(['node_id', 'team']).join(
    node_table.select(['node_id', 'score']), on='node_id')
assert chosen_rows.nrows == 3 and joined.nrows == 6
print('grouped shape', team_counts.shape, 'chosen rows', chosen_rows.nrows,
      'joined columns', joined.column_names)
"""),
    md("""
## 16. Project to a matrix

**Question:** How does edge identity become linear algebra? `adjacency_matrix` sums parallel weighted edges and labels rows/columns by original node ID. `to_matrix` exports numeric node properties. Matrices are owned values; graph transforms and factorizations do not write to the graph.
"""),
    py("""
adj = q.adjacency_matrix(sparse=True, weight_attr='weight')
features = q.to_matrix()
assert adj.shape == (6, 6) and adj.get(0, 1) == 3.0
assert features.columns == ['score']
print('weighted adjacency', adj.shape, 'sparse', adj.is_sparse,
      'feature columns', features.columns)
"""),
    py("""
laplacian = adj.to_laplacian()
print('matrix rank', adj.to_dense().rank(), 'Laplacian shape', laplacian.shape)
"""),
    md("""
## 17. Run an algorithm pipeline and a custom builder

**Question:** How do calculated values become graph properties? A `Pipeline` of algorithm handles and an `AlgorithmBuilder` compile declarative work. `atomic=True` stages supported property results behind one checked publication. Here we operate on an **independent copy** of the captured graph so the earlier query remains an untouched reference.
"""),
    py("""
work = q.to_graph()
before = work.current_state_id
pr_step = gr.algorithms.centrality.pagerank(max_iter=40, output_attr='rank')
gr.Pipeline([pr_step])(work.view(), atomic=True)
assert work.current_state_id == before + 1
assert work.get_node_attr(0, 'rank') is not None
assert q.node_attr(0, 'rank') is None
print('one pipeline publication', before, '→', work.current_state_id)
"""),
    py("""
builder = gr.AlgorithmBuilder('degree_feature')
seed = builder.init_nodes(default=0.0)
builder.attach_as('degree_feature', builder.node_degrees(seed))
work.view().apply(builder.build(atomic=True), atomic=True)
assert work.get_node_attr(0, 'degree_feature') is not None
print('custom compiled degree', work.get_node_attr(0, 'degree_feature'))
"""),
    md("""
## 18. Freeze the answer while the owner changes

**Question:** What happens to earlier answers after an update? `q`, its child views, the index, and derived table/matrix values keep their original capture. A fresh `g.query()` sees the new owner state. The index can be rebuilt explicitly from that new pin. This is the most important ownership rule in the atlas.
"""),
    py("""
old = q.node_attr(0, 'score')
g.set_node_attr(0, 'score', 1)
assert q.node_attr(0, 'score') == old == 9
assert g.query().node_attr(0, 'score') == 1
assert index.find_nodes('score >= 7') == [0, 1, 5]
fresh_index = index.rebuild(g.query())
assert fresh_index.find_nodes('score >= 7') == [1, 5]
print('captured/live score', old, g.get_node_attr(0, 'score'))
"""),
    md("""
## 19. Turn a view into an independent graph

**Question:** When do I get a new mutation owner? `to_graph()` copies a selected captured state into a `Graph` with its original IDs, direction, and values. Mutating the copy cannot alter the source. This is distinct from a `GraphView`, which has no direct setter.
"""),
    py("""
independent = high.to_graph()
assert sorted(independent.node_ids.to_list()) == high.node_ids
independent.set_node_attr(0, 'score', 100)
assert high.node_attr(0, 'score') == 9
assert g.get_node_attr(0, 'score') == 1
print('copy/capture/live', independent.get_node_attr(0, 'score'),
      high.node_attr(0, 'score'), g.get_node_attr(0, 'score'))
"""),
    md("""
## 20. Publish one checked update from a view

**Question:** Can a frozen selection authorize a write? `apply_view_batch` checks the view's graph, branch, state, and selected scope. It returns a **new** view and state ID while the input view stays unchanged. This is an explicit owner operation, not a mutable view method.
"""),
    py("""
write_source = g.query().select_nodes([0, 1])
change = gr.GraphBatch()
change.set_node_attr(1, 'reviewed', True)
result = g.apply_view_batch(write_source, change, 'review', 'atlas')
assert write_source.node_attr(1, 'reviewed') is None
assert result['view'].node_attr(1, 'reviewed') is True
print('accepted state', result['state_id'], 'selected IDs', result['view'].node_ids)
"""),
    md("""
## 21. Reconstruct time without mutating the present

**Question:** What did the graph say at effective time 25? `GraphBatch(effective_at=...)` publishes a delta; `read_view_at` reconstructs a frozen temporal graph from accepted history. A later correction can change a fresh reconstruction while an earlier pin remains stable. The recorded acceptance cutoff is a separate dimension.
"""),
    py("""
timed = gr.Graph()
first_batch = gr.GraphBatch(effective_at=10)
first_batch.add_node(status='new')
first = timed.apply_batch(first_batch, 0, 'created', 'atlas')['state_id']
second_batch = gr.GraphBatch(effective_at=30)
second_batch.set_node_attr(0, 'status', 'done')
timed.apply_batch(second_batch, first, 'completed', 'atlas')
at_25 = timed.read_view_at(25)
assert at_25.node_attr(0, 'status') == 'new'
assert timed.read_view_at(35).node_attr(0, 'status') == 'done'
print('effective 25/35', at_25.node_attr(0, 'status'),
      timed.read_view_at(35).node_attr(0, 'status'))
"""),
    py("""
correction = gr.GraphBatch(effective_at=20)
correction.set_node_attr(0, 'status', 'in progress')
timed.apply_batch(correction, timed.current_state_id, 'correction', 'atlas')
assert at_25.node_attr(0, 'status') == 'new'
assert timed.read_view_at(25).node_attr(0, 'status') == 'in progress'
print('old/new reconstruction', at_25.node_attr(0, 'status'),
      timed.read_view_at(25).node_attr(0, 'status'))
"""),
    md("""
## 22. Retain a group, then expand a meta node

**Question:** Can a graph contain a frozen graph inside it? `retain_group` stores a captured group revision; `create_meta_node` refers to it. `meta_subgraph` returns that original GraphView, even after the outer owner changes. `Subgraph.collapse` is another composition path with aggregation and explicit extraction/collapse strategies.
"""),
    py("""
hierarchy = gr.Graph()
hierarchy.add_nodes([{'name': 'Ada'}, {'name': 'Bea'}, {'name': 'Cy'}])
hierarchy.add_edge(0, 1)
group = hierarchy.retain_group(hierarchy.read_view().select_nodes([0, 1]), kind='team')
meta = hierarchy.create_meta_node(group)
frozen_members = hierarchy.read_view().meta_subgraph(meta)
hierarchy.set_node_attr(0, 'name', 'Ada changed')
assert frozen_members.node_attr(0, 'name') == 'Ada'
print('meta node', meta, 'retained members', frozen_members.node_ids)
"""),
    md("""
## 23. Persist, reopen, and keep a frozen read

**Question:** Does the same model survive a process boundary? `DurableGraph` journals accepted writes. Reopening recovers data and history; an already captured `GraphView` remains readable after the store closes. The temporary directory keeps this notebook side-effect free.
"""),
    py("""
with TemporaryDirectory() as directory:
    journal = Path(directory) / 'atlas.ggj'
    with gr.DurableGraph.create(journal) as store:
        node = store.writer(author='atlas').upsert_nodes(
            [{'external_id': 'person:ada', 'score': 9}])[0]
        durable_pin = store.query()
    with gr.DurableGraph.open(journal) as reopened:
        assert reopened.node_by_external_id('person:ada') == node
        assert reopened.get_node_attr(node, 'score') == 9
    assert durable_pin.node_attr(node, 'score') == 9
    print('recovered ID', node, 'frozen score', durable_pin.node_attr(node, 'score'))
"""),
    md("""
## 24. Inspect or visualize the exact selection

**Question:** What would a viewer receive? `GraphView.viz` captures the selected immutable graph. Rich table/matrix representations offer headless notebook inspection. Interactive displays require a compatible frontend, so this cell does not start a server.
"""),
    py("""
assert 'GraphView' in repr(high.viz)
print('viz accessor', repr(high.viz))
print('selected table', type(high.nodes_table().rich_display()).__name__)
"""),
    md("""
## 25. A custom algorithm that *finds* a subgraph

**Question:** Can selection itself be an algorithm? The builder's sampling steps choose nodes and emit a selected graph. The default sampler route returns a pinned `Subgraph`; `pin_view()` makes the immutable `GraphView` boundary explicit. This is a compact example of a custom graph-finding program rather than a property filter.
"""),
    py("""
chooser = gr.builder('choose_three')
mask = chooser.sample_nodes(count=3, seed=17)
chooser.emit_subgraphs(mask, mode='unified')
custom_sampler = chooser.build_sampler()
chosen = path.view().sample(custom_sampler)[0].pin_view()
assert isinstance(chosen, gr.GraphView) and chosen.node_count() == 3
print('custom selected graph', chosen.node_ids, chosen.edge_ids)
"""),
    md("""
## 26. Write back selected table rows explicitly

**Question:** When does a table edit become a graph change? A view exports a source-pinned table with row identity. Editing owned cells changes only that table. `update_source_graph` checks its retained source and publishes chosen property columns in one operation, returning a refreshed view. Joins do not infer write identity automatically.
"""),
    py("""
table_owner = gr.Graph()
table_owner.add_nodes([{'score': 1}, {'score': 2}, {'score': 3}])
source = table_owner.query()
editable = source.nodes_table().base_table().sort_by('score', ascending=False).head(2).select(['score'])
assert editable.source_entity_ids == [2, 1]
editable['score'] = [30, 20]
assert table_owner.get_node_attr(2, 'score') == 3
written = editable.update_source_graph(table_owner, ['score'])
assert written['view'].node_ids == [1, 2]
assert table_owner.get_node_attr(2, 'score') == 30
assert source.node_attr(2, 'score') == 3
print('table writeback state', written['state_id'], 'old/new score',
      source.node_attr(2, 'score'), table_owner.get_node_attr(2, 'score'))
"""),
    md("""
## 27. Differentiate a numerical graph projection

**Question:** Can a feature matrix participate in gradients? `to_matrix()` gives an owned numeric projection. Supported `GraphMatrix` operations track derivatives after `requires_grad_(True)`. The gradient belongs to the matrix tape and does not publish a graph property. Operation and sparse-domain restrictions still apply.
"""),
    py("""
features_for_grad = q.to_matrix().requires_grad_(True)
(features_for_grad * 2.0).backward()
assert features_for_grad.grad.shape == features_for_grad.shape
assert np.allclose(features_for_grad.grad.to_numpy(), 2.0)
assert q.node_attr(0, 'score') == 9
print('projected gradient shape', features_for_grad.grad.shape)
"""),
    md("""
## 28. Index a timeline, not just a captured state

**Question:** How are repeated effective-time questions different from a property index on one view? `build_effective_index` captures accepted lineage and event postings. It reads states and event windows, while `GraphView.build_index` indexes one selected state. Both are transient read objects and require an explicit rebuild for later accepted changes.
"""),
    py("""
timeline = timed.build_effective_index()
events = timeline.node_events(0, 20, 30)
assert timeline.read_view_at(25).node_attr(0, 'status') == 'in progress'
assert [row['effective_at'] for row in events] == [20, 30]
print('effective events', [(row['effective_at'], row['kind']) for row in events])
"""),
    md("""
## 29. Branch, merge, and restore retained state

**Question:** Can two histories recombine while old views stay stable? The branch name selects a retained head. `prepare_merge` gives a checked plan, `resolve` chooses an outcome, and `finish_merge` publishes one two-parent result. `restore_state(..., mode='switch')` retargets a branch without publishing an inverse delta; `mode='tracked'` is the explicit publication alternative.
"""),
    py("""
versioned = gr.Graph()
versioned.add_node(value=0)
base = versioned.current_state_id
versioned.create_branch('right')
versioned.set_node_attr(0, 'left', 1)
left_state = versioned.current_state_id
versioned.checkout_branch('right')
versioned.set_node_attr(0, 'right', 2)
right_state = versioned.current_state_id
versioned.checkout_branch('main')
before_merge = versioned.query()
plan = versioned.prepare_merge(right_state, expected_state=left_state)
assert plan.base_state == base and plan.conflicts == []
merged_state = versioned.finish_merge(plan.resolve())
assert versioned.get_node_attr(0, 'left') == 1
assert versioned.get_node_attr(0, 'right') == 2
assert before_merge.node_attr(0, 'right') is None
print('base/left/right/merged', base, left_state, right_state, merged_state)
"""),
    py("""
selected_head = versioned.current_state_id
assert versioned.restore_state(left_state, mode='switch', expected_state=selected_head) == left_state
assert versioned.get_node_attr(0, 'right') is None
assert versioned.snapshot_at_commit(merged_state).node_attr(0, 'right').value == 2
print('selected state after switch', versioned.current_state_id,
      'retained merged state', merged_state)
"""),
    md("""
## 30. The language in three short expressions

These lines combine properties, topology, and an algorithm without changing the owner. Each intermediate is still a GraphView, so it can be queried, projected, indexed, or visualized. The chosen path through the API is visible in the types.
"""),
    py("""
answer = q.filter_nodes('score >= 7').within_hops([0], 2)
rows = answer.nodes_table().base_table().select(['name', 'score'])
ranking = answer.pagerank().scores
print('selected graph', answer.node_ids, 'rows', rows.shape, 'ranked IDs', [n for n, _ in ranking])
"""),
    md("""
## Primitive dictionary

| Need | Groggy expression | Result | Effect |
|---|---|---|---|
| Generate a known graph | `generators.path_graph`, `grid_graph`, `karate_club` | `Graph` | new owner |
| Generate a seeded synthetic graph | `generators.social_network(..., seed=...)` | `Graph` | new owner |
| Add many entities | `Graph.add_nodes`, `add_edges` | ID lists | publishes |
| Give semantic kinds | `set_node_labels`, `set_edge_relationship_type` | `None` | publishes |
| Give lookup identity | `set_node_external_id`, `node_by_external_id` | `None` / ID | write / read |
| Capture current graph | `Graph.query`, `read_view` | `GraphView` | read |
| Select by property | `GraphView.filter_nodes`, `filter_edges` | `GraphView` | read |
| Use typed predicates | `NodeFilter`, `EdgeFilter` | filter object | read |
| Order and page | `GraphView.query_nodes`, `query_edges` | ordered ID list | read |
| Select exact IDs | `select_nodes`, `select_edges` | `GraphView` | read |
| Read entity or column | `view.nodes[id]`, `view.nodes['score']` | entity / array | read |
| Distinguish null and missing | `view.nodes.presence(name)` | Boolean array | read |
| Bounded topology | `within_hops`, `bfs`, `dfs` | `GraphView` | read |
| Distances and paths | `bfs_distances`, `dijkstra_distances`, `shortest_path_subgraph` | rows / `GraphView` | read |
| Combine selections | `intersect_with`, `merge_with`, `subtract_from` | `GraphView` | read |
| Split by property | `group_by_nodes`, `group_by_edges` | list of views | read |
| Sample nodes | `sample(k, seed=...)` | `GraphView` | read |
| Compile a graph-finding sampler | `builder.sample_nodes`, `emit_subgraphs`, `build_sampler` | pinned selection | read |
| Repeat captured lookups | `build_index`, `GraphQueryIndex.find_nodes` | index / IDs | read |
| Match named topology | `GraphPattern`, `match_pattern`, `match_view` | bindings / `GraphView` | read |
| Calculate on selected graph | `pagerank`, `connected_components`, `degree` | values / views | read |
| Relational projection | `nodes_table`, `edges_table`, `BaseTable.join` | owned table | read |
| Explicit table writeback | `BaseTable.update_source_graph` | state + new view | publishes |
| Numerical projection | `adjacency_matrix`, `to_matrix` | owned matrix | read |
| Differentiate a matrix | `requires_grad_`, `backward`, `grad` | owned gradient | read |
| Publish algorithms | `Pipeline(...)(work.view(), atomic=True)` | selected graph | publishes |
| Compile a custom algorithm | `AlgorithmBuilder` | handle | builds then publishes if applied |
| Get an independent owner | `GraphView.to_graph` | `Graph` | new owner |
| Checked selected write | `Graph.apply_view_batch` | state + new view | publishes |
| Reconstruct effective time | `read_view_at` | `GraphView` | read |
| Index event history | `build_effective_index`, `node_events` | temporal index / rows | read |
| Merge branches | `create_branch`, `prepare_merge`, `finish_merge` | accepted state | publishes merge |
| Restore an older state | `restore_state(mode='switch')` | selected state | branch switch |
| Retain hierarchy | `retain_group`, `create_meta_node`, `meta_subgraph` | ID / view | writes then reads |
| Recover a store | `DurableGraph.create`, `open`, `writer` | durable owner | journaled write |
| Present a selection | `GraphView.viz`, table `rich_display` | display accessor/value | read |

### Important boundaries

- A **GraphView** is a captured, immutable selection. A **Graph** owns mutations. A `Subgraph` may be a pinned default selection or an explicit connected compatibility selection; use `Graph.query()` when you want the captured contract visibly in code.
- Filtering, traversal, indexing, grouping, pattern matching, and numerical projection create **no graph delta**. A batch, checked view write, algorithm persistence, or explicit table writeback does.
- `query_nodes`/`query_edges` return ordered IDs; `filter_nodes`/`filter_edges` return graphs. `GraphView` membership is canonical ID order even after an ordered page is selected.
- Selection retains exact edge-instance scope. Parallel edges and self-loops are distinct. Tables and matrices are owned analytical values; they do not silently update their source graph.
- Effective time and acceptance time are separate. A past pin keeps its captured answer when a later accepted correction changes a fresh reconstruction.

See [the current capability matrix](../api/capability-matrix.md) and [the master checklist](../../notes/planning/graph-engine-flat-checklist.md) for supported boundaries and remaining work. This atlas demonstrates a broad set of primitives; it does not certify production-scale performance or multi-user concurrency.
"""),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(f"Wrote {OUTPUT} with {len(cells)} cells")
