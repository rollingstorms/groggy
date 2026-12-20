# Atomic meta-node composition

`selection.collapse(...)` prepares the complete result before modifying the
owner graph: node aggregations, retained membership, boundary edge attributes,
and optional removal of original nodes. On a publishing graph, success creates
one accepted version, with the same default effective/recorded acceptance clock
for its changes. `commit()` can then label that version as a checkpoint.
`Graph(manual=True)` stages the same operation without publishing; a later
explicit commit accepts its pending changes.

```python
from groggy import Graph

graph = Graph(directed=True)
a, b, outside = graph.add_nodes([{"amount": 2}, {"amount": 4}, {}])
graph.add_edges([(outside, a, {"weight": 1}), (b, outside, {"weight": 3})])
before = graph.current_state_id
prior = graph.read_view()
meta = graph.induced_subgraph([a, b]).collapse(
    node_aggs={"total": ("sum", "amount")},
    edge_aggs={"weight": "sum"},
    node_strategy="collapse",
    allow_missing_attributes=False,
)
assert graph.current_state_id == before + 1
assert graph.get_node_attr(meta.id, "total") == 6
assert set(graph.node_ids) == {outside, meta.id}
assert set(meta.expand().node_ids) == {a, b}
assert prior.node_attr(a, "amount") == 2
assert {graph.edge_endpoints(e) for e in graph.edge_ids} == {
    (outside, meta.id), (meta.id, outside)
}
```

## Aggregation and validation

- Node source/target mappings are honored. Count counts selected nodes.
- Strict mode rejects a source with no observations. Lenient mode supplies zero
  for sum/mean/min/max and empty text for first/last/concatenation. Explicit native
  defaults apply only when no observations exist. Null is an observation and
  remains governed by the chosen aggregation's existing numeric/value policy.
- Node IDs and original edge IDs are processed in increasing order. First/last
  follow this order. Text concatenation accepts normal and compact text;
  `concat_unique` sorts distinct logical strings.
- Unknown functions, reserved/duplicate node targets, inactive or non-internal
  selections, unsupported managed external-ID copying and aggregation failures
  reject before entity IDs, group contents, deltas or versions are created.
  Capacity reservations may occur during validation. Allocation aborts and native
  callers corrupting storage through mutable escape hatches are outside this
  rejection guarantee. Python collapse retains its existing `RuntimeError`
  translation for execution failures.

## Boundary edges

Aggregate creates one edge per external endpoint and direction. Directed incoming
and outgoing edges remain distinct. Undirected edges retain the conventional
meta-node-to-external storage orientation. Internal edges are retained as group
membership and are not emitted as self-loops. `keep_external` creates one new edge
per original boundary edge, preserving parallel facts and attributes, except
requested generated metadata (`edge_count=1`, entity marker, source/target).
`drop_all` emits none. New boundary edges always have new internal IDs; managed
external IDs must be assigned through explicit upserts.

The native configuration also supports count-only edges, per-group minimum edge
counts and suppressing automatic edges to existing meta-nodes. Explicit selectors,
preset resolution and real external-pair contraction are described in
[Composer options and contraction](composer-options.md).

## Retained scope

Canonical node identity remains meta; preset/custom domain kinds become semantic
labels. Group storage retains immutable selected membership, properties and topology
from its source state; retained archives preserve those revisions. This completes the three composer requirements in 09.4b.2b, not every native
constructor, mutable storage accessor, algorithm or table writeback.

Native `Graph::create_meta_node(reference)` also uses prepared execution in both
publishing and manual modes. It validates retained-reference existence before
allocating an ID; membership may include inactive entities. Reference validation
checks storage membership without cloning the group's node/edge sets. This does
not make global `get_meta_nodes()` selection constant time: that API still scans
active nodes. See [creation evidence](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-10/prepared-meta-creation-2026-10-25.md).

## Frozen temporal source reads

New composition also pins the selected source properties/topology as an immutable
group revision. `graph.read_view_at(T).meta_subgraph(meta_id)` reads that explicit
source, including after original members are deactivated. Subnode updates do not
change older group revisions. To choose another source state, retain a new group
and explicitly publish its reference; see [effective-time reads](effective-time-reads.md).
Default `expand()` results and GraphView.meta_subgraph read that retained source.
Explicit connected compatibility is available separately.

## Atomic collection collapse

`ComponentsArray.collapse(...)` and `SubgraphArray.collapse(...)` evaluate every
plan against the same captured source, then publish **one** mutation for the
whole collection. Each summary keeps its own immutable retained group revision.
A later aggregation/selection/validation failure leaves earlier selections,
properties, retained groups, next IDs and accepted history unchanged. Manual
mode stages the whole collection for a later explicit checkpoint.

```python
pairs = Graph()
pairs.add_nodes([{"x": 2}, {"x": 4}, {"x": 7}, {"x": 9}])
pairs.add_edges([(0, 1), (2, 3)])
components = pairs.connected_components()
head = pairs.current_state_id
summaries = components.collapse(
    node_aggs={"total": ("sum", "x")}, node_strategy="collapse",
    allow_missing_attributes=False,
)
assert pairs.current_state_id == head + 1
assert sorted(pairs.get_node_attr(meta.id, "total") for meta in summaries) == [6, 16]
assert sorted(sorted(meta.expand().node_ids) for meta in summaries) == [[0, 1], [2, 3]]
```

This changes collection publication from one version per selection to one version
per operation. Empty collections publish nothing. Stale or mixed-owner inputs
reject before effects. Destructive overlapping selections and boundary edges
pointing at nodes removed by another plan reject explicitly; arbitrary cross-plan
rewiring is not implied. Native callers use `MetaNodePlan::execute_many` with
`(MetaNodePlan, Subgraph)` pairs. All plans are declarative: unrestricted custom
callbacks do not become atomic by calling this API. Streaming iterators and
multistage topology pipelines remain separate unfinished work.

## Initial meta-node properties

`Graph.create_meta_node(group, attrs=..., effective_at=...)` and the same
`DurableGraph` method accept initial user properties. Meta identity, the managed
`contains_subgraph` reference, semantic labels and content share **one prepared
mutation**. Durable creation validates the installed schema against the whole
proposed state and writes one accepted batch record. Required episode fields can
therefore be present at creation. A rejected value/schema/reference leaves node
allocation, properties, accepted head and journal bytes unchanged.

```python
from groggy import Graph

facts = Graph(directed=True)
facts.add_nodes(2)
fact = facts.add_edge(0, 1, confidence=0.8)
evidence = Graph()
revision = evidence.retain_group(facts.read_view().select_edges([fact]), kind="evidence")
head = evidence.current_state_id
episode = evidence.create_meta_node(
    revision,
    attrs={"labels": ["Episode"], "content": "Original supporting text", "raw": b"\x00\xff"},
    effective_at=20,
)
assert evidence.current_state_id == head + 1
assert evidence.read_view_at(19).node_ids == []
assert evidence.read_view_at(20).node_attr(episode, "content") == "Original supporting text"
assert evidence.read_view().meta_subgraph(episode).edge_attr(fact, "confidence") == 0.8
```

`attrs` is an optional dictionary. `entity_type`, `external_id` and
`contains_subgraph` cannot be assigned through it. Other typed reference values
must already resolve in the owner. Labels retain the normal validation and sort
order; content uses the existing lossless property codec. Supplying no attributes
preserves the previous API. In manual compatibility mode, an omitted effective
time stages all these changes together; an explicit effective time follows the
existing publishing creation path and requires a clean working state.

The source group must **already be retained** for `create_meta_node`: retention
and low-level meta creation remain separate explicit boundaries. Use
[create_evidence](atomic-evidence.md) for one checked source-retention/episode
transaction with source-qualified identity and exact version lookup. A bare
group content hash or local numeric ID alone does not establish continuing fact
identity across independent owners. [Correction/withdrawal](evidence-lifecycle.md) uses explicit timed property/reference changes (17.2).
