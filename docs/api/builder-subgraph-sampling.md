# Bounded subgraph sampler selectors

`sample.iterate_nodes`, `sample.iterate_edges`, `sample.neighbors` and
`sample.emit_subgraphs` are certified inside property-atomic builder algorithms
and loops. They construct selection objects without changing graph topology or
publishing a version. Later property attachments use the enclosing atomic batch.
Standalone `build_sampler(atomic=True)` now shares the builder's checked staging,
recursive step executor and one acceptance. Its default non-atomic mode remains
available. Connected standalone sampling uses the creator-thread owner. Explicit
atomic samplers also support `sampler.run_durable(store, selected=None)` through
the shared detached executor and journal coordinator described below.

## Standalone durable samplers

Build with `atomic=True`, then call `run_durable`. The optional selection must be
a current immutable view from that store; omitting it selects the whole graph.
The result is a Python **list of immutable GraphViews**, without writable graph
owners. Supported native computation releases the GIL; acceptance returns to the
store's creator thread. This does not allow concurrent access to the store.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from groggy import DurableGraph, Graph
from groggy.builder import AlgorithmBuilder

graph = Graph()
graph.add_nodes(3)
builder = AlgorithmBuilder("durable samples")
builder.attach_as("score", builder.init_nodes(default=7))
builder.emit_subgraphs(builder.iterate_nodes(), induced=False)
sampler = builder.build_sampler(atomic=True)
with TemporaryDirectory() as folder:
    store = DurableGraph.create_from_graph(Path(folder) / "graph.ggj", graph)
    head = store.current_state_id
    samples, profile = sampler.run_durable(store, return_profile=True)
    assert store.current_state_id == head + 1
    assert [sample.node_ids for sample in samples] == [[0], [1], [2]]
    assert samples[0].node_attr(0, "score") == 7
    assert profile["atomic"] and profile["persist_results"]
    store.close()
    assert samples[0].node_attr(0, "score") == 7
```

All steps are checked for detached support before execution. Missing/wrong-typed
sampler output rejects before acceptance, as do failed bodies and cancellation.
Schema and source/allocation guards are rechecked before the journal append.
Optional `schema=` adds a stricter per-call policy. Readonly work publishes no
version or journal bytes. A failed, indeterminate append requires reopening the
store; it must not be blindly retried on the failed owner.

Each sample preserves its individual capture point, including intermediate
foreach values. It is not silently rebound to the final accepted state. Emit fresh
selections when final pending values are wanted. Pending captures have no accepted
write-state coordinate and cannot be used as current mutation inputs. Fixed-child
topology and custom/streaming kernels retain their existing explicit restrictions.

## Selection scope and ownership

Each invocation prepares active selected nodes/edges and validates endpoint
closure. Every source selector must share the exact owner and stay within this
selection, including its own edge endpoint closure. Foreign owners are rejected
even when their numeric IDs coincide. Induction only uses selected edges, so
parallel edges/self-loops excluded by a parent cannot reappear.

Python sampler results are **immutable value snapshots**. Later owner property,
endpoint or membership changes do not alter returned reads. Atomic collection
steps also preserve immutable pins internally; a pass-through retains its original
pin. Emit a fresh child selection after property writes when updated values are
wanted. Low-level Rust non-atomic selectors can remain connected to their owner;
the Python return adapter freezes them before exposing results.

Explicit mutations require a matching current accepted source. Reusing an old
sample as an execution input after an owner update rejects; its reads remain valid.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph(directed=True)
graph.add_nodes([{} for _ in range(4)])
first = graph.add_edge(1, 2)
graph.add_edge(1, 2)  # excluded parallel edge
graph.add_edge(1, 1)  # excluded self-loop
graph.add_edge(2, 3)  # outside the parent selection
parent = graph.subgraph_from_edges([first])
builder = AlgorithmBuilder("bounded")
seeds = builder.iterate_nodes()
expanded = builder.neighbors(seeds, hops=1)
builder.emit_subgraphs(expanded, induced=True)
before = graph.current_state_id
samples = parent.sample(builder.build_sampler())
assert [(sorted(s.node_ids), sorted(s.edge_ids)) for s in samples] == [([1, 2], [first]), ([2], [])]
assert graph.current_state_id == before
```

## Iteration and neighborhoods

Node iteration emits one singleton per ascending selected node ID, including only
its selected self-loop edges. Edge iteration emits one selector per ascending
selected edge ID with that exact edge and its endpoints. Parallel edges remain
separate seeds.

Neighborhood expansion accepts a subgraph array, node-map keys (one node per seed)
or edge-map keys (the edge endpoints per seed). Map values do not filter keys.
Arrays retain input order; map seeds sort by ID. Validate every source before
installing results. Source and target may alias.

Expansion uses outgoing edges on directed graphs and both directions on
undirected graphs. Each result contains seed nodes and all nodes reachable within
hops, then induces selected edges on that visited set. At hops=0, seed nodes still
receive all selected edges between them. Negative/malformed hops reject. An empty
frontier stops expansion even for a large hop limit. Empty seed arrays return no
results; an explicit empty selector produces one empty result.

```python
builder = AlgorithmBuilder("mask_neighbors", use_ir=False)
mask = builder.sample_nodes(count=2, seed=19)
expanded = builder.neighbors(mask, hops=1)
builder.emit_subgraphs(expanded, induced=False)
samples = parent.sample(builder.build_sampler(optimize=False))
assert len(samples) == 2
assert all(set(s.node_ids) <= {1, 2} and set(s.edge_ids) <= {first} for s in samples)
```

## Emission and induction

`emit_subgraphs` accepts node maps, edge maps or selector arrays. Mode is per_item
(default, with per-item alias) or unified. Per-item map output is in sorted ID
order; array output retains its input order. Unified array emission unions its
memberships. `induced=True` applies consistently to every source and mode:
selected edges with both endpoints in each output node set are included.

With induced=False, node-map selectors have no edges, edge-map selectors preserve
sampled edges, and array selectors preserve their exact edges. With induced=True,
an edge seed can include additional parallel edges/self-loops only when those
edges also belong to the invocation selection. Direct iteration remains exact;
a later emission can deliberately induce it.

```python
builder = AlgorithmBuilder("exact_edge_seeds")
seeds = builder.iterate_edges()
builder.emit_subgraphs(seeds, induced=False)
samples = parent.sample(builder.build_sampler())
assert [(sorted(s.node_ids), sorted(s.edge_ids)) for s in samples] == [([1, 2], [first])]
```

Empty map conventions remain: per_item returns no selectors; unified returns one
empty selector. An empty selector array returns no selectors in either mode.
Supplied mode and induced controls require the declared text/Boolean types.
Malformed controls, inactive IDs, foreign rows/owners and invalid endpoint closure
reject before result installation. Previous output variables survive failure or
cancellation. Standalone sampler validation recognizes subgraph outputs without
issuing a false missing-property-attachment warning.

## Atomic property composition

These selection steps may appear in property-atomic builder algorithms/loops even
though standalone sampler pipelines have a separate execution contract:

```python
builder = AlgorithmBuilder("selectors_and_properties")
seeds = builder.iterate_nodes()
builder.emit_subgraphs(builder.neighbors(seeds), induced=False)
values = builder.init_nodes(default=7)
builder.attach_as("answer", values)
before = graph.current_state_id
parent.apply(builder.build(atomic=True), persist=True)
assert graph.current_state_id == before + 1
assert [graph.get_node_attr(n, "answer") for n in [1, 2]] == [7, 7]
assert graph.get_node_attr(3, "answer") is None
```

## Cost and next boundary

Prepare the selected adjacency/endpoints once per step, then induce from visited
rows rather than scan the whole owner graph for each seed. Iteration allocates
one selector per entity. Per-seed expansion/emission costs scale with visited
membership/incidences and result count; overlapping outputs duplicate membership
storage. Row/ID sorting and content IDs add work. Large hops can still visit the
entire invocation selection. Cancellation covers preparation, traversal and final
installation; allocation/sorting do not promise bounded interruption latency.
No owner/history clone or mutation is introduced. Bounded native release receipts
are not matched speedups, RSS/FFI or production-scale guarantees.

Nested sample.for_each now has a separate checked contract for recursive child
effects, complete child-array flattening and owned per-item outputs: see
[for-each execution](builder-foreach.md). Standalone atomic sampling now shares the checked coordinator. Standalone durable sampler dispatch now shares this coordinator. Wider
frontend/IR migration remains open.

## Standalone atomic sampling

The final selector array is validated and pinned before accepting the batch.
Missing/wrong output, failed children, cancellation or publication errors discard
staged values/IDs and restore prior owned outputs. Readonly/empty work creates no
version. The default non-atomic mode retains its existing mutation behavior.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

pins_graph = Graph()
pins_graph.add_nodes([{"value": 7}, {"value": 8}])
pins_builder = AlgorithmBuilder("atomic pinned sampler")
new_values = pins_builder.init_nodes(default=11)
pins_builder.attach_as("value", new_values)
pins_builder.emit_subgraphs(pins_builder.iterate_nodes(), induced=False)
pins_head = pins_graph.current_state_id
pin_samples = pins_graph.view().sample(pins_builder.build_sampler(atomic=True))
assert pins_graph.current_state_id == pins_head + 1
assert [sample["value"].to_list() for sample in pin_samples] == [[11], [11]]
pins_graph.set_node_attr(0, "value", 99)
pins_graph.remove_node(0)
assert pin_samples[0].node_ids.to_list() == [0]
assert pin_samples[0]["value"].to_list() == [11]
```
