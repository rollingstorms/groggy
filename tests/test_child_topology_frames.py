"""Working child topology uses scoped creation ranges and immutable read pins."""

import pytest

from groggy import DurableGraph, Graph, GraphBatch
from groggy.builder.legacy_compat import BuiltSampler


def step(kind, **params):
    return {"id": kind, "params": params}


def sampler(body, seeds="nodes"):
    return BuiltSampler.from_native_steps(
        "working child topology",
        [
            step("sample.iterate_" + seeds, target="seeds"),
            step(
                "sample.for_each", source="seeds", target="__sample_output__", body=body
            ),
        ],
        atomic=True,
    )


def fixture(directed=False, count=4):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    for _ in range(count):
        batch.add_node(score=0)
    graph.writer().apply_batch(batch)
    if count > 1:
        batch = GraphBatch(effective_at=0)
        batch.remove_node(1)
        graph.writer().apply_batch(batch)
    return graph


def fresh():
    return [
        step("sample.iterate_nodes", target="fresh"),
        step(
            "sample.emit_subgraphs",
            source="fresh",
            target="__sample_output__",
            mode="unified",
            induced=True,
        ),
    ]


def add():
    return step(
        "graph.add_nodes",
        count=1,
        output="created",
        attributes={"score": 7},
        effective_at=10,
    )


def memory_ids(parts):
    return [part.node_ids.to_list() for part in parts]


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("iterations", [0, 1, 2])
@pytest.mark.parametrize("emit", [False, True])
def test_child_creation_loops_exclude_siblings_and_match_durable_recovery(
    tmp_path, directed, iterations, emit
):
    graph = fixture(directed)
    path = tmp_path / "creations.journal"
    store = DurableGraph.create_from_graph(path, graph)
    retained = store.read_view()
    head = store.current_state_id
    body = [step("iter.loop", iterations=iterations, body=[add()])]
    if emit:
        body += fresh()
    operation = sampler(body)
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    expected = [
        sorted(
            [node]
            + (
                list(range(4 + i * iterations, 4 + (i + 1) * iterations))
                if emit
                else []
            )
        )
        for i, node in enumerate([0, 2, 3])
    ]
    assert memory_ids(memory) == expected
    assert [part.node_ids for part in results] == expected
    assert store.current_state_id == head + int(iterations > 0)
    assert store.node_count() == 3 + 3 * iterations
    assert retained.node_ids == [0, 2, 3]
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.read_view_at(9).node_ids == [0, 2, 3]
    assert reopened.read_view_at(10).node_count() == 3 + 3 * iterations
    for part in results:
        assert [part.node_attr(i, "score") for i in part.node_ids] == [
            0 if i < 4 else 7 for i in part.node_ids
        ]
    reopened.close()


@pytest.mark.parametrize("directed", [False, True])
def test_nested_foreach_creations_belong_to_enclosing_frame_but_not_siblings(
    tmp_path, directed
):
    graph = fixture(directed)
    store = DurableGraph.create_from_graph(tmp_path / "nested.journal", graph)
    operation = sampler(
        [
            add(),
            step("sample.iterate_nodes", target="inner"),
            step(
                "sample.for_each",
                source="inner",
                target="inner_result",
                body=[add(), *fresh()],
            ),
            *fresh(),
        ]
    )
    expected = [[0, 4, 5, 6], [2, 7, 8, 9], [3, 10, 11, 12]]
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    assert memory_ids(memory) == expected
    assert [part.node_ids for part in results] == expected
    assert store.node_count() == 12
    store.close()
    assert [part.node_ids for part in results] == expected


@pytest.mark.parametrize("directed", [False, True])
def test_child_can_link_own_provisional_nodes_and_keep_parallel_edges_and_loops(
    tmp_path, directed
):
    graph = fixture(directed, count=1)
    store = DurableGraph.create_from_graph(tmp_path / "edges.journal", graph)
    operation = sampler(
        [
            add(),
            step(
                "graph.add_edges",
                edges=[
                    [0, {"added": 0}],
                    [0, {"added": 0}],
                    [{"added": 0}, {"added": 0}],
                ],
                output="edges",
                attributes={"weight": 3},
                effective_at=20,
            ),
            *fresh(),
        ]
    )
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    assert memory_ids(memory) == [[0, 1]]
    assert [part.node_ids for part in results] == [[0, 1]]
    assert results[0].edge_ids == [0, 1, 2]
    assert [results[0].edge_attr(i, "weight") for i in [0, 1, 2]] == [3, 3, 3]
    store.close()


@pytest.mark.parametrize("directed", [False, True])
def test_sibling_added_references_reject_every_staged_change_and_preserve_ids(
    tmp_path, directed
):
    graph = fixture(directed)
    path = tmp_path / "sibling.journal"
    store = DurableGraph.create_from_graph(path, graph)
    before = path.read_bytes()
    head = store.current_state_id
    operation = sampler(
        [
            add(),
            step(
                "graph.add_edges",
                edges=[[{"added": 0}, {"added": 0}]],
                output="edges",
                effective_at=20,
            ),
            *fresh(),
        ]
    )
    with pytest.raises(RuntimeError, match="endpoint|selected|staged"):
        graph.view().sample(operation)
    with pytest.raises(RuntimeError, match="endpoint|selected|staged"):
        operation.run_durable(store)
    assert path.read_bytes() == before
    assert store.current_state_id == head
    assert sorted(store.node_ids()) == [0, 2, 3]
    assert graph.add_node() == 4
    store.close()


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("emit", [False, True])
def test_own_deletion_refreshes_working_selection_and_preserves_prior_read_views(
    tmp_path, directed, emit
):
    graph = fixture(directed)
    edges = GraphBatch(effective_at=0)
    for a, b in [(0, 2), (0, 2), (2, 2), (2, 3)]:
        edges.add_edge(a, b)
    graph.writer().apply_batch(edges)
    store = DurableGraph.create_from_graph(tmp_path / "deletion.journal", graph)
    retained = store.read_view()
    body = [
        step("core.init_nodes", target="remove", value=1),
        step("graph.remove_nodes", source="remove", effective_at=10),
    ]
    if emit:
        body += fresh()
    operation = sampler(body)
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    assert graph.node_count() == store.node_count() == 0
    assert graph.edge_count() == store.edge_count() == 0
    assert retained.edge_ids == [0, 1, 2, 3]
    assert memory_ids(memory) == ([] if emit else [[0], [2], [3]])
    assert [part.node_ids for part in results] == ([] if emit else [[0], [2], [3]])
    assert retained.node_ids == [0, 2, 3]
    store.close()
    assert retained.node_attr(0, "score") == 0


def test_deleting_a_later_childs_required_input_rejects_the_entire_operation(tmp_path):
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    for _ in range(3):
        batch.add_node()
    batch.add_edge(0, 1)
    batch.add_edge(0, 2)
    graph.writer().apply_batch(batch)
    path = tmp_path / "overlap.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = graph.current_state_id
    before = path.read_bytes()
    operation = sampler(
        [step("graph.remove_nodes", ids=[0], effective_at=10)], seeds="edges"
    )
    with pytest.raises(RuntimeError, match="Required child"):
        graph.view().sample(operation)
    with pytest.raises(RuntimeError, match="Required child"):
        operation.run_durable(store)
    assert graph.current_state_id == head
    assert graph.node_count() == store.node_count() == 3
    assert graph.edge_count() == store.edge_count() == 2
    assert path.read_bytes() == before
    store.close()


@pytest.mark.parametrize("directed", [False, True])
def test_child_endpoint_revisions_can_target_its_own_created_node(tmp_path, directed):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    batch.add_node()
    batch.add_node()
    batch.add_edge(0, 1)
    graph.writer().apply_batch(batch)
    path = tmp_path / "endpoints.journal"
    store = DurableGraph.create_from_graph(path, graph)
    old = store.read_view()
    operation = sampler(
        [
            add(),
            step(
                "graph.set_edge_endpoints",
                revisions=[[0, 0, {"added": 0}]],
                effective_at=20,
            ),
            *fresh(),
        ],
        seeds="edges",
    )
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    assert memory_ids(memory) == [[0, 1, 2]]
    assert results[0].node_ids == [0, 1, 2]
    assert results[0].edge_endpoints(0) == (0, 2)
    assert old.edge_endpoints(0) == (0, 1)
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.read_view_at(19).edge_endpoints(0) == (0, 1)
    assert reopened.read_view_at(20).edge_endpoints(0) == (0, 2)
    reopened.close()


def test_issued_child_captures_remain_readable_after_own_removal_and_owner_close(
    tmp_path,
):
    graph = fixture(count=1)
    store = DurableGraph.create_from_graph(tmp_path / "pins.journal", graph)
    operation = sampler(
        [
            add(),
            step("sample.iterate_nodes", target="__sample_output__"),
            step("graph.remove_nodes", ids=[0], effective_at=20),
        ]
    )
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    assert memory_ids(memory) == [[0], [1]]
    assert [part.node_ids for part in results] == [[0], [1]]
    assert store.read_view().node_ids == [1]
    store.close()
    assert results[0].node_attr(0, "score") == 0
    assert results[1].node_attr(1, "score") == 7


@pytest.mark.parametrize(
    "failure", ["late_output", "late_property", "removed_property_assignment"]
)
def test_child_failures_preserve_graph_journal_and_allocation(tmp_path, failure):
    graph = fixture(count=1)
    path = tmp_path / "failure.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = graph.current_state_id
    before = path.read_bytes()
    if failure == "late_output":
        tail = [step("core.init_nodes", target="__sample_output__", value=1)]
    elif failure == "late_property":
        tail = [step("core.attach_node_attr", source="missing", attr="bad")]
    else:
        tail = [step("graph.remove_nodes", source="created", effective_at=20)]
    operation = sampler([add(), *tail])
    with pytest.raises(RuntimeError):
        graph.view().sample(operation)
    with pytest.raises(RuntimeError):
        operation.run_durable(store)
    assert graph.current_state_id == store.current_state_id == head
    assert graph.node_count() == store.node_count() == 1
    assert path.read_bytes() == before
    assert graph.add_node() == 1
    store.close()


@pytest.mark.parametrize("directed", [False, True])
def test_algorithm_builder_path_reloads_properties_on_new_working_members(
    tmp_path, directed
):
    from groggy import Pipeline
    from groggy.builder import step_pipeline

    graph = fixture(directed)
    store = DurableGraph.create_from_graph(tmp_path / "algorithm.journal", graph)
    operation = step_pipeline(
        "working algorithm frames",
        [
            step("sample.iterate_nodes", target="seeds"),
            step(
                "sample.for_each",
                source="seeds",
                target="out",
                body=[
                    add(),
                    step("core.init_nodes", value=9, target="updated"),
                    step(
                        "core.attach_node_attr",
                        source="updated",
                        attr="score",
                        effective_at=20,
                    ),
                ],
            ),
        ],
        atomic=True,
    )
    graph.apply(operation)
    result = Pipeline([operation]).run_durable(store)
    assert result.node_ids == [0, 2, 3, 4, 5, 6]
    assert all(result.node_attr(i, "score") == 9 for i in result.node_ids)
    assert all(graph.get_node_attr(i, "score") == 9 for i in result.node_ids)
    store.close()


def test_explicit_child_selection_can_adopt_an_ancestor_provisional_node(tmp_path):
    graph = fixture(count=1)
    store = DurableGraph.create_from_graph(tmp_path / "adopted.journal", graph)
    operation = BuiltSampler.from_native_steps(
        "explicit provisional selection",
        [
            add(),
            step(
                "sample.emit_subgraphs",
                source="created",
                target="seeds",
                mode="unified",
                induced=True,
            ),
            step(
                "sample.for_each",
                source="seeds",
                target="__sample_output__",
                body=[
                    step(
                        "graph.add_edges",
                        edges=[[{"added": 0}, {"added": 0}]],
                        output="edge",
                        effective_at=20,
                    ),
                    *fresh(),
                ],
            ),
        ],
        atomic=True,
    )
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    assert memory_ids(memory) == [[1]]
    assert results[0].node_ids == [1]
    assert results[0].edge_endpoints(0) == (1, 1)
    assert store.node_count() == 2
    store.close()


@pytest.mark.parametrize("directed", [False, True])
def test_child_can_rescue_an_original_edge_after_own_endpoint_removal(
    tmp_path, directed
):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    batch.add_node()
    batch.add_node()
    batch.add_edge(0, 1)
    graph.writer().apply_batch(batch)
    path = tmp_path / "rescue.journal"
    store = DurableGraph.create_from_graph(path, graph)
    operation = sampler(
        [
            add(),
            step("graph.remove_nodes", ids=[0], effective_at=20),
            step(
                "graph.set_edge_endpoints",
                revisions=[[0, 1, {"added": 0}]],
                effective_at=15,
            ),
            *fresh(),
        ],
        seeds="edges",
    )
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    assert memory_ids(memory) == [[1, 2]]
    assert results[0].node_ids == [1, 2]
    assert results[0].edge_endpoints(0) == (1, 2)
    assert store.edge_count() == 1
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.read_view_at(14).edge_endpoints(0) == (0, 1)
    assert reopened.read_view_at(15).edge_endpoints(0) == (1, 2)
    assert reopened.read_view_at(20).node_ids == [1, 2]
    reopened.close()


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("nodes", [False, True])
@pytest.mark.parametrize("retain_before_removal", [False, True])
def test_child_provisional_removal_keeps_lifecycle_and_immutable_outputs(
    tmp_path, directed, nodes, retain_before_removal
):
    graph = fixture(directed, count=1)
    path = tmp_path / "transient.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = graph.current_state_id
    creation = (
        step("graph.add_nodes", count=2, output="created", effective_at=10)
        if nodes
        else step(
            "graph.add_edges",
            edges=[[0, 0], [0, 0]],
            output="created",
            effective_at=10,
        )
    )
    removal = step(
        "graph.remove_nodes" if nodes else "graph.remove_edges",
        source="created",
        effective_at=20,
    )
    body = [creation]
    if retain_before_removal:
        body += fresh()
    body += [removal]
    if not retain_before_removal:
        body += fresh()
    operation = sampler(body)
    memory = graph.view().sample(operation)
    results = operation.run_durable(store)
    expected_nodes = [0, 1, 2] if nodes and retain_before_removal else [0]
    expected_edges = [0, 1] if not nodes and retain_before_removal else []
    assert memory_ids(memory) == [expected_nodes]
    assert [part.node_ids for part in results] == [expected_nodes]
    assert memory[0].edge_ids.to_list() == results[0].edge_ids == expected_edges
    assert graph.current_state_id == store.current_state_id == head + 1
    assert graph.node_count() == store.node_count() == 1
    assert graph.edge_count() == store.edge_count() == 0
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.current_state_id == head + 1
    assert reopened.read_view_at(9).node_ids == [0]
    at_creation = reopened.read_view_at(10)
    assert at_creation.node_ids == ([0, 1, 2] if nodes else [0])
    assert at_creation.edge_ids == ([] if nodes else [0, 1])
    assert reopened.read_view_at(20).node_ids == [0]
    assert reopened.read_view_at(20).edge_ids == []
    assert results[0].node_ids == expected_nodes
    assert results[0].edge_ids == expected_edges
    reopened.close()
    # Transient identities are retained, not optimized out or recycled.
    assert graph.add_node() == (3 if nodes else 1)
    if not nodes:
        assert graph.add_edge(0, 0) == 2


@pytest.mark.parametrize("explicit_times", [False, True])
@pytest.mark.parametrize("nodes", [False, True])
def test_root_provisional_removal_uses_the_same_working_selection(
    tmp_path, explicit_times, nodes
):
    graph = fixture(count=1)
    path = tmp_path / "root-transient.journal"
    store = DurableGraph.create_from_graph(path, graph)
    clock = {"effective_at": 10} if explicit_times else {}
    removal_clock = {"effective_at": 20} if explicit_times else {}
    operation = BuiltSampler.from_native_steps(
        "root transient lifecycle",
        [
            (
                step("graph.add_nodes", count=2, output="created", **clock)
                if nodes
                else step(
                    "graph.add_edges", edges=[[0, 0], [0, 0]], output="created", **clock
                )
            ),
            step(
                "graph.remove_nodes" if nodes else "graph.remove_edges",
                source="created",
                **removal_clock,
            ),
            *fresh(),
        ],
        atomic=True,
    )
    assert memory_ids(graph.view().sample(operation)) == [[0]]
    assert [part.node_ids for part in operation.run_durable(store)] == [[0]]
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.read_view().node_ids == [0]
    if explicit_times:
        assert reopened.read_view_at(10).node_ids == ([0, 1, 2] if nodes else [0])
        assert reopened.read_view_at(10).edge_ids == ([] if nodes else [0, 1])
        assert reopened.read_view_at(20).node_ids == [0]
    assert reopened.read_view_at(2**63 - 1).edge_ids == []
    reopened.close()
    assert graph.add_node() == (3 if nodes else 1)


def test_sibling_cannot_remove_an_earlier_childs_provisional_entity(tmp_path):
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    batch.add_node()
    batch.add_node()
    graph.writer().apply_batch(batch)
    path = tmp_path / "sibling-removal.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = graph.current_state_id
    before = path.read_bytes()
    operation = sampler(
        [
            step("graph.add_nodes", count=1, output="created", effective_at=10),
            # The first child owns 2; the second child owns 3, not 2.
            step("graph.remove_nodes", ids=[2], effective_at=20),
        ]
    )
    with pytest.raises(RuntimeError, match="outside"):
        graph.view().sample(operation)
    with pytest.raises(RuntimeError, match="outside"):
        operation.run_durable(store)
    assert graph.current_state_id == store.current_state_id == head
    assert path.read_bytes() == before
    assert graph.node_count() == store.node_count() == 2
    store.close()
    assert graph.add_node() == 2


@pytest.mark.parametrize("failure", ["reversed_time", "duplicate", "new_edge_endpoint"])
def test_invalid_provisional_lifecycles_reject_without_consuming_ids(tmp_path, failure):
    graph = fixture(count=1)
    path = tmp_path / "invalid-transient.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = graph.current_state_id
    before = path.read_bytes()
    body = [step("graph.add_nodes", count=1, output="created", effective_at=10)]
    if failure == "new_edge_endpoint":
        # The core forbids creating an edge to a node removed in this batch.
        body.append(step("graph.add_edges", edges=[[0, {"added": 0}]], effective_at=15))
    body.append(
        step(
            "graph.remove_nodes",
            **({"ids": [1, 1]} if failure == "duplicate" else {"source": "created"}),
            effective_at=5 if failure == "reversed_time" else 20,
        )
    )
    operation = sampler(body)
    with pytest.raises(RuntimeError):
        graph.view().sample(operation)
    with pytest.raises(RuntimeError):
        operation.run_durable(store)
    assert graph.current_state_id == store.current_state_id == head
    assert path.read_bytes() == before
    assert graph.node_count() == store.node_count() == 1
    store.close()
    assert graph.add_node() == 1


def test_provisional_edge_removal_before_birth_rejects_the_entire_operation(tmp_path):
    graph = fixture(count=1)
    path = tmp_path / "reversed-edge.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = graph.current_state_id
    before = path.read_bytes()
    operation = sampler(
        [
            step("graph.add_edges", edges=[[0, 0]], output="created", effective_at=10),
            step("graph.remove_edges", source="created", effective_at=5),
        ]
    )
    with pytest.raises(RuntimeError, match="before creation"):
        graph.view().sample(operation)
    with pytest.raises(RuntimeError, match="before creation"):
        operation.run_durable(store)
    assert graph.current_state_id == store.current_state_id == head
    assert path.read_bytes() == before
    store.close()
    assert graph.add_edge(0, 0) == 0


def test_root_removal_preserves_explicit_cascade_clock_authority(tmp_path):
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    batch.add_node()
    batch.add_node()
    batch.add_edge(0, 1)
    graph.writer().apply_batch(batch)
    path = tmp_path / "cascade-clock.journal"
    store = DurableGraph.create_from_graph(path, graph)
    operation = BuiltSampler.from_native_steps(
        "root cascade clocks",
        [
            step("graph.remove_nodes", ids=[0], effective_at=20),
            # The edge is absent from a fresh pending view, but accepted-root
            # authority still allows overriding its canonical cascade clock.
            step("graph.remove_edges", ids=[0], effective_at=10),
            *fresh(),
        ],
        atomic=True,
    )
    assert memory_ids(graph.view().sample(operation)) == [[1]]
    assert [part.node_ids for part in operation.run_durable(store)] == [[1]]
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.read_view_at(9).edge_ids == [0]
    assert reopened.read_view_at(10).node_ids == [0, 1]
    assert reopened.read_view_at(10).edge_ids == []
    assert reopened.read_view_at(20).node_ids == [1]
    reopened.close()
