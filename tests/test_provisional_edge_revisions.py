"""Retain edge birth separately from its same-operation endpoint revision."""

import pytest

from groggy import DurableGraph, Graph, GraphBatch
from groggy.builder.legacy_compat import BuiltSampler


def step(kind, **params):
    return {"id": kind, "params": params}


def capture():
    return [
        step("sample.iterate_nodes", target="members"),
        step(
            "sample.emit_subgraphs",
            source="members",
            target="__sample_output__",
            mode="unified",
            induced=True,
        ),
    ]


def operation(body, child):
    if child:
        body = [
            step("sample.iterate_nodes", target="nodes"),
            step(
                "sample.emit_subgraphs",
                source="nodes",
                target="groups",
                mode="unified",
                induced=True,
            ),
            step(
                "sample.for_each",
                source="groups",
                target="__sample_output__",
                body=body,
            ),
        ]
    return BuiltSampler.from_native_steps(
        "provisional edge revision", body, atomic=True
    )


def fixture(directed):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    for _ in range(4):
        batch.add_node()
    for u, v in [(0, 2), (0, 2), (2, 2)]:
        batch.add_edge(u, v)
    graph.writer().apply_batch(batch)
    batch = GraphBatch(effective_at=0)
    batch.remove_node(1)
    batch.remove_edge(1)
    graph.writer().apply_batch(batch)
    return graph


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("child", [False, True])
@pytest.mark.parametrize("retain_birth_capture", [False, True])
@pytest.mark.parametrize("same_time", [False, True])
def test_new_edge_revisions_preserve_birth_captures_clocks_identity_and_recovery(
    tmp_path, directed, child, retain_birth_capture, same_time
):
    graph = fixture(directed)
    path = tmp_path / "edge-revision.journal"
    store = DurableGraph.create_from_graph(path, graph)
    initial = store.read_view()
    head = graph.current_state_id
    body = [
        step("graph.add_nodes", count=1, output="new_node", effective_at=5),
        step(
            "graph.add_edges",
            edges=[[0, 0], [0, 0]],
            output="new_edges",
            attributes={"weight": 1.0000000001},
            effective_at=10,
        ),
    ]
    if retain_birth_capture:
        body += capture()
    body += [
        step(
            "graph.set_edge_endpoints",
            revisions=[[3, {"added": 0}, 2]],
            effective_at=10 if same_time else 20,
        )
    ]
    if not retain_birth_capture:
        body += capture()
    program = operation(body, child)
    memory = graph.view().sample(program)
    durable = program.run_durable(store)
    expected = (0, 0) if retain_birth_capture else (4, 2)
    assert len(memory) == len(durable) == 1
    assert memory[0].edge_endpoints(3) == durable[0].edge_endpoints(3) == expected
    assert memory[0].edge_endpoints(4) == durable[0].edge_endpoints(4) == (0, 0)
    assert (
        memory[0].pin_view().edge_attr(3, "weight")
        == durable[0].edge_attr(3, "weight")
        == 1.0000000001
    )
    assert initial.edge_ids == [0, 2]
    assert graph.current_state_id == store.current_state_id == head + 1
    assert graph.edge_endpoints(3) == store.read_view().edge_endpoints(3) == (4, 2)
    graph.check_integrity()
    archive = tmp_path / "archive"
    graph.save_archive(archive)
    copy = Graph.load_archive(archive)
    copy.check_integrity()
    assert copy.read_view_at(10).edge_endpoints(3) == ((4, 2) if same_time else (0, 0))
    store.checkpoint_storage(expected_state=head + 1)
    store.compact_storage(expected_state=head + 1, reclaim_unreferenced=True)
    store.purge_unreferenced(expected_state=head + 1)
    store.check_integrity()
    store.verify_storage()
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.current_state_id == head + 1
    assert reopened.read_view_at(9).edge_ids == [0, 2]
    assert reopened.read_view_at(10).edge_endpoints(3) == (
        (4, 2) if same_time else (0, 0)
    )
    assert reopened.read_view_at(20).edge_endpoints(3) == (4, 2)
    assert reopened.read_view_at(20).edge_endpoints(4) == (0, 0)
    assert durable[0].edge_endpoints(3) == expected
    reopened.close()


@pytest.mark.parametrize(
    "failure", ["early", "duplicate", "removed", "foreign", "late_output"]
)
def test_invalid_provisional_revisions_leave_owner_journal_outputs_and_ids_unchanged(
    tmp_path, failure
):
    graph = fixture(False)
    path = tmp_path / "rejected.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = graph.current_state_id
    original = path.read_bytes()
    revisions = [[3, 0, 2]]
    if failure == "duplicate":
        revisions += [[3, 2, 0]]
    if failure == "foreign":
        revisions[0][0] = 4
    body = [
        step("graph.add_edges", edges=[[0, 0]], output="created", effective_at=10),
        step(
            "graph.set_edge_endpoints",
            revisions=revisions,
            effective_at=5 if failure == "early" else 20,
        ),
    ]
    if failure == "removed":
        body.append(step("graph.remove_edges", source="created", effective_at=30))
    if failure == "late_output":
        body.append(step("core.init_nodes", target="__sample_output__", value=1))
    program = operation(body, True)
    with pytest.raises(RuntimeError):
        graph.view().sample(program)
    with pytest.raises(RuntimeError):
        program.run_durable(store)
    assert graph.current_state_id == store.current_state_id == head
    assert path.read_bytes() == original
    assert graph.edge_count() == store.edge_count() == 2
    assert graph.add_edge(0, 0) == 3
    store.close()


def test_sibling_cannot_revise_a_previous_childs_provisional_edge(tmp_path):
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    for _ in range(3):
        batch.add_node()
    batch.add_edge(0, 1)
    batch.add_edge(0, 2)
    graph.writer().apply_batch(batch)
    path = tmp_path / "siblings.journal"
    store = DurableGraph.create_from_graph(path, graph)
    original = path.read_bytes()
    body = [
        step("graph.add_edges", edges=[[0, 0]], output="created", effective_at=10),
        step("graph.set_edge_endpoints", revisions=[[2, 0, 0]], effective_at=20),
    ]
    # Both edge children contain node 0; only child zero owns newly added edge 2.
    program = BuiltSampler.from_native_steps(
        "sibling isolation",
        [
            step("sample.iterate_edges", target="seeds"),
            step(
                "sample.for_each", source="seeds", target="__sample_output__", body=body
            ),
        ],
        atomic=True,
    )
    head = graph.current_state_id
    with pytest.raises(RuntimeError):
        graph.view().sample(program)
    with pytest.raises(RuntimeError):
        program.run_durable(store)
    assert graph.current_state_id == store.current_state_id == head
    assert path.read_bytes() == original
    assert graph.add_edge(0, 0) == 2
    store.close()
