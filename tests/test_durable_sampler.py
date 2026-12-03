"""Standalone samplers share detached durable execution and retain capture pins."""

import sys
import threading

import pytest

from groggy import DurableGraph, Graph, GraphBatch
from groggy.builder import AlgorithmBuilder
from groggy.builder.legacy_compat import BuiltSampler


def step(kind, **params):
    return {"id": kind, "params": params}


def sampler(steps, atomic=True):
    return BuiltSampler.from_native_steps("durable samples", steps, atomic=atomic)


def fixture(directed=True):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    nodes = [batch.add_node(score=0) for _ in range(4)]
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        batch.add_edge(nodes[a], nodes[b])
    graph.writer().apply_batch(batch)
    return graph


def increment():
    return [
        step("core.load_node_attr", attr="score", default=0, target="old"),
        step("core.init_scalar", value=1, target="one"),
        step("core.add", left="old", right="one", target="next"),
        step("core.attach_node_attr", source="next", attr="score", effective_at=20),
    ]


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("iterations", [1, 2])
@pytest.mark.parametrize("reemit", [False, True])
def test_durable_foreach_matches_memory_and_retains_per_child_captures(
    tmp_path, directed, iterations, reemit
):
    graph = fixture(directed)
    path = tmp_path / "graph"
    store = DurableGraph.create_from_graph(path, graph)
    head = store.current_state_id
    p = sampler(
        [
            step("sample.iterate_edges", target="seeds"),
            step(
                "sample.for_each",
                source="seeds",
                target="mapped" if reemit else "__sample_output__",
                body=[
                    step("iter.loop", iterations=iterations, body=increment()),
                    step("sample.iterate_nodes", target="fresh"),
                    step(
                        "sample.emit_subgraphs",
                        source="fresh",
                        target="__sample_output__",
                        mode="unified",
                        induced=True,
                    ),
                ],
            ),
            *(
                [
                    step(
                        "sample.emit_subgraphs",
                        source="mapped",
                        target="__sample_output__",
                        mode="per_item",
                        induced=False,
                    )
                ]
                if reemit
                else []
            ),
        ]
    )
    memory = graph.view().sample(p)
    samples, profile = p.run_durable(store, return_profile=True)
    assert profile["atomic"] and profile["persist_results"]
    assert [s.node_ids for s in samples] == [s.node_ids.to_list() for s in memory]
    expected = [s["score"].to_list() for s in memory]
    assert [[s.node_attr(n, "score") for n in s.node_ids] for s in samples] == expected
    assert store.current_state_id == head + 1
    assert [store.read_view().node_attr(n, "score") for n in range(4)] == [
        iterations,
        2 * iterations,
        2 * iterations,
        iterations,
    ]
    backup = tmp_path / "backup"
    store.backup(backup)
    store.close()
    for journal in [path, backup]:
        reopened = DurableGraph.open(journal)
        assert reopened.current_state_id == head + 1
        assert reopened.read_view_at(19).node_attr(1, "score") == 0
        assert reopened.read_view_at(20).node_attr(1, "score") == 2 * iterations
        reopened.close()
    assert [[s.node_attr(n, "score") for n in s.node_ids] for s in samples] == expected
    assert all(s.write_state_id is None for s in samples)


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_public_sampler_builder_supports_selected_durable_graphs(
    tmp_path, use_ir, optimize
):
    store = DurableGraph.create_from_graph(tmp_path / "graph", fixture())
    b = AlgorithmBuilder("sampler", use_ir=use_ir)
    b.attach_as("score", b.init_nodes(default=7))
    b.emit_subgraphs(b.iterate_nodes(), induced=False)
    p = b.build_sampler(atomic=True, optimize=optimize)
    selected = store.read_view().select_nodes([1, 3])
    samples = p.run_durable(store, selected)
    assert [s.node_ids for s in samples] == [[1], [3]]
    assert [store.read_view().node_attr(n, "score") for n in range(4)] == [0, 7, 0, 7]
    assert [s.node_attr(s.node_ids[0], "score") for s in samples] == [7, 7]
    with pytest.raises(RuntimeError, match="[Ss]tale"):
        p.run_durable(store, selected)
    with pytest.raises(RuntimeError, match="different graph"):
        p.run_durable(store, fixture().read_view())
    store.close()
    with pytest.raises(ValueError, match="closed"):
        p.run_durable(store)


@pytest.mark.parametrize(
    "suffix",
    [
        [],
        [step("core.init_nodes", target="__sample_output__", value=1)],
        [step("sample.neighbors", source="missing", target="bad", hops=1)],
        [
            step("sample.iterate_nodes", target="seeds"),
            step(
                "sample.for_each",
                source="seeds",
                target="__sample_output__",
                body=[step("core.sqrt", source="missing", target="bad")],
            ),
        ],
    ],
)
def test_late_sampler_errors_leave_journal_ids_and_properties_unchanged(
    tmp_path, suffix
):
    path = tmp_path / "graph"
    store = DurableGraph.create_from_graph(path, fixture())
    before = path.read_bytes()
    head = store.current_state_id
    prefix = [step("graph.add_nodes", count=1, output="new"), *increment()]
    with pytest.raises(RuntimeError):
        sampler(prefix + suffix).run_durable(store)
    assert path.read_bytes() == before
    assert store.current_state_id == head
    assert store.read_view().node_ids == [0, 1, 2, 3]
    assert [store.read_view().node_attr(n, "score") for n in range(4)] == [0] * 4
    samples = sampler(
        [
            step("graph.add_nodes", count=1, output="new"),
            step("sample.iterate_nodes", target="__sample_output__"),
        ]
    ).run_durable(store)
    assert samples[-1].node_ids == [4]


def test_root_topology_effective_times_schema_rejection_and_immutable_outputs(tmp_path):
    path = tmp_path / "graph"
    store = DurableGraph.create_from_graph(path, fixture())
    p = sampler(
        [
            step(
                "graph.add_nodes",
                count=2,
                output="new",
                attributes={"labels": ["Entity"], "value": 1.0000000000000002},
                effective_at=10,
            ),
            step(
                "graph.add_edges",
                edges=[[3, {"added": 0}], [{"added": 0}, {"added": 1}]],
                output="edges",
                effective_at=10,
            ),
            step("sample.iterate_edges", target="__sample_output__"),
        ]
    )
    before = path.read_bytes()
    with pytest.raises(RuntimeError):
        p.run_durable(
            store, schema={"node_labels": {"Entity": {"value": {"type": "text"}}}}
        )
    assert path.read_bytes() == before
    samples = p.run_durable(store)
    assert samples[-1].node_ids == [4, 5]
    assert samples[-1].edge_ids == [4]
    assert samples[-1].node_attr(4, "value") == 1.0000000000000002
    assert store.read_view_at(9).node_ids == [0, 1, 2, 3]
    assert store.read_view_at(10).edge_ids == [0, 1, 2, 3, 4]
    store.close()
    assert samples[-1].edge_endpoints(4) == (4, 5)


def test_readonly_empty_and_nonatomic_sampler_contract(tmp_path):
    path = tmp_path / "graph"
    store = DurableGraph.create_from_graph(path, fixture())
    before = path.read_bytes()
    p = sampler([step("sample.iterate_nodes", target="__sample_output__")])
    assert len(p.run_durable(store)) == 4
    assert p.run_durable(store, store.read_view().select_nodes([])) == []
    assert path.read_bytes() == before
    p = sampler(
        [step("sample.iterate_nodes", target="__sample_output__")], atomic=False
    )
    with pytest.raises(RuntimeError, match="atomic=True"):
        p.run_durable(store)
    assert path.read_bytes() == before


def test_sampler_native_execution_releases_gil(tmp_path):
    store = DurableGraph.create(tmp_path / "graph")
    p = sampler(
        [
            step("graph.add_nodes", count=40_000, output="new"),
            step("core.init_nodes", value=1, target="all"),
            step(
                "sample.emit_subgraphs",
                source="all",
                target="__sample_output__",
                mode="unified",
                induced=True,
            ),
        ]
    )
    ready, begin, progress, done = (threading.Event() for _ in range(4))

    def peer():
        ready.set()
        begin.wait()
        progress.set()
        done.wait()

    worker = threading.Thread(target=peer)
    worker.start()
    interval = sys.getswitchinterval()
    try:
        assert ready.wait(timeout=5)
        sys.setswitchinterval(10.0)
        begin.set()
        samples = p.run_durable(store)
        progressed = progress.is_set()
    finally:
        sys.setswitchinterval(interval)
        begin.set()
        done.set()
        worker.join(timeout=5)
    assert progressed, "Python peer did not progress during native sampler work"
    assert not worker.is_alive()
    assert len(samples) == 1 and len(samples[0].node_ids) == 40_000


def test_standalone_sampler_can_capture_accepted_temporal_history(tmp_path):
    graph = fixture()
    first = graph.current_state_id
    graph.writer().set_node_attr(0, "score", 5, effective_at=0)
    store = DurableGraph.create_from_graph(tmp_path / "graph", graph)
    head = store.current_state_id
    p = sampler(
        [
            step(
                "temporal.window_aggregate",
                attr="score",
                function="last",
                start=first,
                end=head,
                output="history",
            ),
            step(
                "core.attach_node_attr",
                source="history",
                attr="historical",
                effective_at=20,
            ),
            step("sample.iterate_nodes", target="__sample_output__"),
        ]
    )
    samples = p.run_durable(store)
    assert [s.node_attr(s.node_ids[0], "historical") for s in samples] == [5, 0, 0, 0]
    assert store.current_state_id == head + 1
