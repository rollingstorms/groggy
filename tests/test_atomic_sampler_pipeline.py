"""Standalone sampler atomic mode reuses the existing builder coordinator."""

import json

import pytest

from groggy import AttrValue, Graph, GraphBatch
from groggy.algorithms.base import AlgorithmHandle
from groggy.builder import AlgorithmBuilder
from groggy.builder.legacy_compat import BuiltSampler


def step(kind, **params):
    return {"id": kind, "params": params}


class Sampler(AlgorithmHandle):
    def __init__(self, steps, atomic=True):
        self.steps = steps
        self.atomic = atomic

    @property
    def id(self):
        return "builder.sample_pipeline"

    def to_spec(self):
        return {
            "id": self.id,
            "params": {
                "steps": AttrValue(
                    json.dumps({"atomic": self.atomic, "steps": self.steps})
                )
            },
        }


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


def child_body(iterations):
    return [
        step("iter.loop", iterations=iterations, body=increment()),
        step("sample.iterate_nodes", target="fresh"),
        step(
            "sample.emit_subgraphs",
            source="fresh",
            target="__sample_output__",
            mode="unified",
            induced=True,
        ),
    ]


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("iterations", [1, 2])
@pytest.mark.parametrize("reemit", [False, True])
def test_standalone_atomic_foreach_publishes_once_and_retains_each_child_pin(
    tmp_path, directed, iterations, reemit
):
    graph = fixture(directed)
    head = graph.current_state_id
    sampler = Sampler(
        [
            step("sample.iterate_edges", target="seeds"),
            step(
                "sample.for_each",
                source="seeds",
                target="mapped" if reemit else "__sample_output__",
                body=child_body(iterations),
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
    samples = graph.view().sample(sampler)
    assert graph.current_state_id == head + 1
    assert [graph.get_node_attr(n, "score") for n in range(4)] == [
        iterations,
        2 * iterations,
        2 * iterations,
        iterations,
    ]
    assert [s.node_ids.to_list() for s in samples] == [[0, 1], [1, 2], [2, 3]]
    expected_samples = (
        [
            [iterations, 2 * iterations],
            [2 * iterations, 2 * iterations],
            [2 * iterations, iterations],
        ]
        if reemit
        else [
            [iterations, iterations],
            [2 * iterations, iterations],
            [2 * iterations, iterations],
        ]
    )
    assert [s["score"].to_list() for s in samples] == expected_samples
    path = tmp_path / "sampler.gga"
    graph.save_archive(path)
    restored = Graph.load_archive(path)
    assert restored.current_state_id == head + 1
    assert restored.read_view_at(19).node_attr(1, "score") == 0
    assert restored.read_view_at(20).node_attr(1, "score") == 2 * iterations
    graph.set_node_attr(0, "score", 99)
    assert samples[0]["score"].to_list() == expected_samples[0]


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_public_build_sampler_flag_uses_shared_atomic_execution(use_ir, optimize):
    graph = fixture()
    head = graph.current_state_id
    builder = AlgorithmBuilder("atomic sampler", use_ir=use_ir)
    values = builder.init_nodes(default=7)
    builder.attach_as("score", values)
    builder.emit_subgraphs(builder.iterate_nodes(), induced=False)
    sampler = builder.build_sampler(atomic=True, optimize=optimize)
    assert json.loads(sampler.to_spec()["params"]["steps"].value)["atomic"]
    samples = graph.view().sample(sampler)
    assert graph.current_state_id == head + 1
    assert [s["score"].to_list() for s in samples] == [[7]] * 4
    assert [graph.get_node_attr(n, "score") for n in range(4)] == [7] * 4


def test_inherited_native_step_factory_preserves_atomic_flag():
    graph = fixture()
    builder = AlgorithmBuilder("source", use_ir=False)
    builder.emit_subgraphs(builder.iterate_nodes(), induced=False)
    sampler = BuiltSampler.from_native_steps(
        "copied",
        [step("sample.iterate_nodes", target="__sample_output__")],
        atomic=True,
    )
    before = graph.current_state_id
    assert len(graph.view().sample(sampler)) == 4
    assert graph.current_state_id == before


@pytest.mark.parametrize(
    "bad_suffix",
    [
        [],
        [step("core.init_nodes", target="__sample_output__", value=1)],
        [step("sample.neighbors", source="missing", target="bad", hops=1)],
        [
            step("sample.iterate_nodes", target="seeds"),
            step(
                "sample.for_each",
                source="seeds",
                target="bad",
                body=[step("core.sqrt", source="missing", target="wrong")],
            ),
        ],
    ],
)
def test_atomic_sampler_missing_bad_output_or_late_body_error_rolls_back_ids_and_values(
    bad_suffix,
):
    graph = fixture()
    head = graph.current_state_id
    prior = graph.read_view()
    sampler = Sampler(
        [
            step("graph.add_nodes", count=1, output="new"),
            step("core.init_nodes", target="values", value=99),
            step("core.attach_node_attr", source="values", attr="score"),
            *bad_suffix,
        ]
    )
    with pytest.raises(RuntimeError):
        graph.view().sample(sampler)
    assert graph.current_state_id == head
    assert graph.node_count() == 4
    assert [graph.get_node_attr(n, "score") for n in range(4)] == [0] * 4
    assert prior.node_attr(0, "score") == 0
    assert graph.add_node() == 4


@pytest.mark.parametrize("directed", [False, True])
def test_atomic_sampler_root_creation_and_edges_use_whole_batch_positions(directed):
    graph = fixture(directed)
    head = graph.current_state_id
    samples = graph.view().sample(
        Sampler(
            [
                step(
                    "graph.add_nodes",
                    count=2,
                    output="new",
                    attributes={"score": 7},
                    effective_at=10,
                ),
                step(
                    "graph.add_edges",
                    edges=[[3, {"added": 0}], [{"added": 0}, {"added": 1}]],
                    output="edges",
                    effective_at=10,
                ),
                step("sample.iterate_edges", target="seeds"),
                step(
                    "sample.emit_subgraphs",
                    source="seeds",
                    target="__sample_output__",
                    mode="per_item",
                    induced=False,
                ),
            ]
        )
    )
    assert graph.current_state_id == head + 1
    assert len(samples) == 5
    assert samples[-1].node_ids.to_list() == [4, 5]
    assert samples[-1]["score"].to_list() == [7, 7]
    assert graph.edge_endpoints(4) == (4, 5)


def test_atomic_sampler_readonly_and_empty_outputs_do_not_publish():
    graph = fixture()
    head = graph.current_state_id
    assert (
        len(
            graph.view().sample(
                Sampler([step("sample.iterate_nodes", target="__sample_output__")])
            )
        )
        == 4
    )
    assert graph.current_state_id == head
    empty = Sampler(
        [
            step("core.sample_nodes", count=0, target="mask"),
            step(
                "sample.emit_subgraphs",
                source="mask",
                target="__sample_output__",
                mode="per_item",
                induced=False,
            ),
        ]
    )
    assert len(graph.view().sample(empty)) == 0
    assert graph.current_state_id == head


def test_stale_sampler_source_rejects_before_prefix():
    graph = fixture()
    source = graph.view()
    graph.set_node_attr(0, "score", 8)
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError)):
        source.sample(
            Sampler(
                [
                    step("graph.add_nodes", count=1, output="new"),
                    step("sample.iterate_nodes", target="__sample_output__"),
                ]
            )
        )
    assert graph.current_state_id == head and graph.node_count() == 4
