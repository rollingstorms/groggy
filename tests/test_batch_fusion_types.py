"""Automatic IR fusion preserves the typed arithmetic it replaces."""

import pytest

from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import step_pipeline
from groggy.builder.ir.batch import compile_loop_to_batch_plan


def step(kind, **params):
    return {"id": kind, "params": params}


def compiled(body):
    plan = compile_loop_to_batch_plan(
        body
        + [
            {"type": "core.mul", "a": "x", "b": "y", "output": "product"},
            {"type": "core.add", "a": "product", "b": "z", "output": "sum"},
            {"type": "alias", "source": "sum", "target": "answer"},
        ]
    )
    assert plan is not None
    return plan


def program(plan, prefix=(), suffix=()):
    return Pipeline(
        [
            step_pipeline(
                "typed fusion",
                list(prefix)
                + [
                    step("iter.loop", body=[], batch_plan=plan, iterations=2),
                ]
                + list(suffix)
                + [
                    step(
                        "core.attach_node_attr",
                        source="answer",
                        attr="answer",
                        effective_at=20,
                    ),
                ],
                atomic=True,
            )
        ]
    )


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("value", [9007199254740993, -9007199254740993, 2**63 - 1])
@pytest.mark.parametrize("prior_kind", [None, "init_scalar", "init_nodes"])
def test_compiled_imported_integer_madd_stays_exact_through_recovery(
    tmp_path, durable, value, prior_kind
):
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    batch.add_node(x=value, y=1, z=0)
    graph.writer().apply_batch(batch)
    body = [
        {"type": "load_attr", "attr": key, "output": key} for key in ("x", "y", "z")
    ]
    if prior_kind:
        body.insert(
            0, {"type": prior_kind, "value": 1.0, "default": 1.0, "output": "x"}
        )
    plan = compiled(body)
    assert not any(i["type"].startswith("fused_") for i in plan["instructions"])
    retained = graph.read_view()
    pipeline = program(plan)
    if durable:
        path = tmp_path / "integer.journal"
        store = DurableGraph.create_from_graph(path, graph)
        result = pipeline.run_durable(store)
        actual = result.node_attr(0, "answer")
        store.close()
        reopened = DurableGraph.open(path)
        assert reopened.read_view_at(19).node_attr(0, "answer") is None
        recovered = reopened.read_view_at(20).node_attr(0, "answer")
        assert type(recovered) is int and recovered == value
        reopened.close()
    else:
        pipeline.run(graph.view(), persist=True, atomic=True)
        actual = graph.get_node_attr(0, "answer")
    assert type(actual) is int and actual == value
    assert retained.node_attr(0, "answer") is None


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize(
    "domains,expected_fusion",
    [
        (("nodes", "nodes", "scalar"), None),
        (("scalar", "nodes", "nodes"), "fused_axpy"),
        (("nodes", "scalar", "nodes"), "fused_axpy"),
        (("nodes", "nodes", "nodes"), "fused_madd"),
    ],
)
def test_compiled_float_madd_uses_only_shape_compatible_fusion(
    tmp_path, durable, domains, expected_fusion
):
    plan = compiled(
        [
            {"type": "init_" + domain, "value": value, "default": value, "output": key}
            for key, domain, value in zip(("x", "y", "z"), domains, (2.0, 3.0, 4.0))
        ]
    )
    fused = [i["type"] for i in plan["instructions"] if i["type"].startswith("fused_")]
    assert fused == ([expected_fusion] if expected_fusion else [])
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    batch.add_node()
    batch.add_node()
    graph.writer().apply_batch(batch)
    pipeline = program(plan)
    if durable:
        store = DurableGraph.create_from_graph(tmp_path / "float.journal", graph)
        result = pipeline.run_durable(store)
        assert [result.node_attr(i, "answer") for i in (0, 1)] == [10.0, 10.0]
        store.close()
    else:
        pipeline.run(graph.view(), persist=True, atomic=True)
        assert [graph.get_node_attr(i, "answer") for i in (0, 1)] == [10.0, 10.0]


@pytest.mark.parametrize("durable", [False, True])
def test_late_zero_division_preserves_the_complete_compiled_atomic_prefix(
    tmp_path, durable
):
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    batch.add_node(x=9007199254740993, y=1, z=0)
    graph.writer().apply_batch(batch)
    before = graph.current_state_id
    plan = compiled(
        [{"type": "load_attr", "attr": key, "output": key} for key in ("x", "y", "z")]
    )
    pipeline = program(
        plan,
        [
            step("core.init_nodes", target="marker", value=1),
            step("core.attach_node_attr", source="marker", attr="marker"),
        ],
        [
            step("core.init_scalar", target="zero", value=0),
            step("core.div", left="answer", right="zero", target="answer"),
        ],
    )
    if durable:
        path = tmp_path / "overflow.journal"
        store = DurableGraph.create_from_graph(path, graph)
        original = path.read_bytes()
        head = store.current_state_id
        with pytest.raises(RuntimeError, match="division by zero"):
            pipeline.run_durable(store)
        assert path.read_bytes() == original
        assert store.current_state_id == head
        assert store.read_view().node_attr(0, "marker") is None
        store.close()
    else:
        with pytest.raises(RuntimeError, match="division by zero"):
            pipeline.run(graph.view(), persist=True, atomic=True)
        assert graph.current_state_id == before
        assert graph.get_node_attr(0, "marker") is None
    assert graph.get_node_attr(0, "answer") is None


@pytest.mark.parametrize("durable", [False, True])
def test_compiled_fusion_preserves_products_read_by_later_in_place_updates(
    tmp_path, durable
):
    body = [
        {"type": "init_nodes", "default": value, "output": key}
        for key, value in [("x", 2.0), ("y", 3.0), ("z", 4.0), ("held", 0.0)]
    ] + [
        {"type": "core.mul", "a": "x", "b": "y", "output": "product"},
        {"type": "core.add", "a": "product", "b": "z", "output": "sum"},
        {"type": "core.update_in_place", "source": "product", "target": "held"},
        {"type": "alias", "source": "sum", "target": "answer"},
        {"type": "alias", "source": "held", "target": "updated"},
    ]
    plan = compile_loop_to_batch_plan(body)
    assert plan is not None
    assert not any(i["type"].startswith("fused_") for i in plan["instructions"])
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    batch.add_node()
    graph.writer().apply_batch(batch)
    pipeline = program(
        plan,
        suffix=[step("core.attach_node_attr", source="updated", attr="updated")],
    )
    if durable:
        store = DurableGraph.create_from_graph(tmp_path / "in-place.journal", graph)
        result = pipeline.run_durable(store)
        assert result.node_attr(0, "answer") == 10.0
        assert result.node_attr(0, "updated") == 6.0
        store.close()
    else:
        pipeline.run(graph.view(), atomic=True)
        assert graph.get_node_attr(0, "answer") == 10.0
        assert graph.get_node_attr(0, "updated") == 6.0
