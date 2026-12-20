"""Supplied native programs retain real convergence, register state and atomicity."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import step_pipeline


def step(kind, **params):
    return {"id": kind, "params": params}


def program(edges=False, limit=20, tolerance=0.5):
    instructions = [
        {"type": "load_value", "dst": 0, "var_name": "values"},
        {"type": "load_scalar", "dst": 1, "value": 0.5},
        {"type": "mul", "dst": 0, "lhs": 0, "rhs": 1},
        {"type": "store_value", "src": 0, "var_name": "values"},
        {"type": "load_value", "dst": 2, "var_name": "count"},
        {"type": "load_scalar", "dst": 3, "value": 1.0},
        {"type": "add", "dst": 2, "lhs": 2, "rhs": 3},
        {"type": "store_value", "src": 2, "var_name": "count"},
    ]
    return [
        step(
            "core.init_edges" if edges else "core.init_nodes",
            target="values",
            value=8.0,
        ),
        step("core.init_nodes", target="count", value=0),
        step(
            "iter.loop",
            iterations=limit,
            watched="values",
            tolerance=tolerance,
            # This body is intentionally different: the explicit program wins.
            body=[step("core.init_nodes", target="values", value=999.0)],
            batch_plan={
                "slot_count": 4,
                "instructions": instructions,
                "carried_slots": [],
            },
        ),
        step(
            "core.attach_edge_attr" if edges else "core.attach_node_attr",
            source="values",
            attr="value",
        ),
        step("core.attach_node_attr", source="count", attr="iterations"),
    ]


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("edges", [False, True])
@pytest.mark.parametrize(
    "limit,tolerance,expected,count", [(20, 0.5, 0.5, 4), (2, 0.0, 2.0, 2)]
)
def test_explicit_plan_stops_at_criterion_or_limit_and_recovers(
    durable, edges, limit, tolerance, expected, count, tmp_path
):
    graph = Graph()
    graph.add_nodes(4)
    graph.add_edges([(0, 2), (0, 2), (2, 2)])
    graph.remove_node(1)
    head = graph.current_state_id
    original = graph.read_view()
    algorithm = step_pipeline(
        "register convergence", program(edges, limit, tolerance), atomic=True
    )
    if durable:
        path = tmp_path / "convergence.ggj"
        with DurableGraph.create_from_graph(path, graph) as owner:
            Pipeline([algorithm]).run_durable(owner)
            assert owner.current_state_id == head + 1
        with DurableGraph.open(path) as owner:
            view = owner.read_view()
    else:
        graph.apply(algorithm, persist=True)
        assert graph.current_state_id == head + 1
        view = graph.read_view()
    for node in (0, 2, 3):
        assert view.node_attr(node, "iterations") == count
        assert original.node_attr(node, "iterations") is None
    values = (
        [view.edge_attr(i, "value") for i in (0, 1, 2)]
        if edges
        else [view.node_attr(i, "value") for i in (0, 2, 3)]
    )
    assert values == [expected] * 3


@pytest.mark.parametrize("failure", ["missing", "invalid_initial", "changed_kind"])
@pytest.mark.parametrize("durable", [False, True])
def test_explicit_plan_criterion_failures_discard_atomic_prefix(
    failure, durable, tmp_path
):
    graph = Graph()
    graph.add_node()
    head = graph.current_state_id
    stages = program()
    if failure == "missing":
        stages[2]["params"]["watched"] = "missing"
    elif failure == "invalid_initial":
        stages[0]["params"]["value"] = True
    else:
        stages[2]["params"]["batch_plan"]["instructions"] = [
            {"type": "load_scalar", "dst": 0, "value": 1.0},
            {"type": "store_value", "src": 0, "var_name": "values"},
        ]
    stages.insert(2, step("core.attach_node_attr", source="count", attr="prefix"))
    algorithm = step_pipeline("invalid criterion", stages, atomic=True)
    expected = "not found|finite integer/float|kind changed"
    if durable:
        path = tmp_path / "invalid.ggj"
        with DurableGraph.create_from_graph(path, graph) as owner:
            before = path.read_bytes()
            with pytest.raises((RuntimeError, ValueError), match=expected):
                Pipeline([algorithm]).run_durable(owner)
            assert owner.current_state_id == head
            assert path.read_bytes() == before
            assert owner.get_node_attr(0, "prefix") is None
    else:
        with pytest.raises((RuntimeError, ValueError), match=expected):
            graph.apply(algorithm)
        assert graph.current_state_id == head
        assert graph.get_node_attr(0, "prefix") is None


def test_explicit_plan_transient_outputs_do_not_publish():
    graph = Graph()
    graph.add_nodes(2)
    head = graph.current_state_id
    _, profile = graph.apply(
        step_pipeline("transient registers", program(), atomic=True),
        persist=False,
        return_profile=True,
    )
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "value") is None
    assert profile["outputs"]["node_attributes.value"] == [(0, 0.5), (1, 0.5)]
    assert profile["outputs"]["node_attributes.iterations"] == [(0, 4.0), (1, 4.0)]


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("initial", [9007199254740993, 9223372036854775807])
def test_register_criterion_keeps_integer_changes_exact(initial, durable, tmp_path):
    graph = Graph()
    graph.add_node()
    stages = program(limit=2, tolerance=0.5)
    stages[0]["params"]["value"] = initial
    instructions = stages[2]["params"]["batch_plan"]["instructions"]
    instructions[1] = {"type": "load_value", "dst": 1, "var_name": "one"}
    instructions[2]["type"] = "sub"
    stages.insert(0, step("core.init_scalar", target="one", value=1))
    algorithm = step_pipeline("exact register criterion", stages, atomic=True)
    if durable:
        with DurableGraph.create_from_graph(tmp_path / "integer.ggj", graph) as owner:
            result = Pipeline([algorithm]).run_durable(owner)
            assert result.node_attr(0, "value") == initial - 2
            assert result.node_attr(0, "iterations") == 2
    else:
        graph.apply(algorithm)
        assert graph.get_node_attr(0, "value") == initial - 2
        assert graph.get_node_attr(0, "iterations") == 2


@pytest.mark.parametrize("durable", [False, True])
def test_nested_supplied_plan_restarts_criterion_per_invocation(durable, tmp_path):
    graph = Graph()
    graph.add_node()
    inner = program()
    stages = [
        inner[1],
        step("iter.loop", iterations=3, body=[inner[0], inner[2]]),
        inner[3],
        inner[4],
    ]
    head = graph.current_state_id
    algorithm = step_pipeline("nested register criteria", stages, atomic=True)
    if durable:
        with DurableGraph.create_from_graph(tmp_path / "nested.ggj", graph) as owner:
            result = Pipeline([algorithm]).run_durable(owner)
            assert result.node_attr(0, "iterations") == 12
            assert result.node_attr(0, "value") == 0.5
            assert owner.current_state_id == head + 1
    else:
        graph.apply(algorithm)
        assert graph.get_node_attr(0, "iterations") == 12
        assert graph.get_node_attr(0, "value") == 0.5
        assert graph.current_state_id == head + 1
