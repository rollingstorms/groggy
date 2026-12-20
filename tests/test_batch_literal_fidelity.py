"""Float-only register literals never narrow ordinary native value domains."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder
from groggy.builder.ir.batch import compile_loop_to_batch_plan

BIG = 9007199254740993


@pytest.mark.parametrize(
    "kind,field",
    [
        ("core.constant", "value"),
        ("init_scalar", "value"),
        ("init_nodes", "default"),
        ("load_attr", "default"),
        ("load_edge_attr", "default"),
    ],
)
@pytest.mark.parametrize(
    "value",
    [0, BIG, -(2**63), 2**63 - 1, True, None, "2.5", float("inf"), float("nan")],
)
def test_float_only_fields_decline_unrepresentable_literal_domains(kind, field, value):
    body = [{"type": kind, "output": "value", "attr": "missing", field: value}]
    assert compile_loop_to_batch_plan(body) is None


@pytest.mark.parametrize(
    "kind,field",
    [
        ("core.constant", "value"),
        ("init_scalar", "value"),
        ("init_nodes", "default"),
        ("load_attr", "default"),
        ("load_edge_attr", "default"),
    ],
)
def test_finite_f64_literal_paths_remain_compilable(kind, field):
    assert (
        compile_loop_to_batch_plan(
            [{"type": kind, "output": "value", "attr": "missing", field: 2.5}]
        )
        is not None
    )


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("value", [BIG, -(2**63), 2**63 - 1, True, None, "text"])
def test_loop_initialization_preserves_value_and_python_type(use_ir, value):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("literal fidelity", use_ir=use_ir)
    result = builder.var("result", builder.init_nodes(0.0))
    with builder.iterate(2):
        result = builder.var("result", builder.init_nodes(value))
    assert "batch_plan" not in next(
        s for s in builder.steps if s["type"] == "iter.loop"
    )
    builder.attr.save("answer", result)
    graph.apply(builder.build(atomic=True))
    actual = graph.get_node_attr(0, "answer")
    assert actual == value
    assert type(actual) is type(value)


@pytest.mark.parametrize("edges", [False, True])
@pytest.mark.parametrize("default", [BIG, True, None])
def test_missing_attribute_defaults_keep_exact_native_domains(edges, default):
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    builder = AlgorithmBuilder("default fidelity", use_ir=False)
    result = builder.var(
        "result", builder.init_edges(0.0) if edges else builder.init_nodes(0.0)
    )
    with builder.iterate(2):
        values = (builder.attr.load_edge if edges else builder.attr.load)(
            "missing", default=default
        )
        result = builder.var("result", values)
    assert "batch_plan" not in next(
        s for s in builder.steps if s["type"] == "iter.loop"
    )
    (builder.attr.save_edge if edges else builder.attr.save)("answer", result)
    graph.apply(builder.build(atomic=True))
    actual = (graph.get_edge_attr if edges else graph.get_node_attr)(0, "answer")
    assert actual == default
    assert type(actual) is type(default)


def test_integer_arithmetic_constant_survives_durable_reopening(tmp_path):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("integer arithmetic literal", use_ir=False)
    result = builder.var("result", builder.init_nodes(0))
    with builder.iterate(1):
        result = builder.var("result", result + builder.constant(BIG))
    builder.attr.save("answer", result)
    path = tmp_path / "integer-literal.journal"
    store = DurableGraph.create_from_graph(path, graph)
    Pipeline([builder.build(atomic=True)]).run_durable(store)
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.get_node_attr(0, "answer") == BIG
    assert isinstance(reopened.get_node_attr(0, "answer"), int)
    reopened.close()


def test_declarative_integer_constants_decline_float_only_map_lowering():
    body = [
        {
            "type": "map_nodes",
            "inputs": {"value": "values"},
            "fn": "value + 9007199254740993",
            "output": "answer",
        }
    ]
    assert compile_loop_to_batch_plan(body) is None
    body[0]["fn"] = "value + 2.5"
    assert compile_loop_to_batch_plan(body) is not None


@pytest.mark.parametrize("use_ir", [False, True])
def test_late_failure_after_exact_loop_literals_discards_prior_atomic_writes(use_ir):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("exact literals and rollback", use_ir=use_ir)
    builder.attr.save("prefix", builder.init_nodes(1))
    result = builder.var("result", builder.init_nodes(0))
    with builder.iterate(1):
        result = builder.var("result", builder.init_nodes(BIG))
    builder.attr.save("answer", result)
    builder.attr.save("failure", result / builder.init_nodes(0))
    head = graph.current_state_id
    with pytest.raises((RuntimeError, ValueError), match="zero"):
        graph.apply(builder.build(atomic=True))
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "prefix") is None
    assert graph.get_node_attr(0, "answer") is None


@pytest.mark.parametrize("iterations", [0, 1, 2])
@pytest.mark.parametrize("nested", [False, True])
def test_ordinary_loop_exports_require_an_executed_body(iterations, nested):
    from groggy.errors import ValidationError

    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("ordinary exports", use_ir=False)
    source = builder.var("outside", builder.init_nodes(BIG))
    with builder.iterate(iterations):
        if nested:
            with builder.iterate(1):
                output = builder.var("first_defined_here", source)
        else:
            output = builder.var("first_defined_here", source + builder.constant(0))
    builder.attr.save("answer", output)
    if iterations == 0:
        with pytest.raises(ValidationError, match="undefined variable"):
            builder.build(atomic=True)
    else:
        graph.apply(builder.build(atomic=True))
        assert graph.get_node_attr(0, "answer") == BIG
        assert isinstance(graph.get_node_attr(0, "answer"), int)
