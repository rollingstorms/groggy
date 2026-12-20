"""IR register bindings preserve ordinary alias order and native value domains."""

import pytest

from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import step_pipeline
from groggy.builder.ir.batch import compile_loop_to_batch_plan

BIG = 9007199254740993


def step(kind, **params):
    return {"id": kind, "params": params}


def pipeline(plan, prefix=(), suffix=(), iterations=1):
    return Pipeline(
        [
            step_pipeline(
                "ordered bindings",
                list(prefix)
                + [step("iter.loop", body=[], batch_plan=plan, iterations=iterations)]
                + list(suffix),
                atomic=True,
            )
        ]
    )


def fixture(directed):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    for value in (BIG, 99, BIG + 2):
        batch.add_node(value=value)
    batch.add_edge(0, 2, value=BIG)
    batch.add_edge(0, 2, value=99)
    batch.add_edge(2, 2, value=BIG + 2)
    graph.writer().apply_batch(batch)
    batch = GraphBatch(effective_at=0)
    batch.remove_edge(1)
    batch.remove_node(1)
    graph.writer().apply_batch(batch)
    return graph


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("domain", ["nodes", "edges", "scalar"])
@pytest.mark.parametrize("iterations", [1, 3])
def test_alias_captures_before_redefinition_and_preserves_exact_domain(
    tmp_path, durable, directed, domain, iterations
):
    graph = fixture(directed)
    prefix = []
    if domain == "scalar":
        prefix = [step("core.init_scalar", target="x", value=BIG)]
        body = []  # Imported scalar must stay a scalar, not become a node map.
    else:
        body = [
            {
                "type": "load_edge_attr" if domain == "edges" else "load_attr",
                "attr": "value",
                "output": "x",
            }
        ]
    body += [
        {"type": "alias", "source": "x", "target": "saved"},
        {"type": "init_nodes", "default": 9.0, "output": "x"},
        {"type": "alias", "source": "saved", "target": "answer"},
        # A second rebind must not retroactively replace either saved binding.
        {"type": "alias", "source": "x", "target": "saved"},
    ]
    plan = compile_loop_to_batch_plan(body)
    assert plan is not None
    if domain == "scalar":
        # Broadcasting requires an actual scalar and checks the preserved shape.
        suffix = [
            step("core.init_nodes", target="reference", value=0),
            step(
                "core.broadcast_scalar",
                scalar="answer",
                reference="reference",
                target="broadcast",
            ),
            step(
                "core.attach_node_attr",
                source="broadcast",
                attr="answer",
                effective_at=20,
            ),
        ]
    else:
        suffix = [
            step(
                (
                    "core.attach_edge_attr"
                    if domain == "edges"
                    else "core.attach_node_attr"
                ),
                source="answer",
                attr="answer",
                effective_at=20,
            )
        ]
    p = pipeline(plan, prefix, suffix, iterations)
    retained = graph.read_view()
    if durable:
        path = tmp_path / "bindings.journal"
        store = DurableGraph.create_from_graph(path, graph)
        result = p.run_durable(store)
    else:
        p.run(graph.view(), persist=True, atomic=True)
        result = graph.read_view()
    getter = "edge_attr" if domain == "edges" else "node_attr"
    expected = (BIG, BIG) if domain == "scalar" else (BIG, BIG + 2)
    for entity, value in zip((0, 2), expected):
        actual = getattr(result, getter)(entity, "answer")
        assert type(actual) is int and actual == value
        assert getattr(retained, getter)(entity, "answer") is None
    if durable:
        store.close()
        reopened = DurableGraph.open(path)
        for entity, value in zip((0, 2), expected):
            assert getattr(reopened.read_view_at(19), getter)(entity, "answer") is None
            assert getattr(reopened.read_view_at(20), getter)(entity, "answer") == value
        reopened.close()


def test_reusing_a_compiler_produces_independent_plans():
    from groggy.builder.ir.batch import IRToBatchCompiler

    compiler = IRToBatchCompiler()
    first = compiler.compile_loop_body(
        [{"type": "alias", "source": "input", "target": "first"}]
    )
    second_body = [{"type": "init_nodes", "default": 2.0, "output": "next"}]
    second = compiler.compile_loop_body(second_body)
    assert second == IRToBatchCompiler().compile_loop_body(second_body)
    assert all(i.get("var_name") != "first" for i in second["instructions"])
    assert first["instructions"][-1]["var_name"] == "first"


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("failure", ["missing", "domain", "division"])
def test_compiled_binding_errors_reject_the_atomic_prefix(tmp_path, durable, failure):
    graph = fixture(False)
    if failure == "missing":
        body = [{"type": "alias", "source": "missing", "target": "answer"}]
    else:
        body = [
            {"type": "load_edge_attr", "attr": "value", "output": "x"},
            {"type": "alias", "source": "x", "target": "held"},
        ]
        if failure == "domain":
            body += [
                {"type": "graph.neighbor_sum", "source": "held", "output": "answer"}
            ]
        else:
            body += [
                {"type": "init_scalar", "value": 0.0, "output": "zero"},
                {"type": "core.div", "a": "held", "b": "zero", "output": "answer"},
            ]
    plan = compile_loop_to_batch_plan(body)
    assert plan is not None
    p = pipeline(
        plan,
        [
            step("graph.add_nodes", count=1, output="new"),
            step("core.init_nodes", target="marker", value=7),
            step(
                "core.attach_node_attr", source="marker", attr="marker", effective_at=10
            ),
        ],
    )
    if durable:
        path = tmp_path / "rejected.journal"
        store = DurableGraph.create_from_graph(path, graph)
        before = path.read_bytes()
        head = store.current_state_id
        with pytest.raises(RuntimeError):
            p.run_durable(store)
        assert store.current_state_id == head
        assert path.read_bytes() == before
        assert store.read_view().node_attr(0, "marker") is None
        store.close()
    else:
        head = graph.current_state_id
        with pytest.raises(RuntimeError):
            p.run(graph.view(), persist=True, atomic=True)
        assert graph.current_state_id == head
        assert graph.read_view().node_attr(0, "marker") is None
    assert graph.node_count() == 2


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("operation", ["multiply", "normalize", "where", "reduce"])
def test_compiled_edge_calculations_use_shared_native_kernels(
    tmp_path, durable, directed, operation
):
    graph = fixture(directed)
    graph.writer().set_edge_attr(0, "weight", 2)
    graph.writer().set_edge_attr(2, "weight", 8)
    body = [
        {"type": "load_edge_attr", "attr": "weight", "output": "weights"},
        {"type": "alias", "source": "weights", "target": "held"},
    ]
    if operation == "multiply":
        body += [
            {"type": "init_scalar", "value": 3.0, "output": "factor"},
            {"type": "core.mul", "a": "held", "b": "factor", "output": "result"},
        ]
        expected = [6.0, 24.0]
    elif operation == "normalize":
        body += [
            {"type": "normalize", "source": "held", "output": "result", "method": "sum"}
        ]
        expected = [0.2, 0.8]
    elif operation == "reduce":
        body += [
            {
                "type": "core.reduce_scalar",
                "source": "held",
                "op": "sum",
                "output": "result",
            }
        ]
        expected = [10, 10]
    else:
        body += [
            {"type": "init_scalar", "value": 5.0, "output": "threshold"},
            {
                "type": "core.compare",
                "left": "held",
                "right": "threshold",
                "op": "gt",
                "output": "mask",
            },
            {
                "type": "core.where",
                "condition": "mask",
                "if_true": "held",
                "if_false": "threshold",
                "output": "result",
            },
        ]
        expected = [5, 8]
    body += [{"type": "alias", "source": "result", "target": "answer"}]
    plan = compile_loop_to_batch_plan(body)
    assert plan is not None
    suffix = []
    if operation == "reduce":
        suffix += [
            step("core.init_nodes", target="reference", value=0),
            step(
                "core.broadcast_scalar",
                scalar="answer",
                reference="reference",
                target="broadcast",
            ),
        ]
    suffix += [
        step(
            (
                "core.attach_node_attr"
                if operation == "reduce"
                else "core.attach_edge_attr"
            ),
            source="broadcast" if operation == "reduce" else "answer",
            attr="computed",
            effective_at=20,
        )
    ]
    p = pipeline(plan, suffix=suffix, iterations=2)
    if durable:
        path = tmp_path / "edge-math.journal"
        store = DurableGraph.create_from_graph(path, graph)
        result = p.run_durable(store)
    else:
        p.run(graph.view(), persist=True, atomic=True)
        result = graph.read_view()
    getter = "node_attr" if operation == "reduce" else "edge_attr"
    assert [getattr(result, getter)(i, "computed") for i in (0, 2)] == pytest.approx(
        expected
    )
    if durable:
        store.close()
        reopened = DurableGraph.open(path)
        assert [
            getattr(reopened.read_view_at(20), getter)(i, "computed") for i in (0, 2)
        ] == pytest.approx(expected)
        reopened.close()


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("use_ir", [False, True])
def test_builder_loop_compiles_edge_values_and_scalar_reduction(
    tmp_path, durable, use_ir
):
    from groggy.builder import AlgorithmBuilder

    graph = fixture(True)
    graph.writer().set_edge_attr(0, "weight", 2)
    graph.writer().set_edge_attr(2, "weight", 8)
    builder = AlgorithmBuilder("edge frontend", use_ir=use_ir)
    weights = builder.load_edge_attr("weight")
    with builder.iterate(2):
        answer = builder.var("answer", builder.core.mul(weights, 3.0))
    loop = next(s for s in builder.steps if s["type"] == "iter.loop")
    assert loop.get("batch_plan") is not None
    total = builder.core.reduce_scalar(answer)
    reference = builder.init_nodes(0)
    builder.attach_as("total", builder.core.broadcast_scalar(total, reference))
    algorithm = builder.build(atomic=True)
    if durable:
        path = tmp_path / "builder.journal"
        store = DurableGraph.create_from_graph(path, graph)
        result = Pipeline([algorithm]).run_durable(store)
        assert result.node_attr(0, "total") == 30.0
        store.close()
        reopened = DurableGraph.open(path)
        assert reopened.read_view().node_attr(2, "total") == 30.0
        reopened.close()
    else:
        graph.view().apply(algorithm, persist=True)
        assert [graph.get_node_attr(i, "total") for i in (0, 2)] == [30.0, 30.0]


@pytest.mark.parametrize("iterations", [0, 1])
@pytest.mark.parametrize("name", ["exported", "temporary"])
def test_loop_validation_tracks_only_executed_named_exports(iterations, name):
    from groggy.builder.legacy_compat import BuiltAlgorithm

    plan = compile_loop_to_batch_plan(
        [
            {"type": "init_nodes", "default": 1.0, "output": "temporary"},
            {"type": "alias", "source": "temporary", "target": "exported"},
        ]
    )
    algorithm = BuiltAlgorithm(
        "export metadata",
        [
            {
                "type": "iter.loop",
                "body": [],
                "batch_plan": plan,
                "iterations": iterations,
            },
            {"type": "core.reduce_scalar", "source": name, "output": "total"},
        ],
    )
    errors, _ = algorithm._validate()
    if iterations > 0 and name == "exported":
        assert errors == []
    else:
        assert any("undefined variable" in error and name in error for error in errors)
