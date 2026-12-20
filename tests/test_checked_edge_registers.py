"""Typed edge-register plans share checked kernels, selection and publication."""

import math

import pytest

from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import step_pipeline


def step(kind, **params):
    return {"id": kind, "params": params}


def pipeline(steps):
    return Pipeline([step_pipeline("edge registers", steps, atomic=True)])


def loop(instructions, iterations=1, carried=()):
    return step(
        "iter.loop",
        body=[],
        iterations=iterations,
        batch_plan={
            "slot_count": 8,
            "instructions": instructions,
            "carried_slots": list(carried),
        },
    )


def fixture(path, directed=False, weights=(2, 99, 4, 8)):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    for _ in range(6):
        batch.add_node()
    for (a, b), weight in zip([(0, 2), (0, 2), (2, 2), (2, 4)], weights):
        batch.add_edge(a, b, weight=weight)
    graph.writer().apply_batch(batch)
    batch = GraphBatch(effective_at=0)
    batch.remove_edge(1)
    batch.remove_node(1)
    graph.writer().apply_batch(batch)
    return DurableGraph.create_from_graph(path, graph)


def cases():
    result = []
    for kind, fn in [
        ("add", lambda x: x + 2),
        ("sub", lambda x: x - 2),
        ("mul", lambda x: x * 2),
        ("div", lambda x: x / 2),
        ("min", lambda x: min(x, 2)),
        ("max", lambda x: max(x, 2)),
    ]:
        result.append((kind, [{"type": kind, "dst": 2, "lhs": 0, "rhs": 1}], fn))
    result.append(
        ("pow", [{"type": "pow", "dst": 2, "base": 0, "exp": 1}], lambda x: x**2)
    )
    for kind, fn in [
        ("abs", abs),
        ("sqrt", math.sqrt),
        ("exp", math.exp),
        ("log", math.log),
    ]:
        result.append((kind, [{"type": kind, "dst": 2, "src": 0}], fn))
    result.append(
        (
            "clip",
            [{"type": "clip", "dst": 2, "src": 0, "min": 3.0, "max": 5.0}],
            lambda x: min(5, max(3, x)),
        )
    )
    result.append(
        (
            "recip",
            [{"type": "recip", "dst": 2, "src": 0, "epsilon": 1e-9}],
            lambda x: 1 / x,
        )
    )
    for method, divisor in [("sum", 14), ("mean", 14 / 3), ("min", 2), ("max", 8)]:
        result.append(
            (
                "normalize_" + method,
                [
                    {
                        "type": "normalize",
                        "dst": 2,
                        "src": 0,
                        "method": method,
                        "epsilon": 0.0,
                    }
                ],
                lambda x, d=divisor: x / d,
            )
        )
    for method, value in [("sum", 14), ("mean", 14 / 3), ("min", 2), ("max", 8)]:
        result.append(
            (
                "reduce_" + method,
                [{"type": "reduce_scalar", "dst": 2, "src": 0, "operation": method}],
                lambda x, v=value: v,
            )
        )
    for op, predicate in [
        ("eq", lambda x: x == 2),
        ("ne", lambda x: x != 2),
        ("lt", lambda x: x < 2),
        ("le", lambda x: x <= 2),
        ("gt", lambda x: x > 2),
        ("ge", lambda x: x >= 2),
    ]:
        result.append(
            (
                "where_" + op,
                [
                    {"type": "compare", "dst": 3, "lhs": 0, "rhs": 1, "op": op},
                    {"type": "load_scalar", "dst": 4, "value": 10.0},
                    {"type": "load_scalar", "dst": 5, "value": -10.0},
                    {
                        "type": "where",
                        "dst": 2,
                        "condition": 3,
                        "if_true": 4,
                        "if_false": 5,
                    },
                ],
                lambda x, p=predicate: 10 if p(x) else -10,
            )
        )
    return result


@pytest.mark.parametrize("name,instructions,expected", cases())
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("from_variable", [False, True])
def test_numeric_edge_register_matrix_matches_independent_values_and_recovers(
    tmp_path, name, instructions, expected, directed, from_variable
):
    path = tmp_path / "numeric.journal"
    store = fixture(path, directed)
    head = store.current_state_id
    original = store.read_view()
    load = (
        {"type": "load_edge_prop", "dst": 0, "var_name": "weights"}
        if from_variable
        else {"type": "load_edge_attr", "dst": 0, "attr_name": "weight", "default": 0.0}
    )
    result = pipeline(
        [
            step("core.load_edge_attr", attr="weight", default=0, target="weights"),
            loop(
                [
                    load,
                    {"type": "load_scalar", "dst": 1, "value": 2.0},
                    *instructions,
                    {"type": "store_edge_prop", "src": 2, "var_name": "answer"},
                ],
                iterations=2,
            ),
            step(
                "core.attach_edge_attr", source="answer", attr="answer", effective_at=20
            ),
        ]
    ).run_durable(store)
    assert result.edge_ids == [0, 2, 3]
    assert result.node_ids == [0, 2, 3, 4, 5]
    assert [result.edge_attr(e, "answer") for e in [0, 2, 3]] == pytest.approx(
        [expected(v) for v in [2, 4, 8]]
    )
    assert all(result.node_attr(n, "answer") is None for n in result.node_ids)
    assert original.edge_attr(0, "answer") is None
    assert store.current_state_id == head + 1
    store.close()
    recovered = DurableGraph.open(path)
    assert recovered.read_view_at(19).edge_attr(0, "answer") is None
    assert recovered.read_view_at(20).edge_attr(0, "answer") == pytest.approx(
        expected(2)
    )
    recovered.close()


@pytest.mark.parametrize("from_variable", [False, True])
def test_edge_register_copy_preserves_exact_integer_bits_and_typed_variables(
    tmp_path, from_variable
):
    path = tmp_path / "exact.journal"
    exact = 2**53 + 1
    store = fixture(path, weights=(exact, 0, exact + 2, exact + 4))
    load = (
        {"type": "load_edge_prop", "dst": 0, "var_name": "weights"}
        if from_variable
        else {"type": "load_edge_attr", "dst": 0, "attr_name": "weight", "default": 0.0}
    )
    result = pipeline(
        [
            step("core.load_edge_attr", attr="weight", default=0, target="weights"),
            step("alias", source="weights", target="saved"),
            loop([load, {"type": "store_edge_prop", "src": 0, "var_name": "copy"}]),
            step("core.attach_edge_attr", source="copy", attr="copy"),
            step("core.attach_edge_attr", source="saved", attr="original"),
        ]
    ).run_durable(store)
    assert [result.edge_attr(e, "copy") for e in [0, 2, 3]] == [
        exact,
        exact + 2,
        exact + 4,
    ]
    assert all(isinstance(result.edge_attr(e, "copy"), int) for e in [0, 2, 3])
    assert result.edge_attr(0, "original") == exact
    store.close()


def test_edge_plans_in_fixed_foreach_keep_each_edge_identity(tmp_path):
    store = fixture(tmp_path / "foreach.journal", True)
    result = pipeline(
        [
            step("sample.iterate_edges", target="seeds"),
            step(
                "sample.for_each",
                source="seeds",
                target="mapped",
                body=[
                    loop(
                        [
                            {
                                "type": "load_edge_attr",
                                "dst": 0,
                                "attr_name": "weight",
                                "default": 0.0,
                            },
                            {"type": "load_scalar", "dst": 1, "value": 2.0},
                            {"type": "mul", "dst": 0, "lhs": 0, "rhs": 1},
                            {"type": "store_edge_prop", "src": 0, "var_name": "answer"},
                        ]
                    ),
                    step("core.attach_edge_attr", source="answer", attr="scaled"),
                ],
            ),
        ]
    ).run_durable(store)
    assert [result.edge_attr(e, "scaled") for e in [0, 2, 3]] == [4, 8, 16]
    store.close()


@pytest.mark.parametrize("iterations", [0, 2])
def test_empty_edge_registers_and_zero_iteration_plans_do_not_publish(
    tmp_path, iterations
):
    path = tmp_path / "empty.journal"
    store = fixture(path)
    head = store.current_state_id
    original = path.read_bytes()
    pipeline(
        [
            loop(
                [
                    {
                        "type": "load_edge_attr",
                        "dst": 0,
                        "attr_name": "weight",
                        "default": 0.0,
                    },
                    {"type": "store_edge_prop", "src": 0, "var_name": "answer"},
                ],
                iterations=iterations,
            )
        ]
    ).run_durable(store, store.read_view().select_nodes([]))
    assert path.read_bytes() == original
    assert store.current_state_id == head
    store.close()


@pytest.mark.parametrize(
    "instructions",
    [
        [
            {"type": "load_edge_attr", "dst": 0, "attr_name": "weight", "default": 0.0},
            {"type": "store_node_prop", "src": 0, "var_name": "wrong"},
        ],
        [
            {"type": "init_nodes", "dst": 0, "value": 1.0},
            {"type": "store_edge_prop", "src": 0, "var_name": "wrong"},
        ],
        [{"type": "load_node_prop", "dst": 0, "var_name": "edges"}],
        [{"type": "load_edge_prop", "dst": 0, "var_name": "nodes"}],
        [
            {"type": "load_edge_attr", "dst": 0, "attr_name": "weight", "default": 0.0},
            {"type": "load_scalar", "dst": 1, "value": 0.0},
            {"type": "div", "dst": 2, "lhs": 0, "rhs": 1},
        ],
        [{"type": "load_edge_prop", "dst": 0, "var_name": "missing"}],
    ],
)
def test_invalid_edge_domains_and_math_discard_prior_staging(tmp_path, instructions):
    path = tmp_path / "bad.journal"
    store = fixture(path)
    original = path.read_bytes()
    head = store.current_state_id
    with pytest.raises(RuntimeError):
        pipeline(
            [
                step("graph.add_nodes", count=1, output="new"),
                step("core.init_nodes", value=1, target="nodes"),
                step("core.load_edge_attr", attr="weight", default=0, target="edges"),
                loop(instructions),
            ]
        ).run_durable(store)
    assert path.read_bytes() == original
    assert store.current_state_id == head
    result = pipeline([step("graph.add_nodes", count=1, output="new")]).run_durable(
        store
    )
    assert result.node_ids[-1] == 6
    store.close()
