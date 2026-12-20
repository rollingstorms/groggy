"""Public convergence loops execute native stopping criteria, not fixed fallbacks."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder, step_pipeline


def plan(use_ir=True, tolerance=0.5, limit=20, edges=False, original=False):
    builder = AlgorithmBuilder("actual convergence", use_ir=use_ir)
    initial = builder.init_edges(8.0) if edges else builder.init_nodes(8.0)
    values = initial if original else builder.var("values", initial)
    count = builder.var("count", builder.init_nodes(0))
    with builder.iter.until_converged(values, tol=tolerance, max_iter=limit):
        values = builder.var("values", values * 0.5)
        count = builder.var("count", count + 1)
    if edges:
        builder.attr.save_edge("value", values)
    else:
        builder.attr.save("value", values)
    builder.attr.save("iterations", count)
    return builder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("persist", [False, True])
@pytest.mark.parametrize("edges", [False, True])
def test_convergence_stops_on_actual_numeric_change(
    use_ir, optimize, atomic, persist, edges
):
    graph = Graph()
    graph.add_nodes(4)
    graph.add_edges([(0, 2), (0, 2), (2, 2)])
    graph.remove_node(1)
    builder = plan(use_ir=use_ir, edges=edges)
    head = graph.current_state_id
    _, profile = graph.apply(
        builder.build(optimize=optimize, atomic=atomic),
        persist=persist,
        return_profile=True,
    )
    if persist:
        assert [graph.get_node_attr(i, "iterations") for i in [0, 2, 3]] == [4, 4, 4]
        values = (
            [graph.get_edge_attr(i, "value") for i in range(3)]
            if edges
            else [graph.get_node_attr(i, "value") for i in [0, 2, 3]]
        )
        assert values == [0.5] * 3
        if atomic:
            assert graph.current_state_id == head + 1
    else:
        assert profile["outputs"]["node_attributes.iterations"] == [
            (0, 4),
            (2, 4),
            (3, 4),
        ]
        kind = "edge" if edges else "node"
        assert [
            value for _, value in profile["outputs"][kind + "_attributes.value"]
        ] == [0.5] * 3
        assert graph.current_state_id == head
        assert graph.get_node_attr(0, "iterations") is None


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_original_handle_is_bound_to_its_logical_loop_name(use_ir, optimize):
    graph = Graph()
    graph.add_nodes(2)
    builder = plan(use_ir=use_ir, original=True)
    graph.apply(builder.build(atomic=True, optimize=optimize))
    assert graph.get_node_attr(0, "iterations") == 4
    assert graph.get_node_attr(0, "value") == 0.5


@pytest.mark.parametrize("limit,expected", [(1, 4.0), (3, 1.0)])
def test_iteration_limit_returns_final_values_without_claiming_convergence(
    limit, expected
):
    graph = Graph()
    graph.add_node()
    graph.apply(plan(tolerance=0, limit=limit).build(atomic=True))
    assert graph.get_node_attr(0, "value") == expected
    assert graph.get_node_attr(0, "iterations") == limit


def test_nested_convergence_loops_restart_their_comparison_each_invocation():
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("nested convergence")
    count = builder.var("count", builder.init_nodes(0))
    with builder.iterate(3):
        values = builder.var("values", builder.init_nodes(8.0))
        with builder.iter.until_converged(values, tol=0.5):
            values = builder.var("values", values * 0.5)
            count = builder.var("count", count + 1)
    builder.attr.save("iterations", count)
    graph.apply(builder.build(atomic=True))
    assert graph.get_node_attr(0, "iterations") == 12


@pytest.mark.parametrize("value", [9007199254740993, 9223372036854775806])
def test_integer_stopping_does_not_round_large_values_to_f64(value):
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("integer convergence")
    values = builder.var("values", builder.init_nodes(value))
    count = builder.var("count", builder.init_nodes(0))
    with builder.iter.until_converged(values, tol=0, max_iter=2):
        values = builder.var("values", values - 1)
        count = builder.var("count", count + 1)
    builder.attr.save("value", values)
    builder.attr.save("iterations", count)
    graph.apply(builder.build(atomic=True))
    assert graph.get_node_attr(0, "value") == value - 2
    assert graph.get_node_attr(0, "iterations") == 2


@pytest.mark.parametrize("bad", [True, None, "bad"])
def test_invalid_watched_values_reject_and_roll_back_staged_writes(bad):
    graph = Graph()
    graph.add_nodes([{"x": bad}])
    builder = AlgorithmBuilder("invalid convergence")
    values = builder.var("values", builder.attr.load("x"))
    builder.attr.save("staged", builder.init_nodes(1))
    with builder.iter.until_converged(values):
        builder.var("values", values)
    builder.attr.save("result", builder.init_nodes(1))
    head = graph.current_state_id
    with pytest.raises((RuntimeError, ValueError), match="finite integer/float"):
        graph.apply(builder.build(atomic=True))
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "staged") is None


@pytest.mark.parametrize(
    "tolerance,limit",
    [
        (-1, 2),
        (float("nan"), 2),
        (float("inf"), 2),
        (True, 2),
        (0, 0),
        (0, 1.5),
        (0, True),
        (0, 2**63),
    ],
)
def test_invalid_controls_reject_before_recording(tolerance, limit):
    builder = AlgorithmBuilder("bad controls")
    values = builder.init_nodes(1)
    before = list(builder.steps)
    with pytest.raises(ValueError):
        builder.iter.until_converged(values, tol=tolerance, max_iter=limit)
    assert builder.steps == before


def test_convergence_controls_survive_ir_roundtrip_and_reject_malformed_plans():
    builder = plan()
    builder._rebuild_ir_from_steps()
    row = next(
        node.to_step()
        for node in builder.ir_graph.nodes
        if node.to_step()["type"] == "iter.loop"
    )
    assert row["watched"] == "values"
    assert row["tolerance"] == 0.5
    assert "batch_plan" not in row
    graph = Graph()
    graph.add_node()
    stage = {
        "id": "iter.loop",
        "params": {
            "iterations": 2,
            "watched": "values",
            "tolerance": 0,
            "body": [],
            "batch_plan": {},
        },
    }
    with pytest.raises((RuntimeError, ValueError), match="does not yet support atomic property execution"):
        graph.apply(step_pipeline("guarded convergence", [stage], atomic=True))


@pytest.mark.parametrize("optimize", [False, True])
def test_durable_convergence_accepts_once_and_recovers(tmp_path, optimize):
    graph = Graph()
    graph.add_nodes(3)
    store = DurableGraph.create_from_graph(tmp_path / "convergence.journal", graph)
    head = store.current_state_id
    Pipeline([plan().build(atomic=True, optimize=optimize)]).run_durable(store)
    assert store.current_state_id == head + 1
    store.close()
    reopened = DurableGraph.open(tmp_path / "convergence.journal")
    assert reopened.get_node_attr(0, "iterations") == 4
    assert reopened.get_node_attr(0, "value") == 0.5
    reopened.close()


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_scalar_convergence_remains_scalar_and_can_be_broadcast_explicitly(
    use_ir, optimize
):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("scalar convergence", use_ir=use_ir)
    values = builder.var("value", builder.core.constant(8.0))
    with builder.iter.until_converged(values, tol=0.5):
        values = builder.var("value", values * 0.5)
    builder.attr.save(
        "value", builder.core.broadcast_scalar(values, builder.init_nodes(0))
    )
    graph.apply(builder.build(atomic=True, optimize=optimize))
    assert [graph.get_node_attr(i, "value") for i in range(2)] == [0.5, 0.5]


@pytest.mark.parametrize("empty", [False, True])
def test_stable_and_empty_domains_execute_one_iteration(empty):
    graph = Graph()
    if not empty:
        graph.add_node()
    builder = AlgorithmBuilder("stable watch")
    watched = builder.var("watch", builder.init_nodes(8))
    count = builder.var("count", builder.core.constant(0))
    with builder.iter.until_converged(watched, tol=0):
        builder.var("watch", watched)
        count = builder.var("count", count + 1)
    # A scalar watch on the counter would never converge; this instead proves
    # that only the requested watch controls the loop, including empty domains.
    if not empty:
        builder.attr.save("count", builder.core.broadcast_scalar(count, watched))
        graph.apply(builder.build(atomic=True))
        assert graph.get_node_attr(0, "count") == 1
    else:
        # Emit the untouched empty selection to make the read-only run observable.
        builder.graph_ops.capture().emit()
        head = graph.current_state_id
        _, profile = graph.apply(
            builder.build(atomic=True), persist=False, return_profile=True
        )
        assert profile["outputs"]["graph"].node_ids == []
        assert graph.current_state_id == head


def test_invalid_result_after_body_rejects_whole_atomic_run():
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("invalid loop result")
    values = builder.var("values", builder.init_nodes(1))
    with builder.iter.until_converged(values):
        builder.attr.save("tentative", builder.init_nodes(5))
        values = builder.var("values", builder.init_nodes("bad"))
    builder.attr.save("result", builder.init_nodes(7))
    head = graph.current_state_id
    with pytest.raises((RuntimeError, ValueError), match="finite integer/float"):
        graph.apply(builder.build(atomic=True))
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "tentative") is None


def test_foreign_watch_and_message_block_reject_before_recording():
    builder = AlgorithmBuilder("guarded convergence")
    other = AlgorithmBuilder("foreign")
    foreign = other.init_nodes(1)
    before = list(builder.steps)
    with pytest.raises(ValueError, match="owned by this builder"):
        builder.iter.until_converged(foreign)
    assert builder.steps == before
    values = builder.init_nodes(1)
    with builder.message_pass(values) as messages:
        before = list(builder.steps)
        with pytest.raises(RuntimeError, match="inside message-pass blocks"):
            builder.iter.until_converged(values)
        assert builder.steps == before
        messages.apply(values)


@pytest.mark.parametrize(
    "before,after,tolerance",
    [
        (9007199254740993, 9007199254740992.0, 0.5),
        (9007199254740993, 9007199254740992.0, 1.0),
        (1.0, -float.fromhex("0x0.0000000000001p-1022"), 1.0),
        (1.0, float.fromhex("0x0.0000000000001p-1022"), 1.0),
        (2**63 - 1, -(2**63), float(2**64)),
        (2**63 - 1, -(2**63), float.fromhex("0x1.fffffffffffffp+63")),
        (
            float.fromhex("0x1.fffffffffffffp+1023"),
            -float.fromhex("0x1.fffffffffffffp+1023"),
            float.fromhex("0x1.fffffffffffffp+1023"),
        ),
        (
            float.fromhex("0x1.fffffffffffffp+1023"),
            0,
            float.fromhex("0x1.fffffffffffffp+1023"),
        ),
        (-9007199254740993, -9007199254740992.0, 0.5),
        (2**-500, 0, 2**-500),
        (0.0, -0.0, 0.0),
        (2**63 - 1, float(2**63), 0.5),
    ],
)
def test_stopping_boundaries_match_independent_exact_fraction_reference(
    before, after, tolerance
):
    from fractions import Fraction

    expected = (
        1 if abs(Fraction(before) - Fraction(after)) <= Fraction(tolerance) else 2
    )
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("exact criterion reference")
    watched = builder.var("watched", builder.core.constant(before))
    count = builder.var("count", builder.init_nodes(0))
    with builder.iter.until_converged(watched, tol=tolerance, max_iter=2):
        watched = builder.var("watched", builder.core.constant(after))
        count = builder.var("count", count + 1)
    builder.attr.save("count", count)
    graph.apply(builder.build(atomic=True))
    assert graph.get_node_attr(0, "count") == expected


def test_oversized_integer_tolerance_rejects_as_a_control_error():
    builder = AlgorithmBuilder("unrepresentable tolerance")
    watched = builder.init_nodes(1)
    before = list(builder.steps)
    with pytest.raises(ValueError, match="finite"):
        builder.iter.until_converged(watched, tol=10**1000)
    assert builder.steps == before


def test_failed_recording_context_discards_its_body_and_restores_bindings():
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("recording failure")
    watched = builder.var("watch", builder.init_nodes(1))
    before = list(builder.steps)
    bindings = set(builder.variables)
    with pytest.raises(ValueError, match="abort recording"):
        with builder.iter.until_converged(watched):
            builder.attr.save("escaped", builder.init_nodes(7))
            builder.var("unpublished", builder.init_nodes(8))
            raise ValueError("abort recording")
    assert builder.steps == before
    assert set(builder.variables) == bindings
    builder.attr.save("kept", watched)
    graph.apply(builder.build(atomic=True))
    assert graph.get_node_attr(0, "escaped") is None
    assert graph.get_node_attr(0, "kept") == 1


@pytest.mark.parametrize("optimize", [False, True])
def test_terminal_observable_loop_retains_criterion_through_actual_ir_optimization(
    optimize,
):
    from groggy.builder.algorithm_builder import _requires_statement_order

    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("terminal convergence")
    watched = builder.init_nodes(8.0)
    with builder.iter.until_converged(watched, tol=0.5, max_iter=20):
        watched = builder.var("watch", watched * 0.5)
        builder.attr.save("value", watched)
    assert not _requires_statement_order(builder.steps)
    handle = builder.build(atomic=False, optimize=optimize)
    graph.apply(handle, persist=True)
    assert graph.get_node_attr(0, "value") == 0.5


@pytest.mark.parametrize("ordered", [False, True])
def test_convergence_observes_real_message_block_in_place_updates(ordered):
    graph = Graph()
    graph.add_nodes(3)
    builder = AlgorithmBuilder("converging message sweeps")
    watched = builder.var("values", builder.init_nodes(8.0))
    count = builder.var("count", builder.init_nodes(0))
    with builder.iter.until_converged(watched, tol=0.5, max_iter=20):
        with builder.message_pass(watched, ordered=ordered) as messages:
            messages.apply(watched * 0.5)
        count = builder.var("count", count + 1)
    builder.attr.save("value", watched)
    builder.attr.save("count", count)
    graph.apply(builder.build(atomic=True))
    assert [graph.get_node_attr(i, "value") for i in range(3)] == [0.5] * 3
    assert [graph.get_node_attr(i, "count") for i in range(3)] == [4] * 3
