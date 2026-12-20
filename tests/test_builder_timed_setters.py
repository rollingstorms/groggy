"""Public bulk builder setters preserve explicit effective time through lowering."""

import pytest

from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import AlgorithmBuilder
from groggy.builder.ir.batch import compile_loop_to_batch_plan


def fixture():
    graph = Graph()
    batch = GraphBatch(effective_at=0)
    a, b = batch.add_node(), batch.add_node()
    batch.add_edge(a, b)
    graph.writer().apply_batch(batch)
    return graph


def plan(edges=False, use_ir=True, loop=False):
    builder = AlgorithmBuilder("timed setters", use_ir=use_ir)
    values = builder.init_edges(9) if edges else builder.init_nodes(9)
    setter = builder.attr.save_edge if edges else builder.attr.save
    if loop:
        with builder.iterate(2):
            setter("timed", values, effective_at=40)
    else:
        setter("timed", values, effective_at=40)
    return builder


@pytest.mark.parametrize("edges", [False, True])
@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("persist", [False, True])
def test_bulk_setters_preserve_explicit_clocks(
    edges, use_ir, optimize, atomic, persist
):
    graph = fixture()
    head = graph.current_state_id
    handle = plan(edges, use_ir).build(atomic=atomic, optimize=optimize)
    if not atomic or not persist:
        with pytest.raises(RuntimeError, match="require.*(atomic=True|persist=True)"):
            graph.apply(handle, persist=persist, return_profile=True)
        assert graph.current_state_id == head
        return
    _, profile = graph.apply(handle, persist=persist, return_profile=True)
    if persist:
        assert graph.current_state_id == head + 1
        before, after = graph.read_view_at(39), graph.read_view_at(40)
        if edges:
            assert before.edge_attr(0, "timed") is None
            assert after.edge_attr(0, "timed") == 9
        else:
            assert before.node_attr(0, "timed") is None
            assert after.node_attr(0, "timed") == 9
        assert {
            row["effective_at"]
            for row in graph.publication_metadata(graph.current_state_id)[
                "change_times"
            ]
            if row.get("name") == "timed"
        } == {40}
    else:
        assert graph.current_state_id == head
        assert profile["outputs"][
            ("edge" if edges else "node") + "_attributes.timed"
        ] == ([(0, 9)] if edges else [(0, 9), (1, 9)])


@pytest.mark.parametrize("edges", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_timed_loop_uses_ordinary_body_and_recovers_durable_history(
    tmp_path, edges, optimize
):
    builder = plan(edges, loop=True)
    row = next(s for s in builder.steps if s["type"] == "iter.loop")
    assert "batch_plan" not in row
    path = tmp_path / "timed-setters.journal"
    store = DurableGraph.create_from_graph(path, fixture())
    head = store.current_state_id
    Pipeline([builder.build(atomic=True, optimize=optimize)]).run_durable(store)
    assert store.current_state_id == head + 1
    store.close()
    reopened = DurableGraph.open(path)
    before, after = reopened.read_view_at(39), reopened.read_view_at(40)
    if edges:
        assert before.edge_attr(0, "timed") is None
        assert after.edge_attr(0, "timed") == 9
    else:
        assert before.node_attr(0, "timed") is None
        assert after.node_attr(0, "timed") == 9
    reopened.close()


@pytest.mark.parametrize("edges", [False, True])
@pytest.mark.parametrize("bad", [True, 1.5, "40", 2**63, -(2**63) - 1])
def test_invalid_clock_rejects_before_recording(edges, bad):
    builder = AlgorithmBuilder("invalid time")
    values = builder.init_edges(1) if edges else builder.init_nodes(1)
    before = list(builder.steps)
    with pytest.raises(ValueError, match="signed 64-bit integer"):
        (builder.attr.save_edge if edges else builder.attr.save)(
            "timed", values, effective_at=bad
        )
    assert builder.steps == before


def test_implicit_clock_and_explicit_same_time_last_write_rules():
    graph = fixture()
    builder = AlgorithmBuilder("clock replacement")
    builder.attr.save("timed", builder.init_nodes(1), effective_at=40)
    builder.attr.save("timed", builder.init_nodes(2), effective_at=40)
    builder.attr.save("current", builder.init_nodes(3))
    graph.apply(builder.build(atomic=True))
    assert graph.read_view_at(40).node_attr(0, "timed") == 2
    metadata = graph.publication_metadata(graph.current_state_id)
    assert {
        r["effective_at"]
        for r in metadata["change_times"]
        if r.get("name") == "current"
    } == {metadata["recorded_at"]}


@pytest.mark.parametrize(
    "source_key,name_key", [("input", "attr_name"), ("source", "name")]
)
def test_property_attachments_are_not_replaced_by_intermediate_register_stores(
    source_key, name_key
):
    body = [{"type": "attach_attr", source_key: "values", name_key: "answer"}]
    assert compile_loop_to_batch_plan(body) is None
    body[0]["effective_at"] = 40
    assert compile_loop_to_batch_plan(body) is None


def test_public_untimed_loop_retains_actual_graph_attachment():
    graph = fixture()
    builder = AlgorithmBuilder("compiled store", use_ir=False)
    values = builder.init_nodes(9007199254740993)
    with builder.iterate(2):
        builder.attr.save("answer", values)
    loop = next(s for s in builder.steps if s["type"] == "iter.loop")
    assert "batch_plan" not in loop
    graph.apply(builder.build(atomic=True))
    assert graph.get_node_attr(0, "answer") == 9007199254740993
    assert isinstance(graph.get_node_attr(0, "answer"), int)


def test_late_failure_discards_explicitly_timed_bulk_writes():
    graph = fixture()
    builder = plan()
    bad = builder.init_nodes(1) / builder.init_nodes(0)
    builder.attr.save("bad", bad)
    head = graph.current_state_id
    with pytest.raises((RuntimeError, ValueError), match="zero"):
        graph.apply(builder.build(atomic=True))
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "timed") is None
