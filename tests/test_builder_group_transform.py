"""Grouped builder results broadcast native table reductions to actual node IDs."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder, GroupByHandle


def fixture():
    graph = Graph()
    graph.add_nodes(5)
    graph.remove_node(1)
    for node, label, value in [(0, "a", 2), (2, "b", 8), (3, "a", 4), (4, None, 10)]:
        graph.set_node_attr(node, "group", label)
        graph.set_node_attr(node, "value", value)
    return graph


def plan(use_ir=True):
    builder = AlgorithmBuilder("native groups", use_ir=use_ir)
    groups = builder.attr.groupby(builder.attr.load("group", default=None))
    assert isinstance(groups, GroupByHandle)
    values = builder.attr.load("value")
    for operation in ("sum", "mean", "min", "max", "count"):
        builder.attr.save(operation, getattr(groups, operation)(values))
    return builder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("persist", [False, True])
def test_group_aggregates_are_composable_node_aligned_values(
    use_ir, optimize, atomic, persist
):
    graph = fixture()
    head = graph.current_state_id
    _, profile = graph.apply(
        plan(use_ir).build(optimize=optimize, atomic=atomic),
        persist=persist,
        return_profile=True,
    )
    expected = {
        "sum": [6, 8, 6, 10],
        "mean": [3.0, 8.0, 3.0, 10.0],
        "min": [2, 8, 2, 10],
        "max": [4, 8, 4, 10],
        "count": [2, 1, 2, 1],
    }
    for name, values in expected.items():
        if persist:
            assert [graph.get_node_attr(node, name) for node in [0, 2, 3, 4]] == values
        else:
            assert profile["outputs"]["node_attributes." + name] == list(
                zip([0, 2, 3, 4], values)
            )
            assert graph.get_node_attr(0, name) is None
    if not persist:
        assert graph.current_state_id == head
    elif atomic:
        assert graph.current_state_id == head + 1


@pytest.mark.parametrize("optimize", [False, True])
def test_label_alias_is_pinned_before_logical_reassignment(optimize):
    graph = fixture()
    builder = AlgorithmBuilder("pinned groups")
    labels = builder.var("labels", builder.attr.load("group"))
    grouped = builder.attr.groupby(labels)
    builder.var("labels", builder.init_nodes("replacement"))
    values = builder.attr.load("value")
    builder.attr.save("centered", values - grouped.mean(values))
    graph.apply(builder.build(optimize=optimize, atomic=True))
    assert [graph.get_node_attr(i, "centered") for i in [0, 2, 3, 4]] == [
        -1.0,
        0.0,
        1.0,
        0.0,
    ]


def test_grouping_runs_inside_bounded_ordinary_loop():
    graph = fixture()
    builder = AlgorithmBuilder("groups in loop")
    groups = builder.attr.groupby(builder.attr.load("group"))
    value = builder.var("value", builder.attr.load("value"))
    with builder.iterate(2):
        value = builder.var("value", groups.sum(value))
    builder.attr.save("result", value)
    graph.apply(builder.build(atomic=True))
    assert [graph.get_node_attr(i, "result") for i in [0, 2, 3, 4]] == [12, 8, 12, 10]


def test_grouping_durable_backend_and_reopening(tmp_path):
    graph = fixture()
    path = tmp_path / "groups.journal"
    store = DurableGraph.create_from_graph(path, graph)
    Pipeline([plan().build(atomic=True)]).run_durable(store)
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.get_node_attr(0, "sum") == 6
    assert reopened.get_node_attr(2, "mean") == 8.0
    reopened.close()


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), [1, 2]])
def test_invalid_group_labels_roll_back_prior_staged_writes(bad):
    graph = fixture()
    graph.set_node_attr(0, "group", bad)
    builder = AlgorithmBuilder("invalid groups")
    builder.attr.save("changed", builder.init_nodes(1))
    groups = builder.attr.groupby(builder.attr.load("group"))
    builder.attr.save("sum", groups.sum(builder.attr.load("value")))
    head = graph.current_state_id
    with pytest.raises((RuntimeError, ValueError), match="group labels"):
        graph.apply(builder.build(atomic=True))
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "changed") is None


def test_null_and_nonnumeric_values_share_table_numeric_subset_rules():
    graph = Graph()
    graph.add_nodes(4)
    for i, value in enumerate([2, None, "skip", 4]):
        graph.set_node_attr(i, "value", value)
    builder = AlgorithmBuilder("null rules")
    groups = builder.attr.groupby(builder.init_nodes(None))
    values = builder.attr.load("value", default=None)
    builder.attr.save("mean", groups.mean(values))
    builder.attr.save("count", groups.count(values))
    graph.apply(builder.build(atomic=True))
    assert [graph.get_node_attr(i, "mean") for i in range(4)] == [3.0] * 4
    assert [graph.get_node_attr(i, "count") for i in range(4)] == [4] * 4


def test_empty_graph_has_empty_group_output():
    graph = Graph()
    _, profile = graph.apply(
        plan().build(atomic=True), persist=False, return_profile=True
    )
    assert profile["outputs"]["node_attributes.sum"] == []


def test_foreign_handles_and_message_scope_fail_before_recording():
    builder = AlgorithmBuilder("owner")
    labels = builder.init_nodes(1)
    other = AlgorithmBuilder("other").init_nodes(1)
    before = list(builder.steps)
    with pytest.raises(ValueError, match="owned"):
        builder.attr.groupby(other)
    assert list(builder.steps) == before
    groups = builder.attr.groupby(labels)
    before = list(builder.steps)
    with pytest.raises(ValueError, match="owned"):
        groups.mean(other)
    assert list(builder.steps) == before
    with builder.message_pass(labels) as messages:
        before = list(builder.steps)
        with pytest.raises(RuntimeError, match="inside message-pass blocks"):
            groups.sum(labels)
        assert list(builder.steps) == before
        with pytest.raises(RuntimeError, match="inside message-pass blocks"):
            builder.attr.groupby(labels)
        assert list(builder.steps) == before
        messages.apply(labels)
