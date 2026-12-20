"""Builder strategy defaults select real native message visibility semantics."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


def fixture():
    graph = Graph(directed=True)
    graph.add_nodes([{"score": 1}, {"score": 2}, {"score": 3}])
    graph.add_edges([(0, 1), (1, 2)])
    return graph


def plan(mode=None, ordered=None):
    builder = AlgorithmBuilder("update strategy")
    if mode is not None:
        builder.iter.strategy(mode)
    values = builder.load_attr("score")
    options = {} if ordered is None else {"ordered": ordered}
    with builder.message_pass(
        values, include_self=False, direction="in", **options
    ) as messages:
        messages.apply(builder.graph_ops.neighbor_agg(values, "sum"))
    builder.attach_as("answer", values)
    return builder


@pytest.mark.parametrize(
    "mode,expected", [(None, [0, 0, 0]), ("sync", [0, 1, 2]), ("async", [0, 0, 0])]
)
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("persist", [False, True])
def test_strategy_selects_native_update_visibility(
    mode, expected, atomic, optimize, persist
):
    graph = fixture()
    head = graph.current_state_id
    _, profile = graph.apply(
        plan(mode).build(atomic=atomic, optimize=optimize),
        persist=persist,
        return_profile=True,
    )
    if persist:
        assert [graph.get_node_attr(i, "answer") for i in range(3)] == expected
        assert graph.current_state_id == head + 1
    else:
        assert profile["outputs"]["node_attributes.answer"] == list(enumerate(expected))
        assert graph.current_state_id == head


@pytest.mark.parametrize(
    "mode,ordered,expected", [("sync", True, [0, 0, 0]), ("async", False, [0, 1, 2])]
)
def test_explicit_block_mode_overrides_builder_default(mode, ordered, expected):
    graph = fixture()
    graph.apply(plan(mode, ordered).build(atomic=True))
    assert [graph.get_node_attr(i, "answer") for i in range(3)] == expected


def test_recorded_blocks_keep_their_mode_after_later_strategy_changes():
    graph = fixture()
    builder = AlgorithmBuilder("captured strategy")
    builder.iter.strategy("sync")
    values = builder.load_attr("score")
    context = builder.message_pass(values, include_self=False, direction="in")
    builder.iter.strategy("async")
    with context as messages:
        messages.apply(builder.graph_ops.neighbor_agg(values, "sum"))
    builder.attach_as("answer", values)
    graph.apply(builder.build(atomic=True))
    assert [graph.get_node_attr(i, "answer") for i in range(3)] == [0, 1, 2]
    # Defaults belong to one builder, not the class, process or previously built plans.
    fresh = fixture()
    fresh.apply(plan().build(atomic=True))
    assert fresh.get_node_attr(2, "answer") == 0


@pytest.mark.parametrize("mode,expected", [("sync", [0, 1, 2]), ("async", [0, 0, 0])])
def test_strategy_is_serialized_for_durable_execution(tmp_path, mode, expected):
    path = tmp_path / "strategy.journal"
    store = DurableGraph.create_from_graph(path, fixture())
    Pipeline([plan(mode).build(atomic=True)]).run_durable(store)
    store.close()
    reopened = DurableGraph.open(path)
    assert [reopened.get_node_attr(i, "answer") for i in range(3)] == expected
    reopened.close()


@pytest.mark.parametrize("mode", ["parallel", "", None, 1, True, [], {}])
def test_invalid_strategy_does_not_change_existing_default(mode):
    builder = AlgorithmBuilder("invalid mode")
    builder.iter.strategy("sync")
    before = list(builder.steps)
    with pytest.raises(ValueError, match="strategy"):
        builder.iter.strategy(mode)
    assert builder.steps == before
    value = builder.init_nodes(1)
    assert builder.message_pass(value).ordered is False


def test_strategy_cannot_change_inside_a_message_block():
    builder = AlgorithmBuilder("scope guard")
    builder.iter.strategy("sync")
    value = builder.init_nodes(1)
    with builder.message_pass(value) as messages:
        with pytest.raises(RuntimeError, match="inside message-pass blocks"):
            builder.iter.strategy("async")
        messages.apply(value)
    assert builder.message_pass(value).ordered is False
