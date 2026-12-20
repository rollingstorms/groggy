"""Message blocks select explicit results without recapturing imported producers."""

import warnings

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("choice", ["target", "import", "earlier", "last_apply"])
def test_explicit_apply_selects_value_and_keeps_preexisting_producers_outside_block(
    optimize, atomic, ordered, choice
):
    graph = Graph()
    graph.add_nodes(2)
    before = graph.read_view()
    builder = AlgorithmBuilder("explicit apply")
    target = builder.init_nodes(7)
    imported = builder.init_nodes(9007199254740993)
    prefix_ids = {node.id for node in builder.ir_graph.nodes}
    with builder.message_pass(target=target, ordered=ordered) as messages:
        earlier = target + 2
        if choice == "target":
            messages.apply(target)
            expected = 7
        elif choice == "import":
            messages.apply(imported)
            expected = 9007199254740993
        elif choice == "earlier":
            messages.apply(earlier)
            expected = 9
        else:
            messages.apply(earlier)
            messages.apply(imported)
            expected = 9007199254740993
        # The last computed expression must not override the explicit selection.
        target + 100
    block = next(n for n in builder.ir_graph.nodes if n.domain.value == "execution")
    assert not prefix_ids.intersection(row["id"] for row in block.body_nodes)
    ids = [node.id for node in builder.ir_graph.nodes] + [
        row["id"] for row in block.body_nodes
    ]
    assert len(ids) == len(set(ids))
    builder.attr.save("answer", target)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Pipeline validation:.*redefines variable"
        )
        graph.view().apply(
            builder.build(atomic=atomic, optimize=optimize), persist=True
        )
    assert [graph.get_node_attr(n, "answer") for n in range(2)] == [expected, expected]
    assert before.node_attr(0, "answer") is None


@pytest.mark.parametrize("optimize", [False, True])
def test_explicit_apply_imported_value_recovers_durably(tmp_path, optimize):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("durable explicit apply")
    target = builder.init_nodes(0)
    imported = builder.init_nodes(9007199254740993)
    with builder.message_pass(target=target) as messages:
        messages.apply(imported)
        target + 2
    builder.attr.save("answer", target)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Pipeline validation:.*redefines variable"
        )
        handle = builder.build(atomic=True, optimize=optimize)
    store = DurableGraph.create_from_graph(tmp_path / "apply.journal", graph)
    head = store.current_state_id
    Pipeline([handle]).run_durable(store)
    assert store.current_state_id == head + 1
    store.close()
    reopened = DurableGraph.open(tmp_path / "apply.journal")
    assert reopened.get_node_attr(1, "answer") == 9007199254740993
    reopened.close()


def test_apply_foreign_handle_rejects_before_capturing_or_allocating():
    builder = AlgorithmBuilder("owner")
    target = builder.init_nodes(1)
    other = AlgorithmBuilder("other").init_nodes(2)
    with builder.message_pass(target=target) as messages:
        before = builder._var_counter
        with pytest.raises(ValueError, match="owned"):
            messages.apply(other)
        assert not messages._applied
        assert messages.block_node.body_nodes == []
        assert builder._var_counter == before
        messages.apply(target)
