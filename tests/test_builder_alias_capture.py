"""Public builder aliases capture immutable values before later mutations."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("value", [9007199254740993, "category", None, [1, 2, 3]])
def test_builder_alias_keeps_original_value_after_in_place_update(
    tmp_path, use_ir, optimize, durable, value
):
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("retained alias", use_ir=use_ir)
    original = builder.init_nodes(value)
    saved = builder.var("saved", original)
    replacement = builder.init_nodes(9)
    builder.core.update_in_place(replacement, original)
    builder.attach_as("saved", saved)
    builder.attach_as("updated", original)
    algorithm = builder.build(optimize=optimize, atomic=True)
    if durable:
        path = tmp_path / "aliases.journal"
        store = DurableGraph.create_from_graph(path, graph)
        result = Pipeline([algorithm]).run_durable(store)
        assert result.node_attr(0, "saved") == value
        assert result.node_attr(0, "updated") == 9
        store.close()
        reopened = DurableGraph.open(path)
        assert reopened.read_view().node_attr(0, "saved") == value
        reopened.close()
    else:
        graph.view().apply(algorithm, persist=True)
        assert graph.get_node_attr(0, "saved") == value
        assert graph.get_node_attr(0, "updated") == 9


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_default_builder_alias_preserves_statement_order_with_optimization(
    use_ir, optimize
):
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("ordinary alias", use_ir=use_ir)
    original = builder.init_nodes(2)
    saved = builder.var("saved", original)
    builder.core.update_in_place(builder.init_nodes(9), original)
    builder.attach_as("saved", saved)
    graph.view().apply(builder.build(optimize=optimize), persist=True)
    assert graph.get_node_attr(0, "saved") == 2


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("factor", [4, 4.0])
def test_aliases_are_real_bindings_available_to_ordinary_and_compiled_loop_imports(
    tmp_path, durable, factor
):
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("import alias")
    saved = builder.var("saved", builder.init_nodes(3))
    with builder.iterate(2):
        answer = builder.var("answer", builder.core.mul(saved, factor))
    builder.attach_as("answer", answer)
    algorithm = builder.build(atomic=True)
    if durable:
        store = DurableGraph.create_from_graph(tmp_path / "import.journal", graph)
        assert Pipeline([algorithm]).run_durable(store).node_attr(0, "answer") == 12
        store.close()
    else:
        graph.view().apply(algorithm, persist=True)
        assert graph.get_node_attr(0, "answer") == 12


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("durable", [False, True])
def test_sampler_builder_alias_keeps_original_value_in_emitted_views(
    tmp_path, use_ir, optimize, durable
):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("sampler alias", use_ir=use_ir)
    original = builder.init_nodes(2)
    saved = builder.var("saved", original)
    builder.core.update_in_place(builder.init_nodes(9), original)
    builder.attach_as("saved", saved)
    builder.emit_subgraphs(builder.iterate_nodes())
    sampler = builder.build_sampler(optimize=optimize, atomic=True)
    if durable:
        store = DurableGraph.create_from_graph(tmp_path / "sampler.journal", graph)
        samples = sampler.run_durable(store)
        assert [s.node_attr(i, "saved") for s, i in zip(samples, (0, 1))] == [2, 2]
        store.close()
        # Emitted immutable values remain readable after the durable owner closes.
        assert samples[0].node_attr(0, "saved") == 2
    else:
        samples = graph.view().sample(sampler)
        assert [graph.get_node_attr(i, "saved") for i in (0, 1)] == [2, 2]
        assert len(samples) == 2


@pytest.mark.parametrize("missing", ["source", "target"])
def test_malformed_builder_alias_rejects_before_atomic_prefix(missing):
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("bad alias")
    builder.attach_as("marker", builder.init_nodes(1))
    alias = {"type": "alias", "source": "nodes_0", "target": "copy"}
    del alias[missing]
    builder.steps.append(alias)
    head = graph.current_state_id
    with pytest.raises(RuntimeError):
        graph.view().apply(builder.build(validate=False, atomic=True), persist=True)
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "marker") is None


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("nested_loop", [False, True])
def test_foreach_builder_aliases_share_ordered_native_capture(
    tmp_path, use_ir, durable, nested_loop
):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("child aliases", use_ir=use_ir)

    def body(child):
        original = child.init_nodes(2)
        saved = child.var("saved", original)
        child.core.update_in_place(child.init_nodes(9), original)
        if nested_loop:
            with child.iterate(2):
                answer = child.var("answer", child.core.mul(saved, 3))
            child.attach_as("saved", answer)
        else:
            child.attach_as("saved", saved)
        return saved

    children = builder.each(builder.iterate_nodes(), body)
    builder.emit_subgraphs(children)
    sampler = builder.build_sampler(atomic=True)
    expected = 6 if nested_loop else 2
    if durable:
        path = tmp_path / "children.journal"
        store = DurableGraph.create_from_graph(path, graph)
        head = store.current_state_id
        samples = sampler.run_durable(store)
        assert store.current_state_id == head + 1
        assert [s.node_attr(i, "saved") for s, i in zip(samples, (0, 1))] == [
            expected
        ] * 2
        store.close()
        reopened = DurableGraph.open(path)
        assert [reopened.read_view().node_attr(i, "saved") for i in (0, 1)] == [
            expected
        ] * 2
        reopened.close()
    else:
        head = graph.current_state_id
        samples = graph.view().sample(sampler)
        assert graph.current_state_id == head + 1
        assert [graph.get_node_attr(i, "saved") for i in (0, 1)] == [expected] * 2
        assert len(samples) == 2
