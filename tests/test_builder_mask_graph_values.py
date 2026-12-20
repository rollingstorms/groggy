"""Mask-selected builder outputs are pinned GraphViews, not mutable graph clones."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder, GraphValueHandle, step_pipeline


def fixture():
    graph = Graph(directed=True)
    graph.add_nodes(
        [{"x": 9007199254740993}, {}, {"x": None}, {}, {"x": 1.0000000001}, {}]
    )
    graph.remove_nodes([1, 3])
    graph.add_edges([(0, 2), (0, 2), (2, 4), (4, 4), (4, 5)])
    return graph


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("persist", [False, True])
def test_mask_graph_preserves_selected_edges_and_frozen_values(
    use_ir, optimize, atomic, persist
):
    graph = fixture()
    selected = graph.induced_subgraph([0, 2, 4])
    builder = AlgorithmBuilder("masked graph", use_ir=use_ir)
    mask = builder.init_nodes(1)
    sub = builder.graph_ops.subgraph(mask)
    assert isinstance(sub, GraphValueHandle)
    sub.emit("chosen")
    head = graph.current_state_id
    _, profile = selected.apply(
        builder.build(atomic=atomic, optimize=optimize),
        persist=persist,
        return_profile=True,
    )
    view = profile["outputs"]["chosen"]
    assert view.node_ids == [0, 2, 4]
    assert view.edge_ids == [0, 1, 2, 3]
    assert view.node_attr(0, "x") == 9007199254740993
    assert view.node_attr(2, "x") is None
    assert view.node_attr(4, "x") == 1.0000000001
    assert graph.current_state_id == head
    graph.set_node_attr(0, "x", -1)
    graph.remove_node(2)
    assert view.node_attr(0, "x") == 9007199254740993
    assert view.edge_endpoints(1) == (0, 2)
    del selected, graph
    assert view.node_ids == [0, 2, 4]


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_explicit_captures_exclude_pending_writes_unless_staged(use_ir, optimize):
    graph = fixture()
    builder = AlgorithmBuilder("capture phases", use_ir=use_ir)
    builder.graph_ops.capture().emit("before")
    builder.attr.save("x", builder.init_nodes(7))
    mask = builder.init_nodes(1)
    builder.graph_ops.subgraph(mask).emit("accepted")
    pin = builder.graph_ops.capture(staged=True)
    builder.graph_ops.subgraph(mask, source=pin).emit("pending")
    builder.attr.save("x", builder.init_nodes(9))
    head = graph.current_state_id
    _, profile = graph.apply(
        builder.build(atomic=True, optimize=optimize), persist=True, return_profile=True
    )
    assert graph.current_state_id == head + 1
    outputs = profile["outputs"]
    assert outputs["before"].node_attr(0, "x") == 9007199254740993
    assert outputs["accepted"].node_attr(0, "x") == 9007199254740993
    assert outputs["pending"].node_attr(0, "x") == 7
    assert graph.get_node_attr(0, "x") == 9


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_mask_composition_and_nested_selections_keep_exact_domains(use_ir, optimize):
    graph = fixture()
    builder = AlgorithmBuilder("composed masks", use_ir=use_ir)
    values = builder.attr.load("x", default=0)
    # Existing loaders keep null values; use an all-numeric fixture here.
    graph.set_node_attr(2, "x", 2)
    sub = builder.graph_ops.subgraph((values > 1) & (values < 100))
    builder.graph_ops.subgraph(values > 0, source=sub).emit("invalid")
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError), match="outside active selection"):
        graph.apply(builder.build(atomic=True, optimize=optimize), persist=True)
    assert graph.current_state_id == head


@pytest.mark.parametrize("selected", [False, True])
def test_empty_masks_and_empty_graphs_emit_empty_graph_values(selected):
    graph = Graph()
    if selected:
        graph.add_nodes(3)
    builder = AlgorithmBuilder("empty graph value")
    builder.graph_ops.subgraph(builder.init_nodes(0)).emit()
    head = graph.current_state_id
    _, profile = graph.apply(
        builder.build(atomic=True), persist=False, return_profile=True
    )
    assert profile["outputs"]["graph"].node_ids == []
    assert profile["outputs"]["graph"].edge_ids == []
    assert graph.current_state_id == head


@pytest.mark.parametrize("bad", [2, -1, True, "1", None])
def test_invalid_runtime_masks_roll_back_earlier_staged_writes(bad):
    graph = fixture()
    graph.set_node_attr(0, "mask", bad)
    builder = AlgorithmBuilder("bad mask")
    builder.attr.save("changed", builder.init_nodes(7))
    builder.graph_ops.subgraph(builder.attr.load("mask", default=0)).emit()
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError), match="numeric 0/1"):
        graph.apply(builder.build(atomic=True), persist=True)
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "changed") is None


def test_wrong_handle_and_message_block_rejection_do_not_record_stages():
    builder = AlgorithmBuilder("owner")
    other = AlgorithmBuilder("foreign")
    mask = builder.init_nodes(1)
    foreign_mask = other.init_nodes(1)
    foreign_graph = other.graph_ops.capture()
    before = list(builder.steps)
    for value, source in [(foreign_mask, None), (mask, foreign_graph), (mask, mask)]:
        with pytest.raises(ValueError, match="owned by this builder"):
            builder.graph_ops.subgraph(value, source=source)
        assert builder.steps == before
    with builder.message_pass(mask) as messages:
        with pytest.raises(RuntimeError, match="inside message-pass blocks"):
            builder.graph_ops.subgraph(mask)
        messages.apply(mask)
    with pytest.raises(ValueError, match="nonempty"):
        foreign_graph.emit("")


@pytest.mark.parametrize("optimize", [False, True])
def test_durable_nested_graph_outputs_survive_close_without_journal_writes(
    tmp_path, optimize
):
    graph = fixture()
    builder = AlgorithmBuilder("durable graph result")
    with builder.iterate(2):
        with builder.iterate(2):
            builder.graph_ops.subgraph(builder.init_nodes(1)).emit("frozen")
    path = tmp_path / "mask.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = store.current_state_id
    before = path.read_bytes()
    result = Pipeline([builder.build(atomic=True, optimize=optimize)]).run_durable(
        store, return_profile=True
    )
    # Pipeline returns its report directly for a durable owner.
    _, profile = result
    outputs = profile["outputs"]
    view = outputs["frozen"]
    assert view.edge_ids == [0, 1, 2, 3, 4]
    assert store.current_state_id == head
    assert path.read_bytes() == before
    store.close()
    assert view.node_attr(0, "x") == 9007199254740993


@pytest.mark.parametrize("directed", [False, True])
def test_masks_compose_and_nested_graph_sources_are_usable(directed):
    graph = Graph(directed=directed)
    graph.add_nodes([{"score": 3}, {"score": 1}, {"score": 4}])
    graph.add_edges([(0, 2), (0, 2), (2, 2), (0, 1)])
    builder = AlgorithmBuilder("composed graph source")
    mask = (builder.attr.load("score") > 2) | (builder.attr.load("score") < 0)
    whole = builder.graph_ops.subgraph(builder.init_nodes(1))
    builder.graph_ops.subgraph(mask, source=whole).emit("subset")
    _, profile = graph.apply(
        builder.build(atomic=True), persist=False, return_profile=True
    )
    view = profile["outputs"]["subset"]
    assert view.node_ids == [0, 2]
    assert view.edge_ids == [0, 1, 2]


def test_explicit_staged_mask_graph_contains_provisional_nodes_and_edges():
    graph = Graph()
    graph.add_node()
    stage = lambda kind, **params: {"id": kind, "params": params}
    steps = [
        stage("graph.capture", output="accepted"),
        stage("graph.add_nodes", count=2, output="created"),
        stage(
            "graph.add_edges",
            edges=[[0, {"added": 0}], [{"added": 0}, {"added": 1}]],
            output="edges",
        ),
        stage("graph.capture_staged", output="pending"),
        stage("core.init_nodes", value=1, target="mask"),
        stage("graph.select_mask", source="pending", mask="mask", output="subset"),
        stage("graph.emit", source="subset", name="subset"),
        stage("graph.emit", source="accepted", name="accepted"),
    ]
    head = graph.current_state_id
    _, profile = graph.apply(
        step_pipeline("pending mask", steps, atomic=True),
        persist=True,
        return_profile=True,
    )
    assert graph.current_state_id == head + 1
    assert profile["outputs"]["accepted"].node_ids == [0]
    assert profile["outputs"]["subset"].node_ids == [0, 1, 2]
    assert profile["outputs"]["subset"].edge_ids == [0, 1]


@pytest.mark.parametrize("atomic,persist", [(False, True), (True, False)])
def test_staged_capture_keeps_existing_execution_mode_guard(atomic, persist):
    graph = fixture()
    builder = AlgorithmBuilder("guarded staged capture")
    builder.graph_ops.capture(staged=True).emit()
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError), match="atomic|persistent|persist"):
        graph.apply(builder.build(atomic=atomic), persist=persist)
    assert graph.current_state_id == head
