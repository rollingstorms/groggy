"""Plan-local stage identity survives lowering, removal and repeated builds."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder
from groggy.builder.ir.graph import IRGraph
from groggy.builder.ir.nodes import CoreIRNode, ExecutionBlockNode
from groggy.builder.ir.optimizer import IROptimizer


def ids_by_output(builder):
    return {node.output: node.id for node in builder.ir_graph.nodes}


def test_stage_allocation_does_not_reuse_removed_or_explicit_ids():
    graph = IRGraph()
    graph.add_node(CoreIRNode("node_0", "constant", [], "old", value=1))
    first = graph.new_node_id()
    graph.add_node(CoreIRNode(first, "constant", [], "removed", value=2))
    graph.nodes.pop()
    graph.node_map.pop(first)
    graph.rebuild_var_tracking()
    second = graph.new_node_id()
    assert len({"node_0", first, second}) == 3
    graph.add_node(CoreIRNode(second, "constant", [], "new", value=3))
    before = graph.to_json()
    with pytest.raises(ValueError, match="Duplicate stage ID"):
        graph.add_node(CoreIRNode(second, "constant", [], "bad", value=4))
    assert graph.to_json() == before


def test_clone_preserves_retired_ids_and_owns_independent_node_metadata():
    graph = IRGraph()
    node_id = graph.new_node_id()
    graph.add_node(CoreIRNode(node_id, "constant", [], "value", value=1))
    reserved = graph.new_node_id()
    cloned = graph.clone()
    cloned.nodes[0].metadata["value"] = 2
    cloned.nodes[0].inputs.append("other")
    assert graph.nodes[0].metadata["value"] == 1
    assert graph.nodes[0].inputs == []
    assert cloned.new_node_id() not in {node_id, reserved}


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
def test_labels_and_stage_ids_survive_rebuild_and_execute_typed_values(
    optimize, atomic
):
    graph = Graph()
    graph.add_node()
    before = graph.read_view()
    builder = AlgorithmBuilder("stage identities")
    values = builder.init_nodes(default=7)
    result = values + 3
    assert builder.label_stage(result, "distances") is result
    original = ids_by_output(builder)
    builder.attach_as("answer", result)
    for _ in range(2):
        builder._rebuild_ir_from_steps()
        assert all(
            ids_by_output(builder)[key] == value for key, value in original.items()
        )
        stage = builder.ir_graph.get_defining_node(result.name)
        assert stage.metadata["stage_label"] == "distances"
        rows = builder.ir_graph.to_steps()
        assert (
            next(row for row in rows if row.get("output") == result.name)["stage_id"]
            == stage.id
        )
        graph.view().apply(
            builder.build(optimize=optimize, atomic=atomic), persist=True
        )
        assert graph.get_node_attr(0, "answer") == 10
        assert isinstance(graph.get_node_attr(0, "answer"), int)
    assert before.node_attr(0, "answer") is None
    old_ids = {node.id for node in builder.ir_graph.nodes}
    appended = builder.constant(9)
    assert builder.ir_graph.get_defining_node(appended.name).id not in old_ids


def test_reordered_and_imported_steps_keep_identity_without_allocator_collision():
    builder = AlgorithmBuilder("imported stages")
    builder.steps = [
        {"type": "constant", "output": "unnamed", "value": 1},
        {"type": "constant", "output": "imported", "value": 2, "stage_id": "node_0"},
    ]
    builder._rebuild_ir_from_steps()
    original = ids_by_output(builder)
    assert original["imported"] == "node_0"
    assert original["unnamed"] != "node_0"
    builder.steps.reverse()
    builder._rebuild_ir_from_steps()
    assert ids_by_output(builder) == original


@pytest.mark.parametrize("bad", ["", 7, False, [], {}])
def test_invalid_imported_stage_ids_fail_before_replacing_ir(bad):
    builder = AlgorithmBuilder("bad stage")
    builder.constant(1)
    original = builder.ir_graph
    builder.steps[0]["stage_id"] = bad
    with pytest.raises(ValueError, match="stage_id"):
        builder._rebuild_ir_from_steps()
    assert builder.ir_graph is original


def test_labels_do_not_change_cse_semantics_or_rename_runtime_outputs():
    graph = IRGraph()
    graph.add_node(
        CoreIRNode("first", "constant", [], "a", value=1, stage_label="left")
    )
    graph.add_node(
        CoreIRNode("second", "constant", [], "b", value=1, stage_label="right")
    )
    graph.add_node(CoreIRNode("sum", "add", ["a", "b"], "answer"))
    assert IROptimizer(graph).common_subexpression_elimination()
    assert graph.get_node("sum").inputs == ["a", "a"]
    assert [node.id for node in graph.nodes] == ["first", "second", "sum"]


def test_label_validation_leaves_plan_unchanged():
    builder = AlgorithmBuilder("labels")
    value = builder.constant(1)
    before = builder.ir_graph.to_json()
    with pytest.raises(ValueError, match="nonempty"):
        builder.label_stage(value, " ")
    other = AlgorithmBuilder("other")
    with pytest.raises(ValueError, match="owned"):
        builder.label_stage(other.constant(2), "wrong")
    assert builder.ir_graph.to_json() == before


@pytest.mark.parametrize("optimize", [False, True])
def test_nested_loop_ids_and_labels_survive_compilation_and_durable_recovery(
    tmp_path, optimize
):
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("labelled loop")
    values = builder.init_nodes(default=0)
    with builder.iterate(2):
        update = values + 1
        # A readable label may match a variable; it must not be rebound as one.
        builder.label_stage(update, values.name)
        builder.var("accumulator", update)
    loop = next(step for step in builder.steps if step["type"] == "iter.loop")
    body_before = [
        (row.get("stage_id"), row.get("stage_label")) for row in loop["body"]
    ]
    assert any(label == values.name for _, label in body_before)
    builder.attach_as("answer", builder.variables["accumulator"])
    ids = ids_by_output(builder)
    algorithm = builder.build(atomic=True, optimize=optimize)
    assert ids_by_output(builder) == ids
    assert [
        (row.get("stage_id"), row.get("stage_label")) for row in loop["body"]
    ] == body_before
    path = tmp_path / "labelled.journal"
    store = DurableGraph.create_from_graph(path, graph)
    Pipeline([algorithm]).run_durable(store)
    assert store.get_node_attr(0, "answer") == 2
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.get_node_attr(0, "answer") == 2
    reopened.close()


def test_message_block_and_body_keep_distinct_ids_after_capture_and_rebuild():
    builder = AlgorithmBuilder("captured stages")
    values = builder.init_nodes(default=1)
    with builder.message_pass(target=values, include_self=True) as messages:
        update = builder.core.mode(messages.pull(values), tie_break="lowest")
        builder.label_stage(update, "majority")
        messages.apply(update)
    block = next(
        node for node in builder.ir_graph.nodes if node.domain.value == "execution"
    )
    body_ids = {node["id"] for node in block.body_nodes}
    original_id = block.id
    next_value = builder.constant(2)
    assert builder.ir_graph.get_defining_node(next_value.name).id not in body_ids | {
        original_id
    }
    builder._rebuild_ir_from_steps()
    rebuilt = builder.ir_graph.get_node(original_id)
    assert rebuilt is not None
    assert {node["id"] for node in rebuilt.body_nodes} == body_ids
    assert any(
        node["metadata"].get("stage_label") == "majority" for node in rebuilt.body_nodes
    )


def test_optimizer_generated_stages_use_shared_allocator():
    graph = IRGraph()
    graph.add_node(CoreIRNode("bcast_0", "constant", [], "scalar", value=2))
    graph.add_node(CoreIRNode("target", "add", ["map", "scalar"], "result"))
    inserted = IROptimizer(graph)._ensure_node_map(
        "scalar", "map", graph.get_node("target")
    )
    node = next(node for node in graph.nodes if node.output == inserted)
    assert node.id != "bcast_0"
    assert len({node.id for node in graph.nodes}) == len(graph.nodes)
    assert graph.get_node("bcast_0").output == "scalar"


def test_duplicate_imported_stage_ids_reject_without_replacing_ir():
    builder = AlgorithmBuilder("duplicates")
    builder.constant(1)
    builder.constant(2)
    original = builder.ir_graph
    builder.steps[1]["stage_id"] = builder.steps[0]["stage_id"]
    with pytest.raises(ValueError, match="Duplicate stage ID"):
        builder._rebuild_ir_from_steps()
    assert builder.ir_graph is original


@pytest.mark.parametrize("optimize", [False, True])
def test_labels_work_for_step_first_facade_values(optimize):
    graph = Graph()
    graph.add_node(score=1.0000000000000002)
    builder = AlgorithmBuilder("labelled property")
    value = builder.load_attr("score")
    assert builder.label_stage(value, "original score") is value
    node = builder.ir_graph.get_defining_node(value.name)
    stage_id = node.id
    builder.attach_as("copy", value)
    graph.view().apply(builder.build(optimize=optimize), persist=True)
    assert (
        builder.ir_graph.get_node(stage_id).metadata["stage_label"] == "original score"
    )
    assert graph.get_node_attr(0, "copy") == 1.0000000000000002


def test_legacy_only_builder_and_undefined_value_have_explicit_label_errors():
    legacy = AlgorithmBuilder("legacy", use_ir=False)
    with pytest.raises(ValueError, match="IR builder"):
        legacy.label_stage(legacy.constant(1), "unsupported")
    builder = AlgorithmBuilder("undefined")
    with pytest.raises(ValueError, match="producing"):
        builder.label_stage(builder.auto_var(), "undefined")


def test_nested_step_first_stages_get_stable_unique_ids_and_reserve_imported_ids():
    builder = AlgorithmBuilder("nested imported stages")
    builder.steps = [
        {"type": "constant", "output": "root", "value": 0},
        {
            "type": "iter.loop",
            "iterations": 2,
            "body": [
                {"type": "load_attr", "attr_name": "score", "output": "value"},
                {
                    "type": "iter.loop",
                    "iterations": 2,
                    "body": [
                        {
                            "type": "constant",
                            "output": "inner",
                            "value": 2,
                            "stage_id": "node_0",
                        }
                    ],
                },
            ],
        },
    ]
    builder._rebuild_ir_from_steps()
    root, loop = builder.steps
    loaded, nested = loop["body"]
    inner = nested["body"][0]
    original = [row["stage_id"] for row in [root, loop, loaded, nested, inner]]
    assert len(set(original)) == 5
    assert inner["stage_id"] == "node_0"
    builder._rebuild_ir_from_steps()
    assert [row["stage_id"] for row in [root, loop, loaded, nested, inner]] == original
    builder.steps.append({"type": "constant", "output": "last", "value": 9})
    builder._rebuild_ir_from_steps()
    assert builder.steps[-1]["stage_id"] not in original


def test_duplicate_nested_identity_rejects_before_assigning_missing_ids():
    builder = AlgorithmBuilder("duplicate nested")
    builder.steps = [
        {"type": "constant", "value": 0, "output": "root"},
        {
            "type": "iter.loop",
            "stage_id": "reused",
            "iterations": 2,
            "body": [
                {
                    "type": "constant",
                    "stage_id": "reused",
                    "value": 1,
                    "output": "inner",
                }
            ],
        },
    ]
    original = builder.ir_graph
    with pytest.raises(ValueError, match="Duplicate stage ID"):
        builder._rebuild_ir_from_steps()
    assert builder.ir_graph is original
    assert "stage_id" not in builder.steps[0]


@pytest.mark.parametrize("sampler", [False, True])
def test_unoptimized_build_assigns_ids_to_step_first_stages_and_preserves_them(sampler):
    builder = AlgorithmBuilder("unoptimized metadata")
    value = builder.load_attr("score")
    builder.attach_as("copy", value)
    build = builder.build_sampler if sampler else builder.build
    first = build(validate=False, optimize=False)
    original = [row["stage_id"] for row in first.steps]
    assert len(original) == len(set(original))
    second = build(validate=False, optimize=False)
    assert [row["stage_id"] for row in second.steps] == original


def test_expanded_block_inspection_preserves_body_stage_ids_and_labels():
    builder = AlgorithmBuilder("expanded metadata")
    values = builder.init_nodes(1)
    with builder.message_pass(target=values) as messages:
        update = builder.core.mode(messages.pull(values), tie_break="lowest")
        builder.label_stage(update, "majority")
        messages.apply(update)
    block = next(
        node for node in builder.ir_graph.nodes if node.domain.value == "execution"
    )
    expanded = builder.ir_graph.to_steps(expand_blocks=True)
    by_id = {row["stage_id"]: row for row in expanded}
    for node in block.body_nodes:
        assert node["id"] in by_id
        if "stage_label" in node["metadata"]:
            assert by_id[node["id"]]["stage_label"] == node["metadata"]["stage_label"]


def test_raw_legacy_block_inspection_does_not_require_unsupplied_ids():
    block = ExecutionBlockNode("block", "message_pass", "target")
    block.metadata["body_nodes"] = [
        {
            "domain": "core",
            "op_type": "constant",
            "output": "value",
            "metadata": {"value": 7},
        }
    ]
    assert block.expand_to_steps() == [
        {"type": "core.constant", "output": "value", "value": 7}
    ]
