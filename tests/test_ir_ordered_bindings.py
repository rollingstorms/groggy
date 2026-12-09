"""IR consumers resolve each read against its preceding immutable binding."""

from groggy.builder.ir.batch import BatchPlanGenerator
from groggy.builder.ir.graph import IRGraph
from groggy.builder.ir.nodes import AttrIRNode, CoreIRNode
from groggy.builder.ir.optimizer import IROptimizer
from groggy.builder.ir.parallel import ParallelAnalyzer


def inplace():
    graph = IRGraph("ordered bindings")
    graph.add_node(CoreIRNode("initial", "init_nodes", [], "x", value=2))
    graph.add_node(CoreIRNode("update", "add", ["x", "x"], "x"))
    graph.add_node(AttrIRNode("save", "attach", ["x"], None, attr="answer"))
    return graph


def test_in_place_read_uses_preceding_definition_and_keeps_initializer_live():
    graph = inplace()
    assert [n.id for n in graph.get_dependencies(graph.node_map["update"])] == [
        "initial"
    ]
    assert [n.id for n in graph.get_dependencies(graph.node_map["save"])] == ["update"]
    assert [n.id for n in graph.get_dependents(graph.node_map["initial"])] == ["update"]
    IROptimizer(graph).optimize(passes=["dce"])
    assert [n.id for n in graph.nodes] == ["initial", "update", "save"]
    assert BatchPlanGenerator(graph).generate().execution_order == [
        "initial",
        "update",
        "save",
    ]
    assert [g.node_ids for g in ParallelAnalyzer(graph).analyze().groups] == [
        ["initial"],
        ["update"],
        ["save"],
    ]


def test_parallel_bindings_preserve_reads_before_writes_and_write_order():
    graph = IRGraph("binding hazards")
    graph.add_node(CoreIRNode("first", "init_nodes", [], "x", value=2))
    graph.add_node(CoreIRNode("capture", "add", ["x", "x"], "saved"))
    graph.add_node(CoreIRNode("replace", "init_nodes", [], "x", value=9))
    graph.add_node(CoreIRNode("last", "add", ["x", "x"], "answer"))
    assert [g.node_ids for g in ParallelAnalyzer(graph).analyze().groups] == [
        ["first"],
        ["capture"],
        ["replace"],
        ["last"],
    ]
    assert [n.id for n in graph.get_dependencies(graph.node_map["capture"])] == [
        "first"
    ]
    assert [n.id for n in graph.get_dependencies(graph.node_map["replace"])] == []


def test_eliminating_overwritten_dead_definition_keeps_indexes_of_live_definition():
    graph = IRGraph("overwritten unused binding")
    graph.add_node(CoreIRNode("dead", "init_nodes", [], "x", value=2))
    graph.add_node(CoreIRNode("live", "init_nodes", [], "x", value=9))
    graph.add_node(AttrIRNode("save", "attach", ["x"], None, attr="answer"))
    assert IROptimizer(graph).optimize(passes=["dce"])
    assert [n.id for n in graph.nodes] == ["live", "save"]
    assert graph.get_defining_node("x").id == "live"
    assert [n.id for n in graph.get_using_nodes("x")] == ["save"]


def test_dataflow_analysis_follows_specific_bindings_through_in_place_updates():
    from groggy.builder.ir.analysis import DataflowAnalyzer

    graph = inplace()
    analysis = DataflowAnalyzer(graph).analyze()
    assert [node.id for node in analysis.critical_path] == ["initial", "update", "save"]
    assert "x" in analysis.liveness["initial"].live_out


def test_parallel_groups_match_recorded_execution_for_short_rebinding_programs():
    from itertools import product

    operations = [
        ("init_nodes", [], "x", 1),
        ("init_nodes", [], "x", 9),
        ("add", ["x", "x"], "x", None),
        ("add", ["x", "x"], "y", None),
        ("add", ["y", "y"], "x", None),
    ]
    for sequence in product(operations, repeat=4):
        graph = IRGraph("independent binding oracle")
        recorded = {"x": 2, "y": 3}
        for index, (kind, inputs, output, value) in enumerate(sequence):
            graph.add_node(CoreIRNode(str(index), kind, inputs, output, value=value))
            recorded[output] = (
                value
                if kind == "init_nodes"
                else sum(recorded[name] for name in inputs)
            )
        plan = ParallelAnalyzer(graph).analyze()
        grouped = {"x": 2, "y": 3}
        visited = []
        for group in plan.groups:
            updates = {}
            for identity in group.node_ids:
                node = graph.node_map[identity]
                assert node.output not in updates
                updates[node.output] = (
                    node.metadata["value"]
                    if node.op_type == "init_nodes"
                    else sum(grouped[name] for name in node.inputs)
                )
                visited.append(identity)
            grouped.update(updates)
        assert grouped == recorded, sequence
        assert sorted(visited) == ["0", "1", "2", "3"]
        assert plan.sequential_plan.execution_order == ["0", "1", "2", "3"]
