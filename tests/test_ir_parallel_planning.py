"""Repeated planning derives fresh groups while retained plans stay independent."""

from groggy.builder.ir.graph import IRGraph
from groggy.builder.ir.nodes import CoreIRNode
from groggy.builder.ir.parallel import ParallelAnalyzer


def fixture():
    graph = IRGraph("repeatable planning")
    graph.add_node(CoreIRNode("initial", "init_nodes", [], "x", value=1))
    graph.add_node(CoreIRNode("double", "add", ["x", "x"], "y"))
    return graph


def groups(plan):
    return [group.node_ids for group in plan.groups]


def test_reusing_analyzer_does_not_duplicate_groups_or_dependencies():
    analyzer = ParallelAnalyzer(fixture())
    first = analyzer.analyze()
    second = analyzer.analyze()
    assert groups(first) == groups(second) == [["initial"], ["double"]]
    assert [group.depends_on for group in second.groups] == [set(), {0}]
    assert second.sequential_plan.execution_order == ["initial", "double"]
    assert first.to_json() == second.to_json()


def test_reanalysis_uses_current_graph_without_mutating_prior_plan():
    graph = fixture()
    analyzer = ParallelAnalyzer(graph)
    first = analyzer.analyze()
    graph.add_node(CoreIRNode("finish", "add", ["y", "y"], "z"))
    revised = analyzer.analyze()
    assert groups(revised) == [["initial"], ["double"], ["finish"]]
    assert revised.sequential_plan.execution_order == ["initial", "double", "finish"]
    assert groups(first) == [["initial"], ["double"]]
    assert first.sequential_plan.execution_order == ["initial", "double"]
