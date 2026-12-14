"""Value counts ignore explicit Null; meta composition still counts selected rows."""

import os

import pytest

from groggy import BaseArray, BaseTable, DurableGraph, Graph, NumArray


@pytest.mark.parametrize(
    "values, expected",
    [([], 0), ([None, None], 0), ([None, 3, None], 1), ([False, 0, "", None], 3)],
)
def test_array_and_grouped_table_count_only_non_null_cells(values, expected):
    assert BaseArray(values).count() == expected
    table = BaseTable.from_dict({"group": [1] * len(values), "value": values})
    for method in ["group_by", "groupby"]:
        counts = getattr(table, method)("group").agg({"value": "count"})
        result = counts["value"]
        if hasattr(result, "to_list"):
            result = result.to_list()
        else:
            result = [result]
        assert result == ([expected] if values else [])


@pytest.mark.parametrize("manual", [False, True])
def test_meta_count_uses_pinned_non_null_values_and_preserves_absence(manual):
    graph = Graph(manual=manual)
    graph.add_nodes(
        [{"value": None, "all_null": None}, {"value": 3, "all_null": None}, {}]
    )
    graph.commit("source", "test")
    meta = graph.induced_subgraph([0, 1, 2]).collapse(edge_strategy="drop_all")
    graph.commit("meta", "test")
    graph.set_node_attr(0, "value", 100)
    graph.commit("later source edit", "test")
    before = graph.current_state_id
    prior = graph.read_view()
    meta.re_aggregate({"value": "count", "all_null": "count", "absent": "count"})
    assert graph.current_state_id == before + int(not manual)
    assert graph.has_uncommitted_changes() is manual
    assert graph.get_node_attr(meta.id, "value") == 1
    assert graph.get_node_attr(meta.id, "all_null") == 0
    assert graph.get_node_attr(meta.id, "absent") is None
    assert prior.node_attr(meta.id, "value") is None
    assert prior.node_attr(meta.id, "all_null") is None
    assert meta.expand().get_node_attribute(0, "value") is None
    if manual:
        graph.commit("count", "test")
    assert graph.current_state_id == before + 1
    head = graph.current_state_id
    meta.re_aggregate({"absent": "count"})
    assert graph.current_state_id == head


def test_meta_composition_count_keeps_its_selected_node_contract():
    graph = Graph()
    graph.add_nodes([{"value": None}, {"value": 3}, {}])
    meta = graph.induced_subgraph([0, 1, 2]).collapse(
        node_aggs={"size": "count"}, edge_strategy="drop_all"
    )
    assert graph.get_node_attr(meta.id, "size") == 3
    meta.re_aggregate({"value": "count"})
    assert graph.get_node_attr(meta.id, "value") == 1
    assert graph.get_node_attr(meta.id, "size") == 3


def test_corrected_meta_results_recover_in_durable_baseline_and_backup(tmp_path):
    graph = Graph()
    graph.add_nodes([{"value": None, "all_null": None}, {"value": 3, "all_null": None}])
    meta = graph.induced_subgraph([0, 1]).collapse(edge_strategy="drop_all")
    # Previously accepted counters remain historical data; only explicit computation changes them.
    graph.set_node_attr(meta.id, "value", 2)
    graph.set_node_attr(meta.id, "all_null", 2)
    legacy_head = graph.current_state_id
    legacy = graph.read_view()
    meta.re_aggregate({"value": "count", "all_null": "count"})
    assert legacy.node_attr(meta.id, "value") == 2
    assert legacy.node_attr(meta.id, "all_null") == 2
    head = graph.current_state_id
    assert head == legacy_head + 1
    path = tmp_path / "count.ggj"
    backup = tmp_path / "backup.ggj"
    with DurableGraph.create_from_graph(path, graph) as store:
        if os.name == "posix":
            store.checkpoint_storage(expected_state=head)
        store.backup(backup)
    for file in [path, backup]:
        with DurableGraph.open(file) as store:
            assert store.current_state_id == head
            assert store.get_node_attr(meta.id, "value") == 1
            assert store.get_node_attr(meta.id, "all_null") == 0
            historical = store.snapshot_at_commit(legacy_head)
            assert historical.node_attr(meta.id, "value").value == 2
            assert historical.node_attr(meta.id, "all_null").value == 2


@pytest.mark.parametrize(
    "dtype, values, expected",
    [
        ("float32", [-0.0, 0.0], 1),
        ("float64", [-0.0, 0.0], 1),
        ("float32", [float("nan"), float("nan"), -0.0, 0.0, 2.0], 3),
        ("float64", [float("nan"), float("nan"), -0.0, 0.0, 2.0], 3),
        ("float32", [], 0),
        ("float64", [], 0),
        ("int32", [1, 1, 0, -1], 3),
        ("int64", [2**63 - 1, 2**63 - 2, 2**63 - 1], 2),
        ("bool", [False, False, True], 2),
    ],
)
def test_typed_unique_count_shares_native_value_equality(dtype, values, expected):
    array = NumArray(values, dtype=dtype)
    unique = array.unique()
    assert array.nunique() == len(unique) == expected
    assert unique.dtype == dtype
    assert array.count() == len(values)
