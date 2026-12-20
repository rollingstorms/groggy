"""Property summaries stay metadata-only; native logical identity owns uniqueness."""

import pytest

from groggy import BaseArray, Graph


@pytest.mark.parametrize(
    "values,counts,unique",
    [
        ([], (0, 0, 0, 0), []),
        ([None, None], (2, 0, 2, 1), [None]),
        ([None, 2, 2, False, "", None], (6, 4, 2, 4), [None, 2, False, ""]),
    ],
)
def test_property_summary_fields_and_unique_first_occurrences(values, counts, unique):
    array = BaseArray(values)
    summary = array.describe()
    assert set(summary) == {"count", "non_null", "null", "unique", "dtype"}
    assert tuple(summary[k] for k in ["count", "non_null", "null", "unique"]) == counts
    assert summary["dtype"] == array.dtype()
    assert array.unique().to_list() == unique
    assert array.to_list() == values


def test_property_summary_is_not_a_numeric_summary_or_graph_publication():
    graph = Graph()
    graph.add_nodes([{"x": None}, {"x": 3}, {"x": 3}])
    array = graph.nodes.table()["x"]
    head = graph.current_state_id
    result = array.describe()
    assert result["count"] == 3 and result["unique"] == 2
    assert "sum" not in result
    assert graph.current_state_id == head
