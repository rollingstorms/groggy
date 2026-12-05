import pytest

from groggy import BaseArray, Graph, NumArray


@pytest.mark.parametrize("bad", [None, True, "bad", 1.5, 1.0, float("nan")])
def test_neighbor_base_arrays_reject_every_noninteger_row_without_partial_results(bad):
    graph = Graph()
    nodes = graph.add_nodes(2)
    graph.add_edge(*nodes)
    head = graph.current_state_id
    with pytest.raises(TypeError, match="integer"):
        graph.neighbors(BaseArray([nodes[0], bad]))
    assert graph.current_state_id == head


@pytest.mark.parametrize("factory", [BaseArray, NumArray])
def test_neighbor_array_negative_ids_reject_before_unsigned_conversion(factory):
    graph = Graph()
    graph.add_nodes(2)
    head = graph.current_state_id
    with pytest.raises(ValueError, match="nonnegative"):
        graph.neighbors(factory([0, -1]))
    assert graph.current_state_id == head


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_integer_neighbor_array_inputs_preserve_all_selected_ids(dtype):
    graph = Graph()
    nodes = graph.add_nodes(3)
    graph.add_edge(nodes[0], nodes[1])
    head = graph.current_state_id
    result = graph.neighbors(NumArray(nodes[:2], dtype=dtype))
    assert result.shape == (2, 2)
    assert graph.current_state_id == head


def test_neighbor_array_unknown_ids_still_use_active_graph_validation():
    graph = Graph()
    graph.add_nodes(2)
    with pytest.raises(ValueError):
        graph.neighbors(BaseArray([0, 99]))
    assert graph.neighbors(BaseArray([])).shape == (0, 2)
    with pytest.raises(TypeError, match="integer"):
        graph.neighbors(NumArray([0.0, 1.0], dtype="float64"))
