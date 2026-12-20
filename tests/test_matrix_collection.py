import numpy as np
import pytest

from groggy import GraphMatrix
from groggy._groggy import MatrixArray


def matrix(values):
    values = np.asarray(values, dtype=float)
    return (
        GraphMatrix.zeros(*values.shape)
        if not values.size
        else GraphMatrix.from_data(values.T.tolist())
    )


def values(matrix):
    return np.asarray(matrix.to_numpy()).reshape(matrix.shape)


@pytest.mark.parametrize("sparse", [False, True])
def test_collection_stack_preserves_all_rows_and_storage(sparse):
    a, b = matrix([[1, 2], [3, 4]]), matrix([[5, 6]])
    if sparse:
        a, b = a.to_csr(), b.to_csr()
    collection = MatrixArray([a, b])
    output = collection.stack()
    assert output.shape == (3, 2)
    assert output.is_sparse == sparse
    assert values(output).tolist() == [[1, 2], [3, 4], [5, 6]]
    a.set(0, 0, 99)
    assert values(output)[0, 0] == 1
    assert values(collection[0])[0, 0] == 1


def test_collection_eigenvalues_and_mean_are_actual_native_spectra():
    collection = MatrixArray([matrix([[10, 0], [0, 6]]), matrix([[2]])])
    assert collection.iter().eigen() == [10, 6, 2]
    assert collection.mean_eigenvalue() == 6
    assert MatrixArray([]).iter().eigen() == []
    assert MatrixArray([]).mean_eigenvalue() == 0
    with pytest.raises(ValueError):
        MatrixArray([matrix([[0, 1], [0, 0]])]).iter().eigen()


def test_collection_products_and_transforms_use_values_without_consuming_sources():
    left = MatrixArray([matrix([[1, 2], [3, 4]])]).iter()
    right = MatrixArray([matrix([[2, 0], [0, 3]])]).iter()
    output = left.multiply(right).collect()
    assert values(output[0]).tolist() == [[2, 0], [0, 12]]
    assert values(left.collect()[0]).tolist() == [[1, 2], [3, 4]]
    assert values(left.multiply(left).collect()[0]).tolist() == [[1, 4], [9, 16]]
    assert values(left.transform("transpose").collect()[0]).tolist() == [[1, 3], [2, 4]]
    square = MatrixArray([matrix([[4, 9]])]).iter()
    assert values(square.transform("sqrt").collect()[0]).tolist() == [[2, 3]]
    for iterator in [left, MatrixArray([]).iter()]:
        with pytest.raises(ValueError, match="Unsupported"):
            iterator.transform("invented")
    with pytest.raises(ValueError, match="different lengths"):
        left.multiply(MatrixArray([]).iter())


@pytest.mark.parametrize("chained", [False, True])
def test_collection_callback_and_truth_errors_propagate(chained):
    source = MatrixArray([matrix([[1]]), matrix([[2]])])
    target = source.iter() if chained else source

    def failure(_):
        raise LookupError("callback failure")

    with pytest.raises(LookupError, match="callback failure"):
        target.filter(failure)

    class BadTruth:
        def __bool__(self):
            raise TypeError("truth failure")

    with pytest.raises(TypeError, match="truth failure"):
        target.filter(lambda _: BadTruth())
    result = target.filter(lambda m: m.get(0, 0) > 1)
    if chained:
        result = result.collect()
    assert len(result) == 1
    assert values(result[0]).tolist() == [[2]]
    assert len(source) == 2


def test_collection_metadata_empty_errors_and_unsupported_graph_interpretation():
    source = MatrixArray([matrix([[1, 2], [3, 4]]), matrix([[5, 6]])])
    assert source.dimension_stats()["mean"] == 1.5
    assert source.stats_summary()["mean_size"] == 3
    assert len(source.filter_by_size(3)) == 1
    assert source[-1].shape == (1, 2)
    with pytest.raises(IndexError):
        source[-(2**63)]
    for name in ["subgraphs"]:
        with pytest.raises(NotImplementedError):
            getattr(source, name)()
    empty = MatrixArray([])
    assert empty.dimension_stats() == empty.stats_summary() == {}
    with pytest.raises(ValueError):
        empty.stack()
    with pytest.raises(ValueError):
        MatrixArray([matrix([[1]]), matrix([[2, 3]])]).stack()


def test_tracked_collection_operations_keep_native_tapes_or_reject_explicitly():
    source = MatrixArray([matrix([[2, 3]]).requires_grad_(True)])
    output = source.iter().transform("transpose").collect()[0]
    output.backward()
    assert output.grad is not None
    product = (
        source.iter().multiply(MatrixArray([matrix([[4, 5]])]).iter()).collect()[0]
    )
    assert values(product).tolist() == [[8, 15]]
    product.backward()
    assert product.grad is not None
    with pytest.raises(ValueError, match="tracked"):
        source.stack()


@pytest.mark.parametrize("sparse", [False, True])
def test_coordinate_tables_include_zeros_preserve_float64_and_match_streaming(sparse):
    source = matrix([[1.0000000000000002, 0], [-2, 4]])
    if sparse:
        source = source.to_csr()
    tables = MatrixArray([source, matrix([[8]])]).table()
    assert len(tables) == 2
    expected = {
        "row": [0, 0, 1, 1],
        "column": [0, 1, 0, 1],
        "value": [1.0000000000000002, 0, -2, 4],
    }
    direct = source.to_table_for_streaming()
    for name, cells in expected.items():
        assert tables[0][name].to_list() == direct[name].to_list() == cells
    assert tables[1]["value"] == 8  # Existing singleton-table scalar access.
    assert len(MatrixArray([]).table()) == 0


@pytest.mark.parametrize("sparse", [False, True])
def test_pairwise_correlations_use_element_data_and_preserve_undefined_values(sparse):
    data = [
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[2.0, 4.0], [6.0, 8.0]]),
        np.array([[4.0, 3.0], [2.0, 1.0]]),
        np.ones((2, 2)),
    ]
    inputs = [matrix(cells) for cells in data]
    if sparse:
        inputs = [m.to_csr() for m in inputs]
    output = MatrixArray(inputs).correlation_matrix()
    with np.errstate(all="ignore"):
        expected = np.corrcoef([cells.ravel() for cells in data])
    assert output.shape == (4, 4)
    assert np.allclose(values(output), expected, atol=1e-15, rtol=1e-15, equal_nan=True)
    inputs[0].set(0, 0, 99.0)
    assert output.get(0, 1) == pytest.approx(1.0)
    assert MatrixArray([]).correlation_matrix().shape == (0, 0)
    assert np.isnan(MatrixArray([matrix([[1.0]])]).correlation_matrix().get(0, 0))
    with pytest.raises(ValueError, match="equal source shapes"):
        MatrixArray([matrix([[1.0, 2.0]]), matrix([[1.0], [2.0]])]).correlation_matrix()
    with pytest.raises(ValueError, match="tracked"):
        MatrixArray([matrix([[1.0, 2.0]]).requires_grad_(True)]).correlation_matrix()
