import numpy as np
import pytest

from groggy import GraphMatrix


def matrix(a):
    a = np.asarray(a, dtype=float)
    return (
        GraphMatrix.zeros(*a.shape)
        if not a.size
        else GraphMatrix.from_data(a.T.tolist())
    )


def values(m):
    return np.asarray(m.to_numpy()).reshape(m.shape)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (2, 3)])
@pytest.mark.parametrize("method", ["apply", "map", "filter"])
def test_callback_methods_keep_shape_and_columns_for_empty_and_nonempty_inputs(
    shape, method
):
    a = np.arange(np.prod(shape), dtype=float).reshape(shape)
    source = matrix(a)
    selected = source[:, list(range(shape[1] - 1, -1, -1))]
    callback = (lambda v: v >= 2) if method == "filter" else (lambda v: v + 10)
    result = getattr(selected, method)(callback)
    expected = a[:, ::-1]
    expected = (
        np.where(expected >= 2, expected, 0) if method == "filter" else expected + 10
    )
    assert result.shape == shape
    assert result.columns == selected.columns
    assert np.array_equal(values(result), expected)
    assert np.array_equal(values(source), a)


@pytest.mark.parametrize("sparse", [False, True])
def test_callbacks_visit_every_cell_in_existing_column_first_order(sparse):
    a = matrix([[0, 2, 3], [4, 0, 6]])
    if sparse:
        a = a.to_csr()
    seen = []

    def record(v):
        seen.append(v)
        return v + len(seen)

    out = a.apply(record)
    assert seen == [0, 4, 2, 0, 3, 6]
    assert values(out).tolist() == [[1, 5, 8], [6, 4, 12]]
    assert not out.is_sparse


@pytest.mark.parametrize("method", ["apply", "map", "filter"])
def test_callbacks_propagate_errors_and_reject_tracking_before_calling_python(method):
    source = matrix([[1, 2]])

    def failure(_):
        raise LookupError("callback failure")

    with pytest.raises(LookupError, match="callback failure"):
        getattr(source, method)(failure)
    assert values(source).tolist() == [[1, 2]]
    calls = []
    tracked = source.requires_grad_(True)
    with pytest.raises(RuntimeError, match="tracked"):
        getattr(tracked, method)(lambda v: calls.append(v) or True)
    assert calls == []
    with pytest.raises((TypeError, ValueError)):
        getattr(source, method)(lambda _: object())


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (2, 3)])
def test_python_list_and_dictionary_capture_preserve_logical_rows(shape):
    source = matrix(np.arange(np.prod(shape)).reshape(shape))
    for sparse in [False, True]:
        selected = source.to_csr() if sparse else source
        expected = np.arange(np.prod(shape)).reshape(shape).tolist()
        assert selected.to_list() == expected
        assert list(selected.flatten()) == np.arange(np.prod(shape)).tolist()
        assert selected.to_dict() == {
            "data": expected,
            "shape": shape,
            "dtype": "float64",
        }


@pytest.mark.parametrize(
    "data,expected",
    [
        ([[float("nan")]], False),
        ([[float("inf")]], True),
        ([[0, float("inf")], [float("inf"), 0]], True),
        ([[0, float("inf")], [-float("inf"), 0]], False),
        ([[0, 1], [1 + 1e-11, 0]], True),
        ([[0, 1], [1 + 1e-9, 0]], False),
    ],
)
def test_symmetry_reports_nan_infinity_and_existing_finite_tolerance(data, expected):
    source = matrix(data)
    assert source.is_symmetric is expected
    assert source.to_csr().is_symmetric is expected


def test_empty_square_is_symmetric_and_rectangular_matrix_is_not():
    assert GraphMatrix.zeros(0, 0).is_symmetric
    assert GraphMatrix.zeros(0, 0).to_csr().is_symmetric
    assert not GraphMatrix.zeros(0, 2).is_symmetric


@pytest.mark.parametrize("sparse", [False, True])
def test_callback_outputs_compose_with_logical_matrix_readers_after_owner_destruction(
    sparse,
):
    import gc

    a = np.array([[0.0, 2.0, 3.0], [4.0, 0.0, 6.0]])
    source = matrix(a)
    if sparse:
        source = source.to_csr()
    out = source.apply(lambda value: value + 1)
    masked = source.filter(lambda value: value != 0)
    del source
    gc.collect()
    expected = a + 1
    assert out.to_list() == expected.tolist()
    assert masked.to_list() == a.tolist()
    assert list(out.flatten()) == expected.ravel().tolist()
    assert values(out.transpose()).tolist() == expected.T.tolist()
    assert values(out.multiply(GraphMatrix.identity(3))).tolist() == expected.tolist()
    assert list(out.sum_axis(0)) == expected.sum(axis=1).tolist()
    assert list(out.sum_axis(1)) == expected.sum(axis=0).tolist()
    tracked = out.requires_grad_(True)
    tracked.elementwise_multiply(tracked).backward()
    assert np.allclose(values(tracked.grad), 2 * expected)
