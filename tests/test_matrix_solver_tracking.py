import pytest

from groggy import GraphMatrix


def source(sparse, empty):
    value = GraphMatrix.zeros(0, 0) if empty else GraphMatrix.identity(2)
    return value.to_csr() if sparse else value


@pytest.mark.parametrize("method", ["solve", "solve_refined", "least_squares"])
@pytest.mark.parametrize(
    "track_a,track_b", [(True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_solvers_reject_unsupported_tracking_on_either_operand(
    method, track_a, track_b, sparse, empty
):
    a = source(sparse, empty).requires_grad_(track_a)
    b = source(sparse, empty).requires_grad_(track_b)
    before = (a.to_list(), b.to_list())
    with pytest.raises(RuntimeError, match="gradients.*detach"):
        getattr(a, method)(b)
    assert (a.to_list(), b.to_list()) == before
    assert a.requires_grad is track_a
    assert b.requires_grad is track_b
    assert a.grad is None and b.grad is None
    result = getattr(a.requires_grad_(False), method)(b.requires_grad_(False))
    result = result[0] if method == "solve_refined" else result
    assert result.shape == a.shape
    assert not result.requires_grad


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_inverse_requires_explicit_detachment_and_keeps_original_binding(sparse, empty):
    a = source(sparse, empty).requires_grad_(True)
    with pytest.raises(RuntimeError, match="gradients.*detach"):
        a.inverse()
    assert a.requires_grad
    assert a.requires_grad_(False).inverse().to_list() == a.to_list()


def test_unsupported_solver_preserves_existing_gradients():
    a = GraphMatrix.from_data([[2.0]]).requires_grad_(True)
    a.scalar_multiply(3.0).backward()
    before = a.grad.to_list()
    with pytest.raises(RuntimeError, match="gradients.*detach"):
        a.inverse()
    assert a.grad.to_list() == before == [[3.0]]
