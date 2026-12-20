# Current factor and derivative contracts

The native GraphMatrix and Python APIs provide finite real floating QR, pivoted
LU, positive-definite Cholesky, symmetric eigen, full/economy SVD and general
real-input eigenpairs through a dedicated complex result. Each routine retains
its own shape, range, rank, symmetry and bounded-convergence rules.

Explicit Cholesky, QR, fixed-pivot LU, symmetric eigen and thin SVD JVP/VJP calls
return owned derivatives. Automatic factor-output routes accept explicit seeds
and compose with the supported saved-input matrix arithmetic. Repeated/unresolved
spectra, rank loss, pivot ties and arbitrary null-basis derivatives reject where
no supported locally smooth chart exists. General complex eigen gradients are
unsupported. These restrictions prevent fabricated derivatives; they do not
change ordinary forward factor availability.

`svd()` retains full square U/Vt factors. `svd_thin()` returns actual economy
factors with a value list; `svd_tracked()` returns actual economy factors with a
matrix-valued singular-value column. The list itself is an owned numerical value,
while the matrix output can participate in the tape.

Matrix-valued linear solvers (`inverse`, `solve`, `solve_refined`, `least_squares`)
currently have no automatic derivative route. They reject tracked coefficient or
RHS inputs before doing numerical work. Previously these calls silently returned
untracked outputs. Explicitly disable tracking on the values used for an owned
numerical solve. This does not mutate the original tracked binding or its saved
gradients. Scalar/list reductions remain owned values under their existing
contracts; this is not a promise of gradients for every conversion or algorithm.

```python
from groggy import GraphMatrix

a = GraphMatrix.from_data([[3.0, 0.0], [1.0, 2.0]]).requires_grad_(True)
u, s, vt = a.svd_tracked()
energy = s.elementwise_multiply(s)
energy.backward()  # sum of squared singular values: d/dA = 2A
expected = [[6.0, 2.0], [0.0, 4.0]]
for r in range(2):
    for c in range(2):
        assert abs(a.grad.get(r, c) - expected[r][c]) < 1e-10
try:
    a.inverse()
except RuntimeError as error:
    assert "detach" in str(error)
else:
    raise AssertionError("tracked inverse must reject")
owned = a.requires_grad_(False).inverse()
assert not owned.requires_grad
assert abs(owned.get(0, 0) - 1.0 / 3.0) < 1e-12
assert a.requires_grad  # original binding is retained
```

Untracked heavy Python numerical calls use the
[owned worker boundary](matrix-numerical-threads.md). Supported tracked calls keep
their tape and the GIL. Saved-input copies, factors, dense spectral scratch and
repeated factorizations have real costs. Sparse spectra/derivatives use explicit
bounded dense materialization, not an iterative sparse solver. Production
throughput and SIMD claims remain separate measured work.

Detailed contracts: [forward decompositions](matrix-decompositions.md),
[complex results](matrix-complex-eigen.md), [economy SVD](matrix-economy-svd.md),
[spectral derivatives](matrix-spectral-derivatives.md),
[triangular derivatives](matrix-triangular-derivatives.md),
[seeded factor outputs](matrix-factor-autodiff.md), and
[arithmetic composition](matrix-arithmetic-autodiff.md).
