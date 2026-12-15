# Finite decomposition and derivative exit — 29.5

The existing forward/factor derivative families are implemented. The current
finite remaining implementation task is the tracked-input boundary for
matrix-valued solvers, followed by source-qualified regression gates. This does
not add a stable row or promise universal automatic differentiation.

| Family | Supported provided route | Existing evidence and domain |
| --- | --- | --- |
| Real factors | QR, pivoted LU, positive-definite Cholesky, symmetric eigen, full/economy SVD, real-input complex eigen result | `matrix_qr`, `matrix_lu_determinant`, `matrix_cholesky`, `matrix_decompositions`, `matrix_economy_svd`, `matrix_complex_eigen`, independent Python residual/reference suites. Finite real floating inputs, routine-specific shape/rank/range/convergence checks. |
| Cholesky derivatives | `cholesky_jvp`, `cholesky_vjp`, seeded tracked Cholesky output | `matrix_cholesky_derivatives`, `matrix_cholesky_autodiff` and Python finite differences/adjoint tests. Symmetric input directions and Frobenius off-diagonal convention; positive-definite factor domain. |
| Triangular-factor derivatives | `qr_jvp/vjp`, `lu_jvp/vjp` | `matrix_triangular_derivatives` and independent Python references. Locally resolved QR sign/rank chart and fixed LU pivot chart; unresolved rank, pivot ties and unsupported wide QR derivative domains reject. |
| Spectral derivatives | `eigen_jvp/vjp`, thin `svd_jvp/vjp` | `matrix_spectral_derivatives` and independent Python finite differences/adjoint tests. Symmetric eigen directions, resolved distinct spectra and positive thin singular values; zero-axis shapes supported. Repeated bases/rank loss do not receive fabricated unique derivatives. |
| Factor tape routes | Seeded `backward_with_gradient`, Q/R, L/U, Cholesky, eigen vectors and matrix-valued eigenvalues, full-square/economy SVD outputs and matrix-valued singular values | `matrix_factor_autodiff`/Python references cover every output, saved forward inputs, seeds/shape/errors, empties, stale bindings and mutation after forward. P is discrete. Arbitrary full rectangular null-basis derivatives and general complex eigen gradients explicitly reject. |
| Arithmetic composition | Shared-leaf/repeated/independent/sibling factor paths through matrix arithmetic, transpose, dense/CSR, supported scalar/maps/power and activation routes | `matrix_arithmetic_autodiff`, `matrix_activation_checked`, corresponding Python joint SVD/QR losses and finite differences. One backward replaces that tape's gradients; saved forward values are stable; overlapping concurrent backward is not promised. |
| Matrix-valued solvers | `inverse`, `solve`, `solve_refined`, `least_squares` | Current reproduction at815f3400: tracked coefficient inputs produce valid but untracked outputs, silently losing the tape. Reject unsupported tracking on either coefficient or RHS before numerical work; inverse delegates to the same rule. Explicit disable/rebind permits ordinary numerical work. Add dense/CSR, empty/f32, both-input and no-mutation controls. This is the remaining concrete implementation task, not a new solver derivative promise. |

Scalar/list reductions remain owned values, not matrix tape nodes. Explicit
selection/reshape/materialization and graph/table conversions retain their own
published copy/ownership contracts. The solver correction does not invent a
universal gradient for every view, algorithm or conversion.

Complex-input storage/algebra, derivatives through arbitrary nonunique bases,
iterative sparse eigensolvers and production throughput are outside the existing
bounded supported contracts. No new release deferral is introduced here. Once
the solver boundary and full source-qualified gates pass, current 29.5 can close;
29.6/29.26 and graph/FFI ownership retain their separate remaining obligations.
