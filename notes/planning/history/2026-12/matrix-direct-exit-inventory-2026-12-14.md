# Finite current-matrix exit inventory — 29.4

Runtime **815f3400**. This reconciles the provided native GraphMatrix/UnifiedMatrix
and Python spellings with existing numerical domains and regression suites. It
adds no stable checklist rows, broadcasting rules or new backend promises. Local
and platform qualification are recorded separately in the direct-matrix closeout.

## Current operation families

| Family | Canonical authority and current contract | Regression evidence |
| --- | --- | --- |
| Construction, shape and identity | `matrix_core.rs`, `conversions.rs`, `unified_matrix.rs`: checked dimensions/bytes, fallible factories, logical row-major transfer, explicit f64 Python matrices, typed native casts. Positional labels are metadata, not join keys. Legacy infallible Rust factories retain their checked-factory panic wrappers. | `matrix_constructor_boundaries`, `matrix_feature_boundaries`, `matrix_public_helpers`, `matrix_module_compatibility`; native and corresponding Python suites. [Construction](../../../../docs/api/matrix-module.md), [helper domains](../../../../docs/api/matrix-helper-operations.md). |
| Selection, rows and shape transforms | `slicing.rs` and checked logical reads: scalar/negative/slice/mask/fancy selection validates actual extents, preserves order/repeats and owns output. Empty `(0,N)`/`(N,0)` dimensions remain distinct. Row/column Option helpers propagate failed reads as None. Transpose retains supported tape tracking; reshape is an owned numerical transform. | `matrix_indexing`, `matrix_constructor_boundaries`, `test_matrix_indexing`; [selection](../../../../docs/api/matrix-indexing.md). |
| Arithmetic and comparisons | Checked shared kernels back named methods, Rust operators, Python `@`, matrix `*`, scalar `*`, `+`, `-`, `/`, negation, Hadamard and comparison masks. Shapes/dtypes are explicit; no inferred label alignment or general broadcasting. Finite floating dots use exact exponent-bin products; built-in integer operations check bounds and Boolean products use their documented semiring. Scalar division requires floating dtype and rejects zero even when empty. | `matrix_arithmetic`, `matrix_integer_arithmetic`, `matrix_dot_product`, `matrix_checked_backend`, `matrix_public_helpers` and Python reference suites; [arithmetic](../../../../docs/api/matrix-arithmetic.md), [dots](../../../../docs/api/matrix-dot-products.md). |
| Dense/CSR representation | Canonical CSR validates shape, pointers, sorted columns and values. Sparse pair arithmetic/products/transpose/selection/reshape/concatenation preserve sparse storage when supported. Mixed inputs and nonzero images of implicit zero have explicit owned dense/fill behavior. Large implicit dense expansions reject before allocation unless explicitly requested. Checked concrete-storage transfer and backend routes reject unsupported view/lazy/device or unavailable external backend requests. | `matrix_csr`, `matrix_sparse_ops`, `matrix_sparse_expansion`, `matrix_sparse_materialization`, `matrix_checked_backend`; native large-diagonal/domain tests and Python comparisons. [CSR domains](../../../../docs/api/matrix-sparse-operations.md), [materialization](../../../../docs/api/matrix-sparse-materialization.md). |
| Reductions/statistics | Shared logical/typed kernels own global and axis sum/mean/extrema, trace, norms and variance. Global optional extrema, native typed axis outputs, row/column axis convention, sample versus population dispersion, null-free IEEE values and empty identities remain explicitly distinct. CSR reduces stored groups with analytical implicit zeros. Empty sparse extrema/trace validate first. | `matrix_reductions`, `matrix_statistics`, `matrix_statistics_checked`, `matrix_property_domains`; Python numerical references. [Statistics](../../../../docs/api/matrix-statistics.md), [empty validity](../../../../docs/api/matrix-functional.md). |
| Solves, factors and conditioning | Finite real floating kernels own pivoted LU, determinant/slogdet, Householder economy QR, Cholesky, dense/CSR direct solve, refinement and rectangular minimum-norm least squares. Rank and condition use actual singular values with explicit tolerance and empty/singular conventions. Coefficient/RHS shapes and output range are checked. Sparse direct factors retain real fill; spectral/QR/refinement dense fallbacks remain explicit. | `matrix_linear_solve`, `matrix_solve_refined`, `matrix_least_squares`, `matrix_qr`, `matrix_cholesky`, `matrix_lu_determinant`, `matrix_rank_condition`, `matrix_sparse_factors` and independent Python references. |
| Spectral and PCA consumers | Full `svd()` retains square factors; actual economy `svd_thin()`/`svd_tracked()` and symmetric real eigensystems serve bounded spectral consumers. PCA uses its native feature-scatter route; rank/condition/least squares use economy factors. General real-input complex pairs use the dedicated result with explicit convergence/defect/range errors. Input symmetry/finite/rank and sparse materialization restrictions remain routine-specific. This does not claim complex-input algebra or arbitrary null-basis derivatives. | `matrix_economy_svd`, `matrix_decompositions`, `matrix_complex_eigen`, PCA/projection suites, corresponding Python NumPy references. [PCA](../../../../docs/api/pca-projection.md). Decomposition/gradient completion remains 29.5. |
| Helpers, transforms and graph operators | Native checked typed maps own abs/exp/log/sqrt, tile/repeat, concatenate/stack/split, comparison masks and supported activations. Pure sparse maps can reuse an implicit zero image; external callbacks instead visit every cell. Powers use logarithmic checked products. Native graph matrix construction, degrees/Laplacians and projection retain their existing typed/identity domains. Unsupported convolution integration returns an error. | `matrix_helpers_checked`, `matrix_public_helpers`, `matrix_power_checked`, `matrix_activation_checked`, `matrix_graph_construction`, `matrix_graph_transforms`; corresponding Python suites. [Helpers](../../../../docs/api/matrix-helper-operations.md). |
| Callback and owned conversion aliases | `functional.rs` owns checked callback payloads/result shape/metadata. FFI invokes Python in historical column-first order; apply/map/filter include implicit zeros, preserve empty dimensions/labels and reject tracked callbacks before invocation. `to_list`, `to_dict` and `flatten` share checked native logical transfer rather than silent-zero loops. Symmetry and property analysis agree on empty/NaN/infinity/invalid storage. | `matrix_functional`, `matrix_property_domains`, `test_matrix_functional`: seven native and 28 Python cases. [Contract and executable example](../../../../docs/api/matrix-functional.md). |
| Collections | `collection.rs` owns stack/Hadamard, actual spectra/means, named transforms, Pearson pair matrix, summaries, index resolution and logical coordinate captures. Named transforms reject unknown names even on empty inputs. Python callbacks retain Python exception semantics; arbitrary matrix-to-subgraph interpretation rejects explicitly. | `matrix_collection`, `test_matrix_collection`, GIL/helper cases; [source-qualified collection exit](matrix-collections-closeout-2026-12-14.md). |
| Memory and worker transfer | `memory/` owns typed pools, actual byte bounds, safe initialized values and guarded live access. `numerical_data.rs` and FFI `matrix_compute.rs` transfer Send-owned numerical captures/results and reconstruct graph/tape owners on the calling thread. Tracked supported operations retain their tape routes; arbitrary callbacks reject. | `matrix_memory_pool`, `matrix_numerical_transfer`, ownership and `test_matrix_gil` suites; [pool exit](matrix-pool-contract-2026-12-14.md), [ownership](../../../../docs/api/matrix-memory-ownership.md). |

The companion [source/method manifest](../../../benchmarks/history/2026-12/matrix-direct-exit-surface-2026-12-14.json)
records declarations and source hashes at this runtime. A spelling is not a test
case and a family match is not universal dtype/domain certification. Every family
above is reconciled to an existing implemented path or explicit error contract;
there is no unclassified numerical placeholder in the 29.4 exit.

## Remaining obligations stay visible

- **29.5:** intended decomposition/derivative domains and tape composition. Existing
  supported routes remain tested; this row does not absorb their remaining promises.
- **29.6 / 29.26:** representative production throughput/allocation budgets, SIMD
  and broader GIL performance. Callback snapshots and dense outputs have real O(mn)
  costs; correctness fixes are not advertised as speedups.
- Existing graph/FFI ownership and interchange rows: Python graph-attribute factory
  and arbitrary matrix/collection-to-subgraph interpretation remain explicit
  unsupported paths, without invented topology. Graph identity, display and third-
  party interop do not become numerical algebra promises through this inventory.
- Existing owner decisions: extra property widths, broader broadcasting and service
  deployment remain deferred. No new feature deferral is introduced here.

The finite inventory targets canonical valid dense/CSR inputs and the explicitly
listed malformed storage regressions. Public low-level raw structs and unchecked
Shape/Strides convenience arithmetic do not create a guarantee that every invented
malformed wrapper rejects before every metadata read. Native API signatures and
existing unsupported representation boundaries remain explicit.

The finite 29.4 numerical exit can close once current source passes full native,
wheel/Python/docs, lint/format and source-match gates. Cross-platform qualification
is reported for its exact candidate independently; publication remains separate.

Subsequent status: current 29.5 derivative/solver-tracking work is now qualified
and closed at 2b6f63fe; see the [finite decomposition closeout](matrix-decomposition-closeout-2026-12-14.md).
