# Current matrix operations complete — 29.4 / 2026-12-14

**29.4 is complete within the current provided numerical API/domain exit.**
The [finite inventory](matrix-direct-exit-inventory-2026-12-14.md) reconciles native
GraphMatrix/UnifiedMatrix, Python aliases, collection methods, labels/layouts,
dense/CSR arithmetic, reductions, solves, conditioning and spectral/PCA consumers.
It links existing typed/shape/storage/reference suites rather than creating a new
stable checklist row for every audit observation.

Master: **227 checked / 41 open / 268 stable rows; 30 release-scope / 11 deferred**.
29.3 remains closed. Decomposition/tracking 29.5, throughput 29.6/29.26 and broader
graph/FFI ownership retain separate obligations. No feature is newly deferred.

## Final concrete repairs

Runtime **815f3400cb34dec7c6577504887bf67a6b6b9ee9**:

- Native callback payload/result authority replaces FFI numerical assembly.
  apply/map/filter preserve `(N,0)`/`(0,N)`, positional labels and historical
  column-first visits, including every implicit CSR zero. Outputs are owned
  dense f64 matrices. Python exceptions/type errors propagate; unsupported tracked
  callbacks reject before any callback runs.
- Python to_list/to_dict/flatten share the checked native logical transfer.
  Failed reads no longer become fabricated zeros; row-major owned results and
  empty row lists retain their documented meaning. The legacy dense HTML helper
  now propagates failed reads as well.
- Symmetry and native property metadata agree on empty square matrices. NaN
  diagonals fail; matching infinities compare equal; opposite infinities fail.
  Existing strict finite absolute tolerance remains 1e-10. Failed reads and bad
  CSR metadata are not treated as symmetric missing zeros.
- Empty sparse min/max/trace validate canonical storage before returning their
  None/zero identities. Invalid raw CSR no longer looks like valid empty input.

Earlier [pool](matrix-pool-contract-2026-12-14.md) and
[collection](matrix-collections-closeout-2026-12-14.md) corrections remain part of
this finite exit. Source/method manifest: 13 implementation files and 87 regression
files; declarations are not test counts or universal dtype certification. Stale
arithmetic/transpose, complex-eigen availability/GIL and economy derivative docs
are reconciled with the actual implementation.

## Source-qualified gates

Full local gates pass **1,919 native / 53 ignored**, including ten doctests across
280 suite groups; strict all-target Clippy/root formatting and separate serial
checkpoint-process recovery pass. Seven focused native and 28 focused Python
regressions cover the final repairs. The fresh unpacked wheel passes **5,413
Python / one skip / 52 expected validation warnings / 345 maintained examples**.
All **509 production / 63 packaged Python files** match the pinned source/wheel.
Python 3.8 syntax, scoped Python formatting and changed FFI rustfmt checks pass.
Editable/fresh release builds retain three preexisting FFI warnings.

[Local source/configuration/log receipt](../../../benchmarks/history/2026-12/matrix-direct-local-qualification-2026-12-14.json)
and [wheel receipt](../../../benchmarks/history/2026-12/matrix-direct-wheel-qualification-2026-12-14.json)
retain exact hashes and count boundaries. The source qualification covers the
supported current contracts, not all arbitrary malformed public raw structs,
all type/algorithm combinations or new process-wide allocation guarantees.

[Platform run 49452876588](https://github.com/rollingstorms/groggy/actions/runs/49452876588)
passed **21 required jobs / 19 wheel combinations**, native gates and source rebuild; publication was skipped. The [CI receipt](../../../benchmarks/history/2026-12/matrix-direct-ci-qualification-2026-12-14.json) includes an independently downloaded sdist matching all 509 production files at 815f3400. Only Linux CPython 3.12 runs the full Python/docs suite; other wheels run smoke checks. Collection-only CI at9717f404 qualifies
that older source, not this changed core. CI resolves ignored locks independently;
publication remains separate. Subsequent solver tracking work also has its own
source qualification.

## Measured callback costs

Harness **19cbe85c** adds correct native affine callback controls. The per-cell
reference repairs the former shape/label loss; broken old output is not a valid
baseline. bulk_payload measures native capture/result construction. owned_wire
also mirrors native input/output numerical transfers used by Python, without
Python callback invocation, GIL scheduling or thread scheduling. Eight dense/CSR
cases, seven observations per path in rotating order, **168 observations**.
Every output's full values, shape, dense storage and duplicate labels are checked
outside measurement. Fixture/warmup/check/drop costs are excluded.

The [raw receipt](../../../../benches/results/matrix-callbacks-2026-12-14.json) retains
both empty-axis cases, compiler/binary/harness hashes, interval and background
load. Local task builds/tests finish before measurement; unrelated applications
remain running. Requested bytes are not RSS or peak heap. Native preparation
and owned transfers have real copy/metadata costs, especially for small shapes;
CSR callbacks deliberately create dense logical outputs. These are bounded
loaded-machine observations, not Python speedups or a universal throughput claim.

Each cell below is **median milliseconds / requested bytes**:

| Input | Bulk payload | Correct per-cell | Owned wire |
| --- | ---: | ---: | ---: |
| Dense [32, 32] | 0.018 / 44,062 | 0.065 / 21,022 | 0.046 / 83,034 |
| Dense [512, 32] | 0.101 / 671,834 | 0.523 / 280,154 | 0.212 / 1,229,070 |
| CSR [32, 32] | 0.006 / 44,062 | 0.024 / 21,022 | 0.015 / 67,338 |
| CSR [512, 32] | 0.072 / 671,834 | 0.328 / 280,154 | 0.149 / 979,134 |

The memory trade-off is substantial: at 512×32, bulk payload construction requests
about 2.4× the bytes of the correct per-cell control, while the native owned wire
requests about 4.4× for dense input and 3.5× for CSR. On empty shapes the owned wire
is about 2.0–4.8× slower than that control. Requested bytes are cumulative allocation
traffic, not retained/peak heap. Preserve these costs in 29.6/29.26 rather than
calling the correctness repair a universal improvement.

All small/empty cases and individual observations remain in the raw receipt;
no performance headline is added to the main README. Existing 29.6/29.26 owns
reducing measured transfer/copy costs and establishing representative budgets.

## Next finite priority

29.5 has implemented factor derivatives and arithmetic composition. Its remaining
concrete correction is tracked inverse/solve/refined/least-squares silently
returning detached results. [Finite decomposition exit](matrix-decomposition-exit-inventory-2026-12-14.md)
records the supported families and explicit unsupported solver boundary to repair.

Subsequent status: current 29.5 derivative/solver-tracking work is now qualified
and closed at 2b6f63fe; see the [finite decomposition closeout](matrix-decomposition-closeout-2026-12-14.md).
