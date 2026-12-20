# Current decomposition and derivative exit complete — 29.5 / 2026-12-14

**29.5 is complete within the current provided real factor/derivative contracts.**
The [finite inventory](matrix-decomposition-exit-inventory-2026-12-14.md) reconciles
forward QR/LU/Cholesky, symmetric eigen, full/economy SVD and dedicated general
real-input complex eigen results; explicit real JVP/VJP methods; seeded factor
outputs; and their supported saved-input arithmetic composition.

This closes a broad parent using implemented source and current domain evidence,
not a new promise of every possible derivative. Existing repeated-spectrum/rank/
pivot/sign-chart/range/convergence limits remain explicit. Complex-input algebra,
general complex eigen gradients and arbitrary full null-basis derivatives remain
outside the existing supported contracts; no original feature is newly retired
or deferred by this closeout. Throughput and graph/FFI obligations retain their
separate rows.

Master: **228 checked / 40 open / 268 stable rows; 29 release-scope / 11 deferred**.
29.3 and 29.4 remain closed. No new stable rows or feature deferrals.

## Concrete final correction

Runtime **2b6f63fe5cb87fd9d5674698f73a514dc07d6aca** rejects unsupported automatic
tracking for matrix-valued `inverse`, `solve`, `solve_refined` and `least_squares`.
Previously a tracked coefficient or RHS silently yielded a detached output.
One private native guard now rejects either input before numerical work; inverse
also checks before allocating its identity RHS, and refinement before its controls.
FFI does no numerical policy work.

Ordinary untracked numerical behavior is preserved. Explicitly disabling tracking
on the values used for the solve permits an owned numerical result. Rejection and
explicit detached computation preserve the original tracked binding and existing
gradients. No solver derivative, finite-difference fallback, silent tape detach or
unsafe cross-thread owner transfer is introduced. Scalar/list reductions and
explicit copy/materialization contracts retain their documented meanings.

Two focused native cases cover dense/CSR, empty, either/both tracked operands,
f32, validation ordering and existing gradients. Forty-one Python cases verify
rejection, explicit detachment, original values/bindings and previous gradients.
The [complete API example](../../../../docs/api/matrix-decomposition-contracts.md) checks
an economy-SVD singular-value loss yielding gradient 2A, unsupported tracked
inverse rejection and an explicit detached inverse.

## Exact-source gates

Full local gates pass **1,921 native / 53 ignored**, including ten doctests across
281 suite result groups; strict all-target Clippy/root formatting and separate
serial checkpoint-process recovery pass. The fresh unpacked wheel passes **5,454
Python / one skip / 52 expected validation warnings / 346 maintained examples**.
All **509 production / 63 packaged Python files** match the pinned source/wheel.
Python 3.8 syntax, scoped Black/isort and FFI rustfmt checks pass. Release builds
retain three preexisting FFI warnings.

[Local source/configuration/log receipt](../../../benchmarks/history/2026-12/matrix-decomposition-local-qualification-2026-12-14.json)
and [wheel receipt](../../../benchmarks/history/2026-12/matrix-decomposition-wheel-qualification-2026-12-14.json)
retain hashes and count boundaries. Focused reruns and separate recovery are not
added to headline suite totals. Existing independent NumPy finite-difference,
JVP/VJP adjoint, reconstruction and factor-domain suites are part of these full
gates; Groggy algorithms remain native.

[Platform run 49455675700](https://github.com/rollingstorms/groggy/actions/runs/49455675700)
passed **21 required jobs / 19 wheel combinations**, native gates and source rebuild; publication skipped. The [CI receipt](../../../benchmarks/history/2026-12/matrix-decomposition-ci-qualification-2026-12-14.json) includes an independently downloaded sdist matching all 509 production files at 2b6f63fe. Only Linux CPython 3.12 runs the full Python/docs suite; other wheels run smoke checks. Forward-matrix source 815f3400 passed its
own 21 jobs/19 wheels with a 509-file downloaded sdist; that older gate does not
qualify changed solver source. CI resolves ignored locks independently and
publication remains separate.

## Next priority and risks

Existing 29.6/29.26 owns the [measured callback copy/metadata target](matrix-callback-performance-followup-2026-12-14.md):
reduce redundant logical snapshots, aligned-result/wire reconstruction and
regenerated labels while preserving shape/order/errors/tracking and safe owned
GIL boundaries. The existing native baseline retains higher allocation traffic
and slower empty wires alongside nonempty timing improvements. It does not time
Python callbacks or certify production/RSS/peak-memory budgets.

General convolution integration and unsupported graph/matrix interpretation
remain visibly unsupported in the capability matrix and their existing scopes;
closing current factor contracts does not implement those unrelated frontends.
