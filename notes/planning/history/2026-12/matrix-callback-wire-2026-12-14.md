# Callback worker copies reduced — 29.6 / 29.26 component, 2026-12-14

Runtime **7b8383c43001164ecb5ca29759056c3f3c39767b** finishes the measured callback
wire component. **29.6/29.26 remain open** for broader numerical/workload/peak-memory/
SIMD/GIL budgets. Master stays **228 checked / 40 open / 268 stable rows;
29 release-scope / 11 deferred**. No new stable rows or feature deferrals.

## Implemented native authority

- `callback_snapshot()` enforces the untracked-callback contract and captures owned
  validated values/metadata. Owned numerical data prepare column-first callbacks
  directly on a worker, without rebuilding a temporary GraphMatrix.
- CSR capture fills one logical column-first vector from validated sparse data;
  it no longer materializes an additional full row-major grid. Dense row-major
  input still needs a logical snapshot and column-order preparation.
- apply_data moves callback values/labels into a column-major numerical result.
  filter_data masks its captured values in place. Neither needs a result owner,
  row-major reorder or output recapture on the worker.
- The caller constructs aligned dense storage once. A shared native owner
  initializer moves the actual labels instead of generating defaults only to
  replace them; ordinary numerical transfers use that same initializer.
- Checked native `from_data_with_layout` preserves explicit row/column physical
  order and rejects unsupported blocked layout. Existing from_data remains
  row-major. No unsafe Send/Sync, unaligned Vec adoption, graph/tape owner transfer
  or general zero-copy promise is introduced.

Python apply/map/filter signatures and logical behavior are preserved, including
column-first visits, all implicit zeros, empty dimensions, duplicate labels,
IEEE values, exception propagation and tracked rejection before invocation.
Physical column-major callback outputs are read through their logical strides.
New ownership/layout tests include source mutation/destruction, worker transfer,
bit preservation, moved-buffer identity, invalid domains and downstream matrix
readers/multiplication/reductions/automatic gradients.

## Exact-source qualification

Full local gates pass **1,924 native / 53 ignored**, including ten doctests across
281 suite groups, strict all-target Clippy/root formatting and separate serial
checkpoint recovery. Nine focused native callback/transfer and 30 focused Python
cases pass. Fresh unpacked wheel: **5,456 Python / one skip / 52 expected validation
warnings / 346 maintained examples**. All **509 production / 63 packaged Python
files** match the pinned source/wheel. Python 3.8 syntax, scoped Black/isort and
changed FFI rustfmt checks pass. Three preexisting FFI warnings remain.

[Local source/configuration/log receipt](../../../benchmarks/history/2026-12/matrix-callback-wire-local-qualification-2026-12-14.json)
and [wheel receipt](../../../benchmarks/history/2026-12/matrix-callback-wire-wheel-qualification-2026-12-14.json)
retain hashes and count boundaries. Focused reruns/recovery are not added to the
headline native count. [Platform run 49463008090](https://github.com/rollingstorms/groggy/actions/runs/49463008090)
passed **21 required jobs / 19 wheel combinations**, native gates and source rebuild; publication skipped. The [CI receipt](../../../benchmarks/history/2026-12/matrix-callback-wire-ci-qualification-2026-12-14.json) includes an independently downloaded sdist matching all 509 production files at 7b8383c4. Only Linux CPython 3.12 runs the full Python/docs suite; other wheels run smoke checks. Earlier 2b6f63fe qualification covers
its own source. CI resolves ignored locks independently; publication is separate.

## Native paired controls

[Raw native receipt](../../../../benches/results/matrix-callback-wire-2026-12-14.json):
eight dense/CSR/empty cases, seven observations per path in rotating order,
**224 observations**. The prior 168 control observations are retained and 56 direct-
wire observations added. All complete values, shape/storage and duplicate column/
row labels are checked outside timing. Fixtures/warmup/checks/drop are excluded.
The reconstructed owner control shares current kernels; it is not a byte-identical
old-runtime implementation. Correct per-cell construction repairs the former
shape/label bug and is a valid independent output control.

Cells below are **median microseconds / requested bytes**:

| Input | Reconstructed owner wire | Direct wire | Correct per-cell |
| --- | ---: | ---: | ---: |
| Dense [0, 32] | 9.12 / 3,696 | 2.38 / 1,232 | 9.38 / 3,792 |
| Dense [32, 0] | 9.21 / 3,762 | 2.33 / 1,254 | 2.33 / 1,254 |
| Dense [32, 32] | 31.83 / 71,770 | 12.04 / 34,846 | 56.62 / 21,022 |
| Dense [512, 32] | 398.88 / 1,094,926 | 178.67 / 539,738 | 830.62 / 280,154 |
| CSR [0, 32] | 4.96 / 3,616 | 1.33 / 1,240 | 5.08 / 3,792 |
| CSR [32, 0] | 6.00 / 4,194 | 1.71 / 1,518 | 1.29 / 1,254 |
| CSR [32, 32] | 15.38 / 48,658 | 3.83 / 27,430 | 41.83 / 21,022 |
| CSR [512, 32] | 105.79 / 726,214 | 26.33 / 420,962 | 355.88 / 280,154 |

At 512×32, direct wire requested allocation traffic is about 51% lower for dense
input and 42% lower for CSR than the current reconstructed-owner control. Both
still request more than correct per-cell construction: about 1.9×/1.5× respectively.
Aligned storage and immutable snapshots still cost real copies. Requested bytes
are cumulative allocation traffic, not retained heap, peak memory or RSS.

## Actual Python callback and consumer controls

Isolated old **2b6f63fe** and new **7b8383c4** wheels are SHA-verified, unpacked
without installation and loaded in separate processes with package/extension path
and extension-hash assertions. ABBA order gives fourteen observations per source/
case. [Callback report](../../../../benches/results/matrix-callback-python-2026-12-14.json):
16 cases / 448 observations. [Apply-to-list report](../../../../benches/results/matrix-callback-python-consumer-2026-12-14.json):
eight cases / 224 observations. Together 672 actual Python observations. Harness
source, declared library source, loaded extension SHA, interpreter, interval and
background load are retained. Both wrappers use the same current harness.

Callback timing includes Python invocation and native/Python output construction;
fixtures/warmup/full values/order/identity/source checks and final destruction are
excluded. apply_to_list also times logical list conversion and intermediate matrix
destruction, checking the consumer consequence of column-major output. This is a
complete workflow, not an exclusive phase to subtract from callback timing.
Python fixtures have default columns/no row labels; native controls use extra
metadata. Native/Python timings are not exclusive phases to subtract either.

| Method/input | Old median µs | New median µs | New / old |
| --- | ---: | ---: | ---: |
| apply Dense (0, 32) | 8.42 | 1.21 | 0.144 |
| filter Dense (0, 32) | 8.17 | 1.12 | 0.138 |
| apply Dense (32, 0) | 1.23 | 0.46 | 0.373 |
| filter Dense (32, 0) | 1.21 | 0.46 | 0.379 |
| apply Dense (32, 32) | 98.90 | 88.79 | 0.898 |
| filter Dense (32, 32) | 100.94 | 89.62 | 0.888 |
| apply Dense (512, 32) | 1495.27 | 1422.00 | 0.951 |
| filter Dense (512, 32) | 1536.00 | 1439.83 | 0.937 |
| apply CSR (0, 32) | 8.00 | 1.04 | 0.130 |
| filter CSR (0, 32) | 7.40 | 1.08 | 0.146 |
| apply CSR (32, 0) | 2.19 | 0.71 | 0.324 |
| filter CSR (32, 0) | 1.63 | 0.67 | 0.410 |
| apply CSR (32, 32) | 95.48 | 84.44 | 0.884 |
| filter CSR (32, 32) | 97.62 | 85.75 | 0.878 |
| apply CSR (512, 32) | 1436.42 | 1358.19 | 0.946 |
| filter CSR (512, 32) | 1461.94 | 1367.52 | 0.935 |
| apply_to_list Dense (0, 32) | 9.29 | 1.65 | 0.177 |
| apply_to_list Dense (32, 0) | 1.79 | 1.00 | 0.558 |
| apply_to_list Dense (32, 32) | 115.40 | 103.37 | 0.896 |
| apply_to_list Dense (512, 32) | 1736.69 | 1663.98 | 0.958 |
| apply_to_list CSR (0, 32) | 8.56 | 1.62 | 0.190 |
| apply_to_list CSR (32, 0) | 2.15 | 1.17 | 0.544 |
| apply_to_list CSR (32, 32) | 109.71 | 100.00 | 0.912 |
| apply_to_list CSR (512, 32) | 1669.87 | 1593.56 | 0.954 |

On these nonempty fixtures, Python callback medians improve roughly 5–12%; the
consumer workflow improves roughly 4–10%. Empty cases also improve, with the full
range retained above. Local builds/tests finish before all measurements; unrelated
user applications continue running and load remains recorded. These are bounded
loaded-machine observations, not representative production latency guarantees.
No results headline is added to the main README.

## Remaining finite follow-up

The [original copy-cost plan](matrix-callback-performance-followup-2026-12-14.md)
is updated with completed parts. Dense row-major capture still has a snapshot and
column-order buffer; aligned receiving storage still copies. Wider workloads,
peak/RSS budgets, scalar/vector/SIMD paths and other interpreter/kernel gaps stay
in existing 29.6/29.26/32.1/32.2. Reader/pipeline/storage/conformance priorities retain
their global order; this component does not close their parents.
