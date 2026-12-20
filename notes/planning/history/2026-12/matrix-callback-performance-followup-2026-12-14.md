# Concrete callback performance follow-up — existing 29.6 / 29.26

## Implemented component — 2026-12-14

Native 7b8383c4 removes intermediate matrix owners/output recapture, moves metadata
through shared initialization, uses column-major output values directly and masks
filter buffers in place. CSR input avoids a second full logical grid. Qualified
native and isolated Python/consumer controls show lower allocation traffic and
latency on the retained fixtures; [exact gates, all observations and remaining costs](matrix-callback-wire-2026-12-14.md).
Dense row-major capture still needs snapshot/reorder buffers; aligned owner storage
still copies. The original candidate list below is retained as historical source
attribution; its receiver/wire/metadata work is implemented, not still unstarted.
Broader 29.6/29.26 remains open with no new stable row or feature deferral.


This is a finite next optimization target within the existing performance rows,
not a new stable checklist item or a correctness blocker for 29.4. The
[qualified callback controls](matrix-direct-closeout-2026-12-14.md) and
[raw observations](../../../../benches/results/matrix-callbacks-2026-12-14.json) expose
real costs in the newly consolidated native callback path.

At 512×32, native bulk preparation requests about 2.4 times the bytes of the
correct per-cell control. The native input/output wire path requests about 4.4
times for dense input and 3.5 times for CSR. It is faster on these loaded nonempty
fixtures, but empty wire cases are roughly 2.0–4.8 times slower. Requested bytes
measure cumulative allocation traffic, not retained/peak heap or RSS. Native
controls exclude Python callback invocation and GIL/thread scheduling.

## Source attribution and bounded changes to try

1. `GraphMatrix.callback_data` currently obtains a logical row-major vector and
   constructs a second column-first vector. Investigate one checked native capture
   in callback order, including implicit CSR zeros, without materializing both.
   Share logical layout/CSR validation; do not substitute per-cell locks for bulk
   access or lose malformed-storage errors.
2. `MatrixCallbackData.apply` reorders callback outputs, then creates an aligned
   dense matrix. Investigate constructing the checked aligned result through one
   bulk write, retaining existing alignment and initialization requirements.
   Do not adopt an ordinary Vec as aligned storage without proving its contract.
3. The FFI untracked path reconstructs GraphMatrix from owned input data; output
   packing captures another numerical vector and reconstructs again. Investigate
   direct native owned callback input/result data so the wire boundary carries
   values/labels once. Owners/tapes stay on their proper thread, and FFI remains
   type/error/callback marshalling. No unsafe Send/Sync workaround.
4. Default coordinate labels are allocated and then replaced with source labels
   during several reconstructions. Measure whether owned metadata can move through
   the native result without regenerating those strings.

These are candidates supported by source inspection, not measured per-stage
allocations. The existing benchmark totals are observed; attributing exact bytes
to individual stages requires separate instrumentation. Avoid claiming every
copy is removable: mutable source isolation, alignment, callbacks and cross-thread
ownership impose real work.

## Acceptance

Keep the eight current dense/CSR/empty fixtures and all 168 observations. Preserve
full values, dense result storage, row labels and duplicate columns, column-first
callback order, every implicit-zero visit, Python exception/type semantics and
explicit tracked rejection. Add independent malformed/layout/source-lifetime and
worker-progress checks only where the proposed change creates a new boundary.

Compare the same correct native baseline, with task builds/tests stopped and
background load recorded. Retain small/empty regressions as well as wins. Measure
actual Python callback/wire time separately before making an FFI speed claim.
Full correctness/source-match gates still apply. Broader representative workload,
SIMD, peak-memory and production budgets remain in 29.6/29.26 and 32.1/32.2.
