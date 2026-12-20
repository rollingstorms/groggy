# Typed automatic batch fusion — 2026-12-02

Completed correctness component of existing 09.4b.2 / 30.1 / AR7.8. No stable
checklist row is added or broader execution parent closed.

## Reproduced problem

The Python IR compiler automatically replaced `x * y + z` with float-only fused
kernels without proving the operand types/shapes. Imported properties retain their
runtime types. With integer `x=9007199254740993`, `y=1`, `z=0`, the old public
durable pipeline silently stored `9007199254740992.0`. Ordinary checked arithmetic
preserves the exact integer in this case. Some node/scalar combinations also
lowered to a fused kernel that could not accept their shapes.

Scalar detection additionally scanned the whole instruction list rather than the
current contents of a reused register. In-place update inputs were absent from
use counting, allowing fusion to remove a product that a later update still read.

## Change

Source **b895b4c7104044abde24bfacbca425937cfc7887**:

- Track proven f64 scalar/node results at each instruction; invalidate the proof
  on register replacement and in-place updates.
- Use automatic MADD only for proven float node inputs, and AXPY only for the
  supported float scalar/node arrangement. Imported numeric properties remain
  ordinary typed multiply/add; runtime values are not guessed from defaults.
- Count in-place update sources/targets before deciding an intermediate is dead.
- Preserve the explicit fused APIs, native arithmetic, integer overflow-promotion
  policy, storage format and mutation/publication boundaries.

This is a conservative compiler adaptation. It adds no Python graph arithmetic or
second interpreter. It does not complete edge-domain frontend lowering or settle
all numerical domain/error differences between explicit fused and ordinary kernels.
Explicit fused kernels retain their existing finite-input/result requirements.

## Verification

Thirty new public Python cases cover both memory and durable execution: positive
and negative integers above the f64 exact range, maximum i64, overwritten scalar/
node register proofs, immutable retained reads and effective-time recovery, float
MADD/AXPY and unfused node/scalar composition, later in-place reads, and atomic
rollback after a late division-by-zero error. All 93 focused compiler/lowering
cases pass.

At this exact source, local gates pass **1,740 Rust tests** (53 ignored), **4,071
packaged Python tests** (one skipped, 23 established warnings), **310 executable
examples**, strict all-target Clippy, formatting and Python 3.8 syntax. All 500
production sources match the committed archive; all 62 packaged Python/stub files
match the wheel. The serial SIGKILL checkpoint-recovery test passes separately.
[Local qualification](../../../benchmarks/history/2026-12/typed-batch-fusion-local-qualification-2026-12-02.json)
and [wheel receipt](../../../benchmarks/history/2026-12/typed-batch-fusion-wheel-qualification-2026-12-02.json).

[Manual platform run 47032880894](https://github.com/rollingstorms/groggy/actions/runs/47032880894)
passed all 21 qualification jobs, 19 wheels and source rebuilding at this exact
source. The [verified CI receipt](../../../benchmarks/history/2026-12/typed-batch-fusion-ci-qualification-2026-12-03.json)
checks all 500 production sources. Maintained Python/docs suites ran on Linux 3.12;
other wheels ran application/ownership checks and source rebuilding ran isolated
smoke checks. Publication was skipped; no release tag/package publication was made.

## Measured trade-off

Runtime-typed imports now use two checked arithmetic kernels instead of one
float-only fused kernel. A bounded control uses equal fresh graphs with pure f64
properties and measures the complete connected atomic public call. Five samples
follow two warmups; graph/IR preparation and full-result validation are excluded.

Quiet local medians: 1,000 nodes **3.285 → 2.890 ms**; 10,000 nodes **40.454 →
31.378 ms**. These observations do not promise a speedup, unchanged performance,
allocation/RSS or production latency. The [raw receipt](../../../benchmarks/history/2026-12/typed-batch-fusion-performance-2026-12-02.json)
pins both qualified unpacked wheels and the benchmark helper, includes every
sample, and retains a preliminary series that overlapped crash-recovery testing.
The quiet series ran after all local qualification jobs ended. Dynamic dtype
specialization remains part of the existing frontend/execution work if later
measurements justify it; correctness does not depend on an optimistic type guess.

Fixed inventory remains **218 checked / 50 open / 268 total**, including **41
expanded-release rows and nine deferred**. The approved child-topology execution
plan remains the next substantial shared-executor implementation.
