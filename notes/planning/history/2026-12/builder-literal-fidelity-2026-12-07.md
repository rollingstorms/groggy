# Preserve literal/default domains during loop compilation

Existing 30.1/AR7.8/29.3 compatibility component; no master row added. This is
independent of the deferred machine-code JIT decorator.

## Reproduced failure and correction

A public legacy builder loop initializing `9007199254740993` returned
`9007199254740992.0`: automatic lowering coerced the integer through a float-only
register field. Similar coercions changed bool/null/text defaults or failed
before optional compilation could return to ordinary native execution.

The compiler now permits only finite f64 values in float-only constant,
initialization and missing-attribute default fields, including declarative
expression constants. It returns no optional plan for other domains; the builder
retains ordinary native execution. This preserves exact integer values and types,
null/bool/text initialization/defaults, existing native arithmetic/promotion and
canonical publication. No Rust/FFI change, new executor or silent mixed program.

Typed imported register values still preserve integer domains and execute through
the existing checked native kernels. Finite f64 literal/default paths still
compile. Existing compiled scalar/map fixtures now spell intentionally f64 register
literals as floats; they continue testing the same compiled native operations.
Alias-import fixtures exercise both compiled f64 and ordinary integer routes. New tests separately prove integer fallback,
actual published types, durable recovery and late-error rollback.

## Qualification and limits

Focused suite covers all five float-only literal/default routes, invalid/nonfinite
controls, IR/legacy initialization, node/edge missing defaults, declarative
constants, exact arithmetic imports, durable reopening and atomic rollback.
Full exact-wheel/source qualification will be recorded after gates complete.

Automatic integer-literal/default programs can now be slower because they use the
correct ordinary path. No elapsed-time or universal performance claim is made.
There is no blanket integer ban and no change to explicit native instruction
formats. Wider compiler/effect vocabulary and machine-code JIT remain open in
existing parent scope.

## Ordinary-loop export validation follow-up

The full suite caught the frontend validator assuming that post-loop named values
always came from register exports. Once faithful integer fallback retained an
ordinary body, this incorrectly rejected a valid alias created inside that body.
Validation now shares one loop-definition helper: ordinary successful positive
loops expose their actual named outputs/aliases (including nested loops),
compiled bodies expose only explicit named stores, and zero-count loops expose
only initialized carries. Temporary registers remain private. Native execution
is unchanged. Focused combined compatibility checks pass **254 cases**; the final
accepted-source exact-wheel gate is still required.

## Final local qualification

Final accepted source **4111291d** passes **5,078 packaged maintained Python cases /
329 executable documentation examples**, one skip and 52 visible existing
validation diagnostics. All 505 production sources and 63 packaged Python/stub
files match pinned bytes; sixteen changed Python files accept Python 3.8 grammar.
[Local receipt](../../../benchmarks/history/2026-12/builder-literal-exports-local-qualification-2026-12-07.json),
[wheel receipt](../../../benchmarks/history/2026-12/builder-literal-exports-wheel-qualification-2026-12-07.json).

Earlier focused source ef27a124 exposed the four full-suite compatibility failures
that motivated the export/fixture follow-up; its failed gate is not qualification
for the final source. All final Rust/FFI bytes and tracked build inputs match the
completed source 9973bcfc native gates: 1,807 tests (ten doctests included),
53 established ignored cases, strict all-target Clippy, root formatting and
separate serial recovery. That reuse is explicitly verified, not described as a
fresh native run. Final platform CI must qualify its own combined source.
No tag, release publication or main merge. Broader rows remain open.

## Measured automatic-loop controls

[Pinned-wheel controls](../../../benchmarks/history/2026-12/builder-literal-fidelity-controls-2026-12-07.json)
compare dbae6733 and final 4111291d in both orders, with helper/wheel/source hashes,
168 measured samples / 336 timed calls and 96 warmup calls. Each call initializes
values, runs four native iterations, attaches transient outputs and converts the
Python profile. Setup and exact value/type/head assertions are outside the timer.
Local builds/tests were stopped; the host was otherwise unisolated.

| Nodes | Mode | Old forward/reverse ms | Final forward/reverse ms | Correct final value/type? |
| --- | --- | --- | --- | --- |
| 1,000 | f64 | 0.499 / 0.488 | 0.509 / 0.593 | Yes |
| 10,000 | f64 | 4.932 / 5.800 | 4.895 / 4.806 | Yes |
| 100,000 | f64 | 80.837 / 85.859 | 89.240 / 87.032 | Yes |
| 1,000 | i64 | 0.584 / 0.486 | 0.454 / 0.515 | Yes |
| 10,000 | i64 | 5.790 / 5.392 | 5.232 / 5.283 | Yes |
| 100,000 | i64 | 81.664 / 82.635 | 76.403 / 80.004 | Yes |

Both sources serialize identical register plans for the f64 controls; observed
final/old ratios span **0.829–1.216x**, so these noisy local controls establish no
universal regression bound. Every old i64 case produces the wrong floating value
`9007199254740992.0`; every final case produces exact integer `9007199254740997`.
Old i64 timing is explicitly not an equivalent-computation baseline and supports
no speedup claim. No allocations/RSS, production workload or latency budget is
measured. Existing broad throughput rows remain open.

## Final platform qualification completed

[Run 47899391401](https://github.com/rollingstorms/groggy/actions/runs/47899391401)
passes all **21 required jobs / 19 wheels / 505 production-source comparisons**.
[Verified CI receipt](../../../benchmarks/history/2026-12/builder-literal-exports-ci-qualification-2026-12-07.json).
Workflow head **5c2d4501** has the same production bytes as final source
**4111291d**. Fresh native gates and source rebuilding passed; publish was skipped.
The full maintained Python/docs suite runs on Linux CPython 3.12; other wheels
run scoped ownership/application checks, including the final macOS Intel Python
3.8 wheel. This result qualifies the combined source, not just the earlier
grouped/strategy implementation.

All implementation, tests, receipts and responsibility-review notes are committed.
No tag, release publication or main merge. Fixed facade inventory **8/9 completed**;
master remains **218 checked / 50 open / 268 total**, with no added rows. The
owner decision to defer the decorator until machine-code JIT is recorded in `builder-compiled-contract-2026-12-07.md`.
