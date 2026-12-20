# Explicit message-block result selection — 2026-12-06

Finite correction within existing 30.1 / AR7.8 / AR7.11 / 34.2. Inventory remains
**218 checked / 50 open / 268 total**, with no new master requirement.

The new boundary tests reproduced duplicate stage IDs when applying a preexisting
target: the context moved its original producer into the body while retaining the
same producer in recorded steps. Also, `apply(value)` did not record a result
marker, allowing unrelated later expressions to choose the result implicitly.

- [x] Preserve preexisting producers as imported inputs, with independent IDs.
- [x] Emit an explicit uniquely identified apply marker for each call.
- [x] Select the last explicit apply value, preserving its value before later
  expressions; retain old raw-body fallback when no marker is supplied.
- [x] Resolve imported node/scalar values through the native typed resolver.
- [x] Reject malformed native apply arity at preflight and foreign Python handles
  before capture/allocation.
- [x] Preserve ordered/synchronous visibility, exact values, ordinary/atomic
  publication, optimization options and one-acceptance durable recovery.

Focused tests: **35 new Python cases**, plus boundary/message/stage/property
regressions (**202 passed**, 22 existing validation warnings in the combined
group); **two new native tests** and all **five existing native execution-block
unit tests** pass. Native cases include exact i64, f64, bool, null and text imports,
raw markers with/without output names, later expressions and malformed arity.

[Executable contract](../../../../docs/api/builder-message-apply.md).
Multiple applies select the final result, not intermediate graph publications.
The native resolver owns value semantics; Python only records the explicit body.
Standalone graph stages remain guarded inside message blocks. Flat expansion,
streaming/custom execution and wider alternate-plan contracts remain open.
Final combined source/wheel/platform evidence belongs to the slice closeout.

## Result-retention follow-up

The first cf674cde controls retain measured increases of roughly 5–20% in several
bounded public-call cases, with a mixed 1,000-node opposite-order result. See
[initial raw controls](../../../benchmarks/history/2026-12/builder-message-performance-2026-12-06.json).
The new builder markers now carry no output-variable slot: the native body holds
its selected value directly and moves it to the result. Named raw markers retain
their declared outputs. This avoids an internal per-node map entry and redundant
result cloning. Unnamed raw markers also retain their selected value before a
later expression overwrites the imported local name; the strengthened native case
covers this. Repeated controls and final qualification use the follow-up source.

Final direct-retention source **3baaa08e** passes fresh **1,797 Rust / 4,764
packaged Python / 322 examples**, strict Clippy, serial recovery and **502 source /
62 packaged-file** comparisons. [Final local receipt](../../../benchmarks/history/2026-12/builder-topology-retention-local-qualification-2026-12-06.json).
[Repeated controls](../../../benchmarks/history/2026-12/builder-message-final-performance-2026-12-06.json)
retain new/old ratios **1.006–1.098x**. Most relative costs are smaller than the
initial marker round, but measured overhead remains; separate rounds do not
establish an isolated initial-versus-retention speedup or a production budget.
Platform qualification is recorded in the [combined closeout](builder-topology-closeout-2026-12-06.md).
