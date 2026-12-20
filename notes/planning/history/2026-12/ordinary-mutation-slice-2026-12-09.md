# 09.4 ordinary mutation slice — qualified 2026-12-09

Source **f544c375** (implementation b42d754a / 205b4fda). **09.4 remains open**;
this finishes two demonstrated public-boundary defects and records a finite caller
exit, rather than treating every adjacent audit finding as a new requirement.
Master: **223 checked / 45 open; 34 release-scope / 11 deferred**. No new rows.

## Repairs

1. Native `Graph::load_from_path` now matches ordinary publishing defaults and
   Python loading. Valid nonempty active contents become one clean imported state
   with new clocks; empty imports stay at state zero. Explicit
   `load_manual_from_path` preserves deferred assembly; the publishing loader is
   a compatibility alias. Typed/sparse legacy IDs, values, direction and ordinary
   continuation are covered. Retained recovery is a distinct API.
2. Node/edge accessor column assignment uses one native bulk setter at every
   size. The FFI's <=10 scalar loop and >10 Python re-encoding path are retired.
   This prevents multi-publication and partial-prefix acceptance on a bad later
   semantic value. Typed values, existing accessor ID order, empty input, manual
   pending work and immutable prior reads are retained. The tests deliberately
   use accessor IDs rather than impose ascending order.

[Native defaults](../../../../docs/api/native-mutation-defaults.md),
[column contract](../../../../docs/api/accessor-column-writes.md), and
[finite remaining inventory](ordinary-mutation-exit-inventory-2026-12-09.md).
The latter accounts for inspected root, trait and explicit unsupported pooled
paths; the composition/writeback public caller map remains to finish.

## Qualification

**1,863 native passes** including ten doctests / **53 ignored**, strict all-target
Clippy, root formatting and fresh serial process-kill recovery. Fresh in-tree
extension / unpacked wheel: **5,285 maintained Python passes / one skipped /
52 established warnings**, **340 executable examples**, **43 focused Python
passes**, **two focused native import cases**. Python 3.8 grammar and scoped
Black/isort pass. Two established unrelated FFI warnings remain.

All **506 production files / 63 packaged Python files** match source/wheel.
Fingerprint: `72ca9da778f45625af4e4ae2ec6ca5a63d0f42333af0a3f023abc9f750232803`.
[Local receipt](../../../benchmarks/history/2026-12/ordinary-mutation-local-qualification-2026-12-09.json),
[wheel receipt](../../../benchmarks/history/2026-12/ordinary-mutation-wheel-qualification-2026-12-09.json).
Fresh [final-source platform qualification](https://github.com/rollingstorms/groggy/actions/runs/48334252377)
targets f544c375 and remains pending at this closeout. Two superseded intermediate
runs were cancelled after later source/fixture changes; neither is credited as a
passing gate. No publication or universal throughput guarantee.

## Completed provenance platform gate

Production **6b6feb5b** has its own completed
[21-job / 19-wheel qualification](https://github.com/rollingstorms/groggy/actions/runs/48329212521),
with **506 production sources** compared, source rebuild passed and publication
skipped ([receipt](../../../benchmarks/history/2026-12/evidence-ci-qualification-2026-12-09.json)).
Only Linux CPython 3.12 runs the full maintained Python/docs suite; other wheel
jobs run ownership/application smoke checks. That run predates the added 17.2
lifecycle fixtures and these newer ordinary Rust/FFI changes; its result is not
reused as their final-source qualification. The final run includes the corrected
accessor fixtures and the new lifecycle workflow.
