# Ordinary mutation migration — 2026-12-13

Status: **09.4 complete**. Implementation, finite supported caller mapping and
final-source local/artifact/platform qualification pass. Master: **224 checked /
44 open / 268 stable rows; 33 release-scope / 11 deferred**. No new rows or deferrals.
This is the existing **09.4** milestone. Broader **09.4b / 09.4b.2 / 30.1**
execution/facade obligations remain separate.

## Completed in this slice

- Explicit selected native writers enforce exact node/edge membership, including
  parallel edge identities. Existing live owner-wide bulk writeback is preserved
  for historical diff attachments; frozen writes retain their source/membership
  checks. The full suite exposed and corrected an initial mistaken assumption
  that the owner-wide contract was a defect.
- Scoped Python setters decode dictionaries and column forms once, then delegate
  domain validation and acceptance to Rust. The previous dict-only FFI permission
  loop is retired; scoped domain violations use the native ValueError mapping.
  Original bound sources are checked after decoding, so a Python ID conversion
  cannot mutate the owner then sneak a stale selection write through.
- Both meta-node re-aggregation APIs share the retained-source bulk updater.
  All results are computed before writing: one publication, or explicit manual
  staging; invalid output rejects the whole set. First/last follow source ID order.
  The legacy expansion/getter uses the retained revision instead of live owner
  values. No implicit edits to subnodes or group revisions are introduced.
- The [finite composition/writeback map](ordinary-mutation-exit-inventory-2026-12-09.md#final-compositionwriteback-caller-map--2026-12-13)
  identifies each supported authority and its existing qualification. Planned eager
  iterator/custom/alternate facades and request-ID receipts remain explicitly open
  in their existing broader execution/storage rows.

## Evidence

Regressions reproduced invalid scoped column decoding, stale write acceptance
after a mutating Python ID conversion and multiple accepted states for one meta
re-aggregation. Explicit native owner-wide writes were confirmed intentional,
not counted as a defect. Focused native tests pass on the repaired source. The initial scoped Python run passed 32 new cases and the
maintained surface passed 5,317 tests / one skip / 340 examples before the later
meta-node changes; these are intermediate evidence, not final-source qualification.
Intermediate 2f50746b passed packaged Python (5,325 / one skip / 341 examples)
but failed the existing native owner-wide writeback contract test; its matrix
49134476577 is superseded and is not credited as a passing gate. The corrective
source preserves that contract and adds explicit selected native methods, plus
post-conversion source validation. Final-source local results are below; only the new platform matrix can qualify
these changed sources across the release combinations.

### Final local source: 1c7a905e

**1,868 native passes**, including ten doctests / **53 ignored**; strict all-target
Clippy, root formatting and a fresh serial process-kill recovery pass. Fresh
unpacked release wheel: **5,333 maintained Python passes / one skip / 52 established
warnings / 341 executable examples**, plus **93 focused Python cases**. Python 3.8
syntax and scoped Black/isort pass. The three pre-existing FFI warnings remain.

All **506 production files** match the pinned commit, and all **63 packaged Python
files** match the wheel. Production fingerprint:
`4417a96a77307e19fac119ee9d5e58a5d899db927d52a4304efaf5794898932c`.
[Local receipt](../../../benchmarks/history/2026-12/ordinary-mutation-local-qualification-2026-12-13.json),
[final wheel receipt](../../../benchmarks/history/2026-12/ordinary-mutation-wheel-qualification-2026-12-13.json).
The [intermediate wheel receipt](../../../benchmarks/history/2026-12/ordinary-mutation-intermediate-wheel-qualification-2026-12-13.json)
is retained as historical Python evidence only; it does not qualify the failed
native contract on 2f50746b.

Fresh [final-source matrix 49135668200](https://github.com/rollingstorms/groggy/actions/runs/49135668200)
targets **1c7a905e** and now passes all **21 qualification jobs / 19 wheels**,
including source rebuilding and native gates. Its [downloaded/validated receipt](../../../benchmarks/history/2026-12/ordinary-mutation-ci-qualification-2026-12-13.json)
compares all **506 production sources** with local qualification. Only Linux
CPython 3.12 runs the complete maintained Python/docs suite; other wheels run
ownership/application smoke checks. Publication was skipped.

Previous production f544c375 platform run
[48334252377](https://github.com/rollingstorms/groggy/actions/runs/48334252377)
is now verified successful: 21 qualification jobs / 19 wheels, publication skipped.
Its [downloaded and validated receipt](../../../benchmarks/history/2026-12/ordinary-mutation-ci-qualification-2026-12-09.json)
resolves the pending note in the December 9 receipt; it is not reused
as final-source evidence for this slice's changed Rust and FFI code.

## Open boundaries

The benchmark-regression investigation was open at this closeout; the subsequent
[bounded investigation and repairs](../../algorithm-regression-investigation-2026-12-13.md)
now complete Remember todo 130 while retaining broader 32.3 scale work.
This slice establishes write correctness, not a throughput repair.
Timing results remain outside the main README at the owner's request.

### Existing reduction mismatch retained under 29.3

A bounded follow-up reproduced `AggregationFunction::Count` returning **2** for
one explicit Null and one integer, although the enum documents counting non-null
values. This is an existing numerical contract mismatch, not a publication defect:
re-aggregation preserves the reducer's current behavior and still accepts once.
Reconcile the definition with shared count/null contracts and add focused parity
coverage under **29.3**. This finding does not add a row or silently change the
ordinary-mutation exit into a general numerical audit.


Resolved 2026-12-14: the queued Count/Null mismatch is repaired through the shared
non-null value-count kernel, with empty/all-null identities, retained meta sources,
absence, publication and historical/recovery regressions.
[Qualified count/shape slice](array-count-shape-contracts-2026-12-14.md). This
resolution changes no ordinary-mutation milestone boundary or checklist inventory.
