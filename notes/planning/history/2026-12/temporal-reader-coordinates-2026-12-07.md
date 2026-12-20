# Temporal reader coordinates — 2026-12-07

Bounded component of **01.2 / 02.2 / 03.2 / 19.2 / AR1 / AR7.11**.
Keeps the established explicit-state and captured-lineage models; no new policy
question or stable checklist row.

## Component checklist

- [x] Reproduce an explicit sibling-state neighbor read returning current-branch data.
- [x] Route graph neighbor state reads through the requested retained lineage.
- [x] Route graph neighbor/property windows through the end state's lineage.
- [x] Reject reversed, missing and cross-branch window endpoints.
- [x] Apply existing Rust coordinate validation to ten Python index state readers.
- [x] Apply existing Rust range validation to three Python index window readers.
- [x] Add a checked recorded-timestamp range lookup; keep raw Rust compatibility.
- [x] Preserve empty-root and absent-entity results at valid coordinates.
- [x] Verify index reads after owner mutation/drop and from a different Python thread.
- [x] Add concrete Python signatures and an executable documentation example.
- [x] Pass three new Rust and 48 new Python regression cases.
- [x] Record combined-source native, artifact and executable-documentation qualification.
- [x] Complete fresh combined-source platform qualification.

## Reproduced and repaired

With sibling states main=3 and side=4, the explicit snapshot at side had neighbors
`[1, 2]`, but `graph.neighbors_at_commit([0], side)` returned `{0: [1]}` from main.
The current-head temporal index also returned main's data when asked for side or
an unknown future coordinate. Numeric ordering had been mistaken for lineage.

Graph methods now build the index at the requested state or window end. Window
starts must be on that retained first-parent lineage. These reads neither switch
the owner's branch nor publish history. Explicit retained sibling-state reads
are supported, matching explicit snapshots; timestamp selection remains scoped
to the captured lineage.

Python `TemporalIndex` translates existing core `validate_state`/`validate_range`
failures before reading. Ten state methods and three window methods now reject
out-of-lineage coordinates. The timestamp method uses a fallible Rust range
lookup, rejecting reversed bounds. Valid return types and false/empty/None
absent-entity behavior remain. All policy and lookup logic remain in Rust; FFI
performs validation/error translation and output marshalling.

The raw Rust numeric methods and whole-forest constructor remain compatibility
surfaces. Rust callers explicitly validate captured coordinates; neither raw CSR
nor legacy whole-forest indexes become graph-scoped automatically.

## Scope and evidence

`tests/temporal_reader_coordinates.rs` verifies global explicit state selection,
inclusive ranges, empty root, unchanged owner state and recorded timestamp bounds.
`tests/test_temporal_reader_coordinates.py` exercises all fourteen index methods,
sibling/missing/later coordinates, crossed/reversed windows, root and absent IDs,
owner drop and foreign-thread immutable reads. Three Rust and 48 Python cases pass.
`docs/api/temporal-reader-coordinates.md` is in the maintained executable-example
gate. The new test and updated stub pass Python 3.8 grammar.

No temporal index is persisted, rebuilt implicitly, or made live. No GIL-release
or broad throughput improvement is claimed. Broader liveness, API/error/GIL,
algorithm-domain, schema/provenance and service requirements stay open.


## Combined qualification

Final source **ecd88b21** passes **1,816 native / 5,126 unpacked-wheel Python /
330 executable examples**, strict all-target Clippy, root/FFI formatting and
separate serial SIGKILL checkpoint recovery. **505 production source files /
63 packaged Python and stub files** match the pinned runtime and wheel. One Python
skip, 53 native ignored cases, 52 existing Python warnings and two untouched FFI
compile warnings remain explicit. No pre-commit executable/configuration is present.
[Local receipt](../../../benchmarks/history/2026-12/readers-local-qualification-2026-12-07.json),
[wheel receipt](../../../benchmarks/history/2026-12/readers-wheel-qualification-2026-12-07.json).

The raw-reader timing controls are recorded in
[the adjacent component](raw-csr-readers-2026-12-07.md); they do not establish a
new temporal-query performance guarantee. Fresh platform qualification is running
in [run 47955858218](https://github.com/rollingstorms/groggy/actions/runs/47955858218),
with publication skipped by the manual workflow contract. No release is published.
Master inventory remains **218 checked / 50 open / 268 total**.


## Completed reader platform qualification

Source **ecd88b21** passes all **21 required jobs / 19 wheels / 505 production-source
comparisons** in [run 47955858218](https://github.com/rollingstorms/groggy/actions/runs/47955858218).
Fresh native gates, source rebuilding and the platform artifact checks pass;
publication is skipped. [Verified receipt](../../../benchmarks/history/2026-12/readers-ci-qualification-2026-12-07.json).
Full maintained Python/docs run on Linux 3.12; other wheels run scoped
ownership/application checks. Earlier pending statements are historical.
This receipt qualifies ecd88b21, not the subsequent graph-export source 483a6d03.
