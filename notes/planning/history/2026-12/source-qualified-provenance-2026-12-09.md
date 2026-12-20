# Source-qualified provenance — 17.1 implementation slice

Status: bounded identity/version-reference component locally qualified at 4f5893f1.
This foundation receipt preserves its original component boundary. The subsequent
[atomic evidence exit](atomic-evidence-exit-2026-12-09.md) closes 17.1 at 6b6feb5b;
current master inventory is 222 checked / 46 open (35 in scope, 11 deferred).

## Bounded exit

- A validated non-nil UUID namespaces an owner's allocation identities. The
  external identity registry already survives full retention/restore, so its
  optional source field reuses that ownership rather than creating a global
  registry. Native SourceId/FactIdentity are independent of write-origin guards.
- Current/effective/recorded captures, checked view-publication outputs and
  retained group revisions preserve this metadata. TemporalSnapshot.read_view
  exposes the original immutable state without materializing another owner.
- Namespace-partitioned group indexes return stable-fact matches and exact
  supported versions with direct/recursive root node/edge property references.
  Unknown qualified facts return no matches; opaque legacy sources reject a
  completeness claim. No live scans or automatic index maintenance are added.
- Archive v6, qualified group v2, journal initialization/requalification, backup,
  storage checkpoint and owned restores preserve identity. Selected-data graph
  materialization creates a new namespace. Physical write authority stays separate.
- True e43cb8fb fixtures qualify legacy archive/Init-journal behavior. Explicit
  namespace initialization never relabels old immutable/foreign sources. Append
  failpoints include rollback and indeterminate recovery. Existing old-format
  feature-floor tests intentionally use unqualified legacy owners to retain their
  original version-3/4/5 downgrade coverage; modern identity gets its own exit.

## Original remaining parent boundary — superseded by the atomic exit

17.1 is not checked off merely by introducing a key. Combined source-retention /
episode acceptance, the full lifecycle/reclamation fixture and final API exit must
still be qualified. Raw/legacy snapshots without owner metadata are explicitly
unqualified. Pipeline-run provenance remains opt-in and is not implemented here.
17.2 correction/withdrawal remains separate. No new master rows are introduced.

[Public contract](../../../../docs/api/source-identity.md) and
[finite parent inventory](provenance-exit-inventory-2026-12-08.md).

## Local qualification complete

Source **4f5893f1**: **1,855 Rust passes** including ten doctests / **53 ignored**,
strict all-target Clippy, formatting and separate serial process-kill recovery;
fresh unpacked wheel **5,233 Python / one skipped / 52 established warnings**,
**337 documentation examples**, **71 focused Python**. All **506 production
sources / 63 packaged files** match the commit/wheel. Two established unrelated
FFI warnings remain. Python 3.8 grammar and scoped Black/isort pass.

[Local receipt](../../../benchmarks/history/2026-12/source-identity-local-qualification-2026-12-09.json),
[wheel receipt](../../../benchmarks/history/2026-12/source-identity-wheel-qualification-2026-12-09.json).
Fingerprint: `2e879eadd77a8196a807b5e05519549bce829f9a28f82b6447b01bdb3667cd42`.
The new executable API document is explicitly included in the maintained example
gate. Prior e43cb8fb-equivalent [platform qualification](https://github.com/rollingstorms/groggy/actions/runs/48227015514)
passes 21 required jobs / 19 wheels / 505 source comparisons, publication skipped
([receipt](../../../benchmarks/history/2026-12/meta-attrs-ci-qualification-2026-12-09.json)); these changed
Rust/FFI sources require their own final platform run.
