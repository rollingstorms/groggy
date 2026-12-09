# Source-qualified provenance — 17.1 implementation slice

Status: implementation and focused native/Python checks pass; full gates pending.
The stable master checklist remains 221 checked / 47 open (36 in scope, 11 deferred).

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

## Remaining parent boundary

17.1 is not checked off merely by introducing a key. Combined source-retention /
episode acceptance, the full lifecycle/reclamation fixture and final API exit must
still be qualified. Raw/legacy snapshots without owner metadata are explicitly
unqualified. Pipeline-run provenance remains opt-in and is not implemented here.
17.2 correction/withdrawal remains separate. No new master rows are introduced.

[Public contract](../../docs/api/source-identity.md) and
[finite parent inventory](provenance-exit-inventory-2026-12-08.md).
