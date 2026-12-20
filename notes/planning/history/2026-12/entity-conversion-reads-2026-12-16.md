# Native entity conversion component — 2026-12-16

Runtime **dc5447d56ddadce12c1af858a6a294ca2eb2da2e** completes the bounded native
conversion follow-up within existing 02.2 / 03.2 / 19.2 / AR1 / AR2 / AR7.11.
It follows the qualified [composite readers](composite-entity-reads-2026-12-15.md).
Stable inventory remains **228 checked / 40 open / 268 rows**, allocation
22 shared gates/follow-up / six primary 0.6.1 / one later feature / 11 deferrals.

## Completed boundary

- EdgeOperations.as_subgraph uses canonical captured edge selection and explicit
  checked write ownership. Canonical, meta and compatibility edges share it.
- Conversion preserves exact edge instances, endpoints, properties and loop
  membership after owner mutation/deactivation, including held mutable guards.
- Parallel-edge lookup respects directed orientation, current endpoint revisions,
  distinct loop IDs and active membership. connects retains its separate explicitly
  documented either-direction meaning.
- Ordinary native Node/EntityNode handles now resolve canonical meta references;
  the historical contained_subgraph alias remains when the primary is absent.
- Explicit primary null and absent primary remain different. Both integer forms
  use the existing ID mapping. No managed entity-type rewrite occurs.
- Group expansion shares retained-source resolution with both meta-node wrappers.
  Membership-only records require an explicit source revision. Retained foreign
  values/direction do not confer write authority on the containing owner.
- Compatibility neighborhood expansion preserves its shape, centers/duplicates,
  hops and ID derivation; canonical node expansion keeps its base Subgraph shape.
- Compatibility edge conversion/parallel lookup delegate to canonical helpers;
  duplicated node source reconstruction, metadata reads and contained-entity
  forwarding are removed. No new general-purpose module or interpreter is added.

[API contract](../../../../docs/api/native-entity-conversions.md).
Low-level native execution constructors keep their explicit live contract.
Cold owner capture remains a cost; no new complexity/performance guarantee is made.

## Regression and acceptance evidence

All six original [conversion cases](../../../../tests/entity_conversion_reads.rs) fail
against qualified 0fe26eda before repair. A seventh primary/alias/null control
and one membership-only pinning unit control were added afterward. Baseline and
final fixture hashes are recorded separately; focused reruns are not new headline
passes. The unit proves that pinning creates a new readable revision without
silently upgrading the older membership-only reference.

The strengthened [application workflow](../../../../docs/api/core-release-workflow.md)
also holds query/index/table inputs while one batch rewires an edge away from a
removed node. It then computes paths, weighted distances and numerics from the
old exact selection, restores with a new delta and checks reads after close/reopen.
Its [pre-conversion receipt](../../../benchmarks/history/2026-12/release-read-workflow-qualification-2026-12-16.json)
qualifies the updated harness against 0fe26eda; current qualification reruns it
against this runtime rather than borrowing the older result.

## Qualification

Full local gates pass **1,962 native / 53 ignored**, including 11 doctests in
286 result groups, strict all-target Clippy, root formatting and separate serial
killed-checkpoint recovery. The focused total is 36: seven new integration,
one membership-only unit and 28 existing entity/sampler/related controls.
Fresh unpacked root wheel: **5,463 Python / one skip / 52 expected validation
warnings / 347 documentation examples**. The alternate packaging entry point
passes its 36-case workflow/ownership gate. Both local artifacts match all 63
packaged Python files; all 510 production sources match the pinned runtime.
Python 3.8 stub syntax passes; three existing FFI warnings remain.
[Local receipt](../../../benchmarks/history/2026-12/entity-conversion-reads-local-qualification-2026-12-16.json),
[root wheel](../../../benchmarks/history/2026-12/entity-conversion-reads-wheel-qualification-2026-12-16.json),
[alternate wheel](../../../benchmarks/history/2026-12/entity-conversion-reads-alternate-wheel-qualification-2026-12-16.json).
Focused/serial reruns are not added again to headline counts.

[Platform run 49860652624](https://github.com/rollingstorms/groggy/actions/runs/49860652624)
passes **21 required jobs / 19 wheels**, native gates and source rebuilding;
publication is skipped. The [CI receipt](../../../benchmarks/history/2026-12/entity-conversion-reads-ci-qualification-2026-12-16.json)
independently matches all 510 production files in the downloaded source archive
at exact dc5447d5. Only Linux CPython 3.12 runs the full maintained Python/docs
suite; other wheels run workflow/ownership checks. CI resolves ignored locks
independently. Subsequent documentation-only commits retain the same production
source; no later source changes inherit this evidence automatically.

No Python API/FFI source, storage format or algorithm implementation changed.
No main README performance headline is introduced.

## Release boundary

This closes the native conversion component, not a broad original-vision row.
The [finite read inventory](../../release-read-inventory-2026-12-16.md) records the
supported 0.6.0 gate boundary and existing conformance evidence. Broader reader,
raw-history/domain certification and unrelated consolidation retain their
approved follow-up scope; a known supported-path defect still blocks release.
