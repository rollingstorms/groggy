# Four related-entity adapters — implementation exit, 2026-12-15

Runtime **6bcf7de26f287af33eb1ba222dfd1c8b89f7777b** implements the first named
four-adapter component in the [owner-approved release split](../../release-split-2026-12-15.md).
The broader read gate and original-vision parents remain open. Stable inventory
stays **228 checked / 40 open / 268 rows**, with 22 shared gate/follow-up rows,
six primary 0.6.1 rows, one later-feature row and 11 previous deferrals.

## Completed finite component

- Subgraph.related_entities returns selected nodes rather than an empty placeholder.
- Component/filtered set-backed collections share deterministic selected-node conversion.
- Neighborhood conversion preserves central-only semantics, order and duplicates.
- Frozen results delegate property/topology reads to existing GraphViewEntity;
  connected selections retain explicit live EntityNode handles.
- Recursive captured neighbors retain selected scope, loops and parallel occurrences.
- Captured scalar setters use checked view publication, leaving old reads intact.
- Wrong/inactive live membership, bad centers, stale/unowned writes and same-head
  branch switches reject through existing authorities.
- The additive GraphEntity.captured_view accessor exposes exact read provenance.
- contains_entity requires source identity, including anonymous-capture and legacy
  history controls. Write validation reuses the same private history identity check;
  it retains its additional branch/head/clean/payload guards.

Seven original regression cases failed before repair. Ten integration cases now
cover the component and namespace/branch controls; one additional unit test
covers unqualified legacy history, without silently initializing its namespace.
Existing node/sampler suites remain separate controls. [API contract](../../../../docs/api/related-entity-reads.md).
The internal compatibility bridge adds no parallel property or traversal engine,
new Python method, persistent pin, schema policy or storage format.

## Qualification

Full local gates pass **1,947 native / 53 ignored**, including 11 doctests across
284 result groups. Strict all-target Clippy, root formatting and separate serial
killed-checkpoint recovery pass. The focused total is 22 (ten new integration,
one new legacy unit and eleven existing entity/sampler controls).
Fresh unpacked wheel: **5,463 Python / one skip / 52 expected validation warnings /
347 maintained examples**. All 510 production / 63 packaged Python files match
pinned source/artifact bytes. Python 3.8 syntax passes. No Python/FFI source was
changed; three existing FFI build warnings remain.

[Local receipt](../../../benchmarks/history/2026-12/related-entity-reads-local-qualification-2026-12-15.json),
[wheel receipt](../../../benchmarks/history/2026-12/related-entity-reads-wheel-qualification-2026-12-15.json).
Focused reruns and serial recovery are not added again to the headline count.

[Platform run 49610292750](https://github.com/rollingstorms/groggy/actions/runs/49610292750)
passed **21 required jobs / 19 wheels**, native gates and source rebuilding;
publication was skipped. The [CI receipt](../../../benchmarks/history/2026-12/related-entity-reads-ci-qualification-2026-12-15.json)
independently matches all 510 production files in the downloaded source archive.
Only Linux CPython 3.12 runs the full Python/docs suite; other wheels run smoke
checks. Ignored Cargo locks resolve independently. This qualifies 6bcf7de2;
subsequent runtime changes need their own qualification.

## Actual compatibility costs

The [two-case / 28-observation receipt](../../../../benches/results/related-entity-reads-2026-12-15.json)
retains seven alternating observations per path. Median microseconds:

| Nodes | Canonical construction | Bridge construction | Canonical scan | Bridge scan |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 3.33 | 15.25 | 14.17 | 23.33 |
| 4,096 | 76.17 | 322.08 | 417.92 | 570.17 |

The bridge has real compatibility costs. Direct canonical captured handles remain
available; this does not establish a production throughput budget. Source/binary/
toolchain/configuration hashes and host-load observations are retained. Additional
per-ID/value/source assertions strengthen the verification-only harness after the
runtime commit; measured phases and production bytes are unchanged. Its separate
harness hash is recorded in the receipt.

Both paths return correct owned captured handles. Both membership ordering caches
are retained/warmed. Canonical handles use a contiguous vector; GraphEntity uses
compatibility boxes and dynamic dispatch. Capture, fixtures, warmup, complete ID/
value/source checks and final destruction are outside timing. Construction and
value-scan durations are measured directly, not obtained by subtracting phases.
No old broken-empty baseline, allocation/peak/RSS or production budget is claimed.

## Remaining supported-read gate and next work

The native related-entity surface is finite: **12 implementations**, including
one private captured-node bridge. This inventory is the next composite-reader
boundary; it is not a claim that the complete graph/query/table surface has been
newly certified.

| Implementations | Read contract | Evidence / remaining obligation |
| --- | --- | --- |
| Subgraph, ComponentSubgraph, FilteredSubgraph, NeighborhoodSubgraph (4) | Selected captured members, or explicit connected members; neighborhood centers only | Completed here |
| Private captured node (1) | Recursive neighbors from the same captured selection | Completed here |
| entities::Node, compatibility::EntityNode (2) | Existing live receiver, captured traversal helpers | Prior entity-reader suites; live related neighbors retained |
| entities::Edge, entities::MetaEdge, compatibility::EntityEdge (3) | Ordered live endpoint handles; self-loop endpoints may repeat | Existing endpoint/active-state authority; no new captured edge API claimed |
| entities::MetaNode, subgraphs::hierarchical::MetaNode (2) | Existing live neighbors and/or pinned group contents, according to each wrapper | Failed expansion counterexample below; finish propagation and targeted retained/absent controls |


This closes exactly the four named adapters and their identity/read/write boundary,
not 02.2/03.2/19.2/AR1/AR2/AR7.11 or the whole 0.6.0 read gate. Generic relation_count
still uses the existing allocating trait fallback; it is not advertised as a
constant-time bulk count. The legacy graph_ref shape remains explicit; snapshots
use captured_view and do not infer a data source from that handle.

Next concrete supported-read review is the composite callers in
src/entities/meta_node.rs and src/subgraphs/hierarchical.rs. The
[reproducible diagnostic](../../../experiments/meta-related-error-probe-2026-12-15.rs)
and [observation receipt](../../../benchmarks/history/2026-12/meta-related-error-probe-2026-12-15.json)
confirm one supported failure at this runtime: a canonically created meta-node
with a legacy integer reference to a missing group rejects direct expansion,
but related_entities silently succeeds with a neighbor-only prefix. This is a
counterexample, not a passing conformance test. Hierarchical fallback also uses
filter_map around neighbor construction; its corresponding failure reachability
still needs checking. Propagate meaningful errors while retaining intentionally
absent groups and existing live/pinned-source semantics. These are existing
reader/compatibility obligations, not new stable checklist rows or owner-policy
decisions.

After that bounded read closure, continue the release split's finite supported
mutation/execution inventory. New custom/streaming capabilities, broad throughput
and unrelated architecture work keep their approved follow-up allocation.

Follow-up: [composite-reader repair and qualification](composite-entity-reads-2026-12-15.md)
at 0fe26eda resolves the confirmed neighbor-prefix failure above and the compact
integer-reference case. The diagnostic remains historical evidence at 6bcf7de2.
