# Native entity traversal read adapters — 2026-12-15

Runtime **61b2edd507b38777f101a7bca5d3b1c80ffda22a** repairs the finite canonical /
compatibility node neighborhood and path helpers in existing **02.2 / 03.2**.
The compatibility wrapper now inherits the shared NodeOperations defaults.
**Master unchanged:228 checked / 40 open / 268 stable rows; 29 release-scope /
11 deferred.** This is a completed component, not closure of either parent.

## Demonstrated problem and resulting behavior

Four native regression cases failed before the correction: unchecked legacy
zero-hop ghost centers were admitted, neighborhood values/topology stayed live,
path outputs stayed live, and read-only traversal panicked under a shared owner
borrow. Empty path requests also skipped inactive/missing source validation.
Canonical and compatibility handles now use the same checked read adapters.

- Source liveness validates even for zero hops or an empty target request. Every
  explicit target validates before search; unreachable active targets are omitted.
- Shared owner reads replace mutable read borrows. No mutation, delta publication,
  node/edge ID allocation or working revision change occurs.
- Neighborhoods preserve specialized metadata, the existing transient ID,
  directed outgoing/undirected incidence and induced parallel/self-loop edges.
- Path requests retain existing default kernel/tie behavior, target order,
  duplicate reachable targets and selected content IDs. A single captured default
  source stays alive through the batch; the weak cache adds no permanent pin.
- Selected reads retain old properties/topology after owner edits/deactivation and
  branch changes. Live node handles and conversions retain their separate contracts.

The creator-thread owner cannot change between traversal and freezing: no callback
or asynchronous yield intervenes. Existing explicit bound-selection write checks
remain authoritative. No new Python node methods, policy decisions or feature
deferrals are introduced. [Native API contract](../../../../docs/api/entity-traversal-reads.md).

## Exact-source qualification

Full local gates pass **1,929 native / 53 ignored**, including eleven passing
doctests across 282 result groups, strict all-target Clippy/root formatting and
separate serial killed-checkpoint recovery. Six focused integration checks
(four regressions and two existing handle checks) and one focused Rustdoc pass.
Fresh unpacked wheel: **5,456 Python / one skip / 52 expected validation warnings /
346 maintained examples**. All **509 production / 63 packaged Python files** match
pinned source/artifact bytes. Python/FFI source is unchanged; platform smoke
qualification, including the Python 3.8 wheels, is recorded separately below.

[Local receipt](../../../benchmarks/history/2026-12/entity-traversal-reads-local-qualification-2026-12-15.json)
and [fresh-wheel receipt](../../../benchmarks/history/2026-12/entity-traversal-reads-wheel-qualification-2026-12-15.json)
retain source/configuration/artifact/log hashes. Focused reruns and serial recovery
are additional checks, not included again in the headline total. Python/FFI source
is unchanged; the executable example is a Rust doctest. Three preexisting FFI
warnings remain.

[Platform run 49542067453](https://github.com/rollingstorms/groggy/actions/runs/49542067453)
passed **21 required jobs / 19 wheel combinations**, native gates and source
rebuilding; publication was skipped. The [verified CI receipt](../../../benchmarks/history/2026-12/entity-traversal-reads-ci-qualification-2026-12-15.json)
includes a downloaded sdist matching **all 509 production files** at 61b2edd5.
Only Linux CPython 3.12 runs the full Python/docs suite; other wheels run smoke
checks. CI resolves ignored Cargo locks independently. This qualifies the pinned
runtime, rather than subsequent source changes. Local capability validation also
covers the final documentation inventory.

## Immutable capture costs

[Raw native receipt](../../../../benches/results/entity-traversal-reads-2026-12-15.json):
**eight cases / 112 observations**, seven observations per mode in alternating
order. Directed chains at 128 / 2,048 nodes, with and without a scalar property.
Median microseconds (three path requests include a repeated far endpoint):

| Nodes | Scalar property | Method | Cold source | Retained source |
| ---: | --- | --- | ---: | ---: |
| 128 | no | neighborhood | 100.38 | 7.42 |
| 128 | no | paths | 311.92 | 226.71 |
| 128 | yes | neighborhood | 100.67 | 5.38 |
| 128 | yes | paths | 151.29 | 105.88 |
| 2,048 | no | neighborhood | 882.46 | 33.62 |
| 2,048 | no | paths | 2,893.88 | 2,295.50 |
| 2,048 | yes | neighborhood | 757.21 | 19.79 |
| 2,048 | yes | paths | 2,309.50 | 1,541.96 |

Both modes return the same correct immutable results. Retained timing excludes
its initial caller-held source acquisition, which has real cold capture cost.
Fixtures, warmup, full result/source checks and final output destruction are
outside timing. There is no allocation/peak/RSS measurement, no comparison with
the former incorrect live output and no representative production budget claim.
Host load, exact source/binary/toolchain/configuration hashes and sample interval
are retained. Row-to-row differences are not attributed to property presence;
case order and host conditions differ. The main README carries no performance headline.

## Remaining parent exit

Direct low-level NeighborhoodSampler/Graph sampler APIs, alternate native entity
conversions, retained raw-history readers and complete liveness/direction/weight/
parallel/self-loop certification remain in existing 02.2 / 03.2 / AR1 / AR2 scopes.
General GraphEntity related-entity conversions still produce live handles; this
slice does not label them frozen. Broader Python API/error/GIL and compatibility
retirement gates retain 19.2 / AR7.11. No stable checklist rows are added.

Next priority is the remaining legacy reader/sampler adapters under the existing
liveness/adjacency exit, followed by existing execution, storage and conformance
work. Numerical performance/workload budgets remain separately open.

The next sampler target is concrete: Graph.neighborhood / multi_neighborhood /
k_hop_neighborhood / unified_neighborhood and their NeighborhoodSampler bodies.
The [standalone current-behavior probe](../../../experiments/entity-sampler-probe-2026-12-15.rs)
and [eight diagnostic observations](../../../benchmarks/history/2026-12/entity-sampler-probe-2026-12-15.json)
reproduce both remaining defects for each helper: unknown seeds are admitted and
otherwise valid selected property reads fail with NodeNotFound through an unrelated
empty fallback owner. These are counterexamples, not passing conformance checks
or additional native test totals, and not a new roadmap row. The finite next exit
is to establish current missing/inactive/empty/mixed input behavior, preserve each method's
neighborhood metadata and statistics, give returned topology/properties a checked
source, exercise directed/undirected loops/parallel and owner-edit/branch cases,
then qualify the resulting source. Neighborhood expansion of an existing connected
wrapper remains a separate caller in that same existing sampler/adapter scope.

Implementation review notes for that next target: Graph.into_shared() wires the
existing weak self-reference; standalone Graph values have none. Graph sampler
methods also run through &mut Graph, so calling result.freeze() against that same
shared owner's outstanding mutable guard would introduce a borrow panic. Capture
through the current Graph receiver and bind the selected frozen source directly;
reuse existing checked view/selection authorities instead of another traversal
implementation. Preserve the existing statistics and per-method metadata/IDs,
preflight whole explicit seed batches, and distinguish a real write owner from
standalone read provenance. Test both standalone and into_shared invocation paths.
These are implementation constraints to verify, not a newly accepted owner policy.

The next sampler component was subsequently [implemented and qualified separately](neighborhood-sampler-reads-2026-12-15.md).
The counterexamples above describe61b2edd5; they are not current sampler behavior.
