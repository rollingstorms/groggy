# Graph neighborhood sampler component — 2026-12-15

Runtime **243c9f0ce620050e0ee3ed1b2666a212f3011ad4** completes the finite four
Graph neighborhood helpers and their raw NeighborhoodSampler entry points in
existing **02.2 / 03.2 / AR1 / AR2 / AR7.11**. This follows the
[node-helper closeout and eight sampler counterexamples](entity-traversal-reads-2026-12-15.md).
**Master unchanged: 228 checked / 40 open / 268 stable rows; 29 release-scope /
11 deferred.** No new stable rows, policy decisions or feature deferrals.

## Completed implementation exit

- [x] Capture receiver values/topology before returning standalone/shared results.
- [x] Bind the capture without reborrowing an outstanding mutable owner guard.
- [x] Validate every explicit seed, including zero-hop/inactive/unknown/mixed inputs,
  before counters or partial batch output.
- [x] Reuse canonical GraphView.within_hops and selected membership validation;
  retire the duplicate sampler BFS and induced-edge implementations.
- [x] Retain direct-result IDs, metadata, seed order/duplicates and zero-hop forms.
- [x] Share one captured source across a multi-neighborhood batch.
- [x] Keep explicit checked writes for actual shared Graph owners; raw pool/space
  snapshots cannot infer authority from an attached unrelated graph.
- [x] Remove Python membership reconstruction that would discard the native pin.
- [x] Add standalone/drop, mutable-guard, retained-value, direction/parallel/loop,
  mixed-invalid, metadata/empty, shared-write and foreign-owner regressions.

The five new baseline cases all failed before the repair. Final suite has seven
new native cases (two additional explicit-authority controls), six existing handle/
traversal checks and seven new Python cases. The fifteen-case focused Python run
also covers existing default-view and component-neighborhood behavior. The foreign
owner is explicitly accepted before checking that raw write_state_id remains
absent; fixture5d4f7bd2 strengthens that proof without changing production source.

[API contract and executable example](../../../../docs/api/entity-traversal-reads.md).
Native Graph wrappers capture through their actual receiver, so no mutable-owner
reborrow is necessary. Raw pool/space calls capture their explicit supplied data
and retained group catalog; they have no accepted-history write provenance.
Standalone results keep GraphEntity's required legacy compatibility handle, but
all selected property/topology reads use the actual frozen source. That handle
is neither a copy of the input graph nor write authority. Live related-entity
conversions retain their separate contract and existing parent scope.

Single and k=1 preserve their content ID. Legacy k=0 keeps ID1 and no edges;
k>1 keeps ID2, unified keeps ID3. Unified zero-hop remains induced, including
loops. Empty multi/unified retain their existing forms; Python keeps empty-center
rejection. Counters preserve the successful per-single plus aggregate-multi
structure. Their durations now time prepared sampling work; end-to-end capture
cost must be measured separately rather than inferred from those counters.

## Qualification

Full local gates pass **1,936 native /53 ignored**, including eleven doctests
across283 result groups, strict all-target Clippy/root formatting and separate
serial killed-checkpoint recovery. Thirteen focused native and fifteen focused
Python checks pass. Fresh unpacked wheel: **5,463 Python /one skip /52 expected
validation warnings /347 maintained examples**. All509 production /63 packaged
Python files match pinned source/artifact bytes. Python3.8 syntax and scoped
Black/isort/FFI rustfmt pass. Three preexisting FFI warnings remain.

[Local receipt](../../../benchmarks/history/2026-12/neighborhood-sampler-reads-local-qualification-2026-12-15.json),
[wheel receipt](../../../benchmarks/history/2026-12/neighborhood-sampler-reads-wheel-qualification-2026-12-15.json).
Focused reruns and serial recovery are not added again to the full native total.
The first candidate3f723158 was superseded by Rustdoc clarification243c9f0c;
its interrupted local run and canceled platform run49578579002 are not credited
as final qualification. Functional sampler code is unchanged by that clarification.

[Final platform run49579225718](https://github.com/rollingstorms/groggy/actions/runs/49579225718)
passed **21 required jobs /19 wheel combinations**, native gates and source
rebuilding; publication was skipped. The [CI receipt](../../../benchmarks/history/2026-12/neighborhood-sampler-reads-ci-qualification-2026-12-15.json)
includes a downloaded sdist matching all509 production files at243c9f0c. Only
Linux CPython3.12 runs the full Python/docs suite; other wheels run smoke checks.
Ignored Cargo locks resolve independently. Later test/harness/documentation
commits retain identical production bytes; their focused checks and harness
hashes are recorded separately.

## Capture costs

[Graph sampler receipt](../../../../benches/results/neighborhood-sampler-reads-2026-12-15.json):
**32 cases /448 observations**, seven per cold/retained mode in alternating order.
These measure first query work even in retained mode: source capture is excluded,
but a new retained source has not yet prepared traversal indexes. Median ranges
over the four helpers, in microseconds:

| Nodes | Scalar property | Owner | Cold source | Retained first query |
| ---: | --- | --- | ---: | ---: |
| 128 | no | standalone | 101.21–133.96 | 27.71–46.46 |
| 128 | no | shared | 82.88–97.92 | 21.46–28.96 |
| 128 | yes | standalone | 92.17–106.58 | 21.50–31.92 |
| 128 | yes | shared | 84.96–96.29 | 18.42–23.79 |
| 2,048 | no | standalone | 849.96–1014.25 | 187.79–221.67 |
| 2,048 | no | shared | 841.62–862.29 | 178.25–187.29 |
| 2,048 | yes | standalone | 911.92–1083.50 | 164.83–193.67 |
| 2,048 | yes | shared | 870.96–917.42 | 160.21–164.79 |

[Existing node-helper followup](../../../../benches/results/entity-traversal-reads-after-samplers-2026-12-15.json)
retains eight cases /112 observations for the changed node-neighborhood adapter
and unchanged path-helper controls. It is a current-runtime rerun, not a matched
old/new-runtime speed comparison.

[Retained source first/repeated query controls](../../../../benches/results/neighborhood-primed-reads-2026-12-15.json)
add four cases /56 observations. Both modes capture outside timing; the prepared
mode first performs and drops a checked neighborhood query while retaining the
same source. Median microseconds:

| Nodes | Scalar property | Retained first query | Retained repeated query |
| ---: | --- | ---: | ---: |
| 128 | no | 15.29 | 2.62 |
| 128 | yes | 12.62 | 1.96 |
| 2,048 | no | 280.62 | 4.92 |
| 2,048 | yes | 221.17 | 4.04 |

Total **616 native observations**. The prepared comparison excludes its earlier
query, including index construction and CPU-cache effects. It does not isolate
allocation alone. It shows why retaining and reusing one capture matters; first
query costs remain real. Primary harness source matches243c9f0c. The additional
prepared-read harness is2f956060; both use identical pinned production bytes.

Both modes return correct frozen results. Retained source acquisition is excluded;
fixture creation, warmup, complete shape/source/property checks and final result
destruction are excluded. Single, ordered duplicate-seed multi, two-hop and unified
calls cover standalone and shared owners, with/without scalar properties.
No broken standalone-result baseline, allocation/RSS/peak-memory measurement,
row-to-row causal property comparison or production-budget claim is made. Source,
binary, toolchain, configuration hashes and host-load interval are retained.
No result headline is added to the main README.

## Remaining parent scope

Alternate related-entity conversions, explicit connected/specialized derivations,
raw-history provenance domains and complete promised reader/liveness/direction/
weight/parallel/loop certification remain in the existing parent rows. Raw
pool/space APIs require coherent caller-supplied storage; they do not infer a
history namespace. Broader Python errors/GIL and capability retirement retain19.2
and AR7.11. The standalone legacy graph_ref representation is explicit rather
than advertised as an owner for immutable snapshot values.

Next priority: reconcile the remaining specialized/related-entity read adapters
against their stated frozen-versus-live contracts, then the existing raw-history
reader/conformance exit. Reuse existing captured authorities and current suites;
do not create new stable rows for each counterexample.

### Concrete next adapter inventory

Source inspection narrows the next existing02.2/03.2/AR1/AR7.11 component to
these four related-entity adapters. This inventory is not a new stable row or
a claim that all live conversions violate their existing contracts.

| Adapter | Current implementation | Next verification |
| --- | --- | --- |
| Subgraph.related_entities | Returns an empty placeholder | Return the selected related nodes through the established read contract |
| NeighborhoodSubgraph.related_entities | Wraps central IDs as live EntityNode handles | Preserve central-only order/duplicates and verify frozen-versus-live source behavior |
| ComponentSubgraph.related_entities | Wraps selected node IDs as live EntityNode handles | Verify captured properties after owner edits/deactivation and explicit live behavior |
| FilteredSubgraph.related_entities | Wraps selected node IDs as live EntityNode handles | Verify captured properties and selected membership after owner changes |

The entry point is src/traits/graph_entity.rs, with implementations in
src/subgraphs/{subgraph,neighborhood,component,filtered}.rs. Reuse the existing
GraphViewEntity/read-source machinery rather than duplicating property or topology
logic. Reproduce the exact contract mismatches first; retain explicit live-handle
behavior, checked write authority, selected membership and current Python return
types. Handle standalone snapshots without treating a compatibility graph_ref
as their data source. Hierarchical/meta adapters remain in the broader subsequent
reader inventory rather than silently included in this four-adapter exit.
