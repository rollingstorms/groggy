# Algorithm execution regression — bounded investigation

Status: **open**, existing **32.3** (analytics scale), Remember todo **130**.
This records the known December 9 finding; it adds no master row, release policy
or performance budget. Main README timing summaries remain omitted by owner request.

## Observed evidence

The [December 9 receipt](../../benches/results/algorithm-comparison-2026-12-09.json)
records Groggy 0.6.0 against the same comparison-library versions, seed and fixture
hashes as the [October 27 receipt](../../benches/results/algorithm-comparison-2026-10-27.json).
At 10,000 nodes / 20,000 edges, observed median PageRank and connected-components
calls took 2.54x and 3.59x the historical Groggy times. Those are separate runs,
not a controlled causal comparison. Both include public execution and complete
result materialization, exclude graph construction, and validate algorithm outputs.
LPA methods are not equivalent-algorithm rankings; this harness measures no memory.

The historical source is `a48c0ed08abb64c2d9d6f1d3ca595a9efd3d1c77`;
both crate manifests at that commit declare 0.5.2. The December 9 comparison
source is `cd2585a03c3b7d724f0646ba52bfa627f792efba`. The newly qualified
ordinary-mutation source is tracked separately in its closeout; do not relabel
December 9 samples as measurements of later changes.

## Finite next slice

1. Rebuild historical and current sources in isolated checkouts/environments.
   Record exact source, extension/wheel hashes, interpreter, library versions,
   machine/CPU, thread controls and background-work conditions. Confirm imports
   resolve to the intended artifact. A Git revision alone is not binary proof.
2. Run identical fixtures and validation with the maintained comparison harness,
   the same warmup/sample policy and no concurrent builds/tests. Retain all raw
   samples, including unfavorable results. Alternate version order to expose
   warm-cache or machine effects. If an old API cannot run an identical operation,
   name that boundary and do not manufacture equivalent timing claims.
3. Attribute the public-call cost before optimizing: Python validation/build,
   FFI setup/marshalling, immutable capture/selection preparation, native indexing/
   CSR construction, algorithm computation and output materialization. Existing
   `return_profile=True` exposes Python/FFI/pipeline timers and PageRank counters;
   counters can overlap and must not simply be added as exclusive time. Use native
   workload controls where needed to distinguish kernels from API overhead.
4. Fix demonstrated avoidable work through existing authorities. Preserve exact
   result checks, immutable prior views, selected topology, time/history semantics,
   one acceptance for writes and error/rollback behavior. Record a measured
   trade-off if an unavoidable contract cost remains; do not disable guarantees
   merely to regain a historical number.

## Exit for this investigation

A reproducible same-session comparison, a defensible breakdown of the slowdown,
and validated before/after evidence for any repair (or explicit remaining causes
and trade-offs). Memory claims require appropriate allocation/peak measurement;
a before/after RSS delta is insufficient. This closes the bounded investigation,
not all of 32.3's numerical/graph scaling obligations.

## Source/timer boundary review — December 13

Reviewed at source `1c7a905e`; no performance fix or controlled comparative timing
is claimed. Local correctness qualification is complete. Sustained pre-existing
background CPU work was observed during this session, so this is not a suitable
quiet-machine control run; no other application was stopped. This observation
does not establish the load during the December 9 run.

- Python `Graph.apply` in `python-groggy/python/groggy/__init__.py` calls
  `to_subgraph()` before the pipeline call. That FFI method in
  `python-groggy/src/ffi/api/graph.rs` clones full node/edge membership sets, then
  freezes the scope. Its cost is outside the pipeline's native `run_time` timer.
  Compare this path with reuse of an explicitly captured unchanged input. The
  existing `GraphView::all` / `Subgraph::from_frozen_view` authority shares full
  membership; investigate adapting this route without changing source pins,
  returned membership, root-scope identity or invalidation semantics.
- `AlgorithmFrame::new` in `src/algorithms/read.rs` validates and adapts the
  incoming source before PageRank starts `pr.total_execution`. This work is
  therefore not part of that counter. Readonly execution still enforces matching
  current provenance; it is not permission to substitute live values for history.
- PageRank calls `checked_dijkstra_weights(..., None)` before its first named
  phase. `checked_pairs` builds a pair-weight map that PageRank then discards.
  This is a specific allocation/validation candidate, not a proven cause: the
  October source already contains that call. Preserve complete endpoint/liveness
  rejection if considering a validation-only replacement.
- `pr.compute` is the power-iteration portion; `pr.build_csr` excludes the
  separately tracked endpoint duration, while `pr.csr_cache_miss` includes both.
  These counters overlap. Use cache-hit/miss counts rather than assume warm
  public calls reuse the same execution scope.
- The FFI timer named `ffi.outputs_marshalling` in
  `python-groggy/src/ffi/api/pipeline.rs` actually covers creation of profile
  dictionaries, output conversion **and** wrapping/freezing the returned subgraph.
  Do not interpret it as only score-vector conversion. Python pipeline run/build
  totals also overlap with their native children.

Next: reproduce on a quiet machine with isolated historical/current artifacts,
then measure these named candidates before selecting a repair. The original
throughput reports and main README remain unchanged by this diagnostic review.
