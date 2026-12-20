# Algorithm execution regression — bounded investigation

Status: **bounded investigation completed**, Remember todo **130** complete.
The subsequent [captured-index/corpus closeout](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/captured-read-indexes-2026-12-13.md)
now completes the finite **32.3** analytics baseline. Remaining-work statements below
record the earlier a68d0aad checkpoint, not a reopening of the completed milestone.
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

## Investigation method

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
4. Fix demonstrated avoidable work through existing authorities. Preserve documented
   result checks, immutable prior views, selected topology, time/history semantics,
   one acceptance for writes and error/rollback behavior. Record a measured
   trade-off if an unavoidable contract cost remains; do not disable guarantees
   merely to regain a historical number.

## Bounded exit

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

The implementation and same-session measurements below follow this audit. The
original throughput reports and main README remain unchanged. These new samples
were taken under recorded external CPU load; a quiet-machine budget remains open.


## Repairs and correctness boundary

Production source **a68d0aad** contains two separate commits:

- **6f64597f:** `Subgraph::full_view` binds the canonical current immutable view
  using shared, validated membership. The Python `to_subgraph` factory delegates
  to it rather than cloning full membership sets. It retains the reserved root
  execution ID zero, name, current/manual values, immutable old values, and
  provenance-checked writes. The cache still holds only weak references. Full
  returned scopes can reuse that same validated capture when freezing; the fast
  path requires both membership Arc identities, not matching counts. Subsets
  continue through checked construction.
- **a68d0aad:** PageRank and connected components use the shared selected-read
  validator instead of constructing and discarding unweighted pair maps. Live
  input validation still checks every selected node/edge and endpoint closure;
  immutable inputs already carry that proof. This pair-map work existed in the
  historical source, so removing it is an improvement, not an explanation of a
  newly introduced regression by itself. Weighted shortest paths are unchanged.

New native/Python regressions cover shared capture/weak-cache lifetime, invalid
current topology, mutation invalidation, sparse IDs, directed/undirected input,
manual pending values, old readable topology/properties and stale write rejection.
Unweighted algorithms additionally reject unknown/inactive/outside-endpoint
selections without outputs or writes, while preserving parallels, loops and ignored
nonfinite unused weight attributes. Existing reference-result suites still pass.

## Artifact and measurement provenance

The historical source was rebuilt from its clean detached checkout; current-before
was built before these changes, current-after from a68d0aad. Wheels were separately
unpacked, never installed for comparison. The runner asserts the imported Python
and extension locations. All packaged Python sources match their declared source:
61 historical, 63 before and 63 after. Recorded production fingerprints include
458 historical / 506 current files. The before fingerprint matches the separately
qualified ordinary-mutation source. See the artifact receipt linked below.

Historical root project/crate versions are **0.5.2**, while its nested Python
project and Python `__version__` say **0.5.1**. The retained artifact was built from
its **root** project and has **0.5.2 distribution metadata**; this discrepancy is
recorded rather than relabelled or repaired in the historical source. The initial
nested-project metadata wheel was not used. Each raw report retains both package
attributes and distribution versions. Rebuilding old source with today's compiler
and newly resolved ignored locks does not recreate its October binary/dependency
lock graph.

Both orders use the same maintained harness, seed 42, exact fixture hashes,
NetworkX version, one warmup and five samples per artifact. Every canonical result
matches the reference before timing: component partitions match exactly, and
PageRank uses the maintained per-score bound `1e-8 + 1e-3 * max(abs(actual), abs(reference))`.
The same numerical test applies to all artifacts. The order was historical/before/after, then
reversed, with separate process imports. Explicit OMP/OpenBLAS/vecLib/Rayon thread
environment values were all one. These environment settings do not prove a
particular dependency obeys them. No local builds/tests ran during measurements.
Unrelated user CPU work and system activity continued; CPU model and load are
recorded. These are same-session loaded-machine observations, not quiet-machine
budgets or universal speed guarantees.

## Same-session public-call results

Pooled medians in **milliseconds**, ten raw samples per cell (five in each
order); graph construction excluded, complete result materialization included.
The two round medians and all raw samples remain in the
[comparison/provenance receipt](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/benchmarks/history/2026-12/algorithm-regression-comparison-2026-12-13.json).
The 100k fixture is an extension of the same seeded generator, not an October
fixture. Both rounds' exact hashes match across artifacts. No statistical
confidence or broad library ranking is inferred.

| Nodes / edges | Algorithm | Historical rebuilt | Before | After | Less call time |
| --- | --- | ---: | ---: | ---: | ---: |
| 1k / 2k | PageRank | 1.012 | 2.400 | 1.774 | 26.1% |
| 1k / 2k | Components | 0.627 | 1.916 | 1.415 | 26.1% |
| 10k / 20k | PageRank | 11.510 | 27.912 | 21.735 | 22.1% |
| 10k / 20k | Components | 6.057 | 22.166 | 16.234 | 26.8% |
| 100k / 200k | PageRank | 134.041 | 386.630 | 318.971 | 17.5% |
| 100k / 200k | Components | 84.505 | 338.764 | 265.885 | 21.5% |

All 72 canonical library/algorithm/size/order comparisons pass reference checks;
360 separate profiled controls retain their named timer/counter records. The
100k rounds vary visibly: before PageRank medians 374.7/409.8 ms and after
343.5/316.2 ms. Both improve, but the pooled percentage is an observation under
load, not a stable budget. Raw files live under [benches/results](../../benches/results/).
The [same-binary allocation receipt](../../benches/results/full-scope-preparation-2026-12-13.json)
is separate from these public timings.

## Qualification

Source **a68d0aad**: **1,872 native passes** including ten doctests / **53 ignored**,
strict all-target Clippy, formatting and fresh serial process-kill recovery.
Fresh unpacked wheel: **5,338 maintained Python passes / one skip / 52 established
warnings / 341 executable examples**, plus **59 focused Python cases**. The three
pre-existing FFI warnings remain. All **506 production sources / 63 packaged Python
sources** match the declared revision; Python 3.8 syntax and scoped Black/isort pass.
Production fingerprint:
`1daf05fb5d70b37798f9a3149bd96739fa54312218e1bc09aba057cd61c4981a`.
[Local receipt](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/benchmarks/history/2026-12/algorithm-regression-local-qualification-2026-12-13.json),
[wheel receipt](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/benchmarks/history/2026-12/algorithm-regression-wheel-qualification-2026-12-13.json).

Fresh [platform matrix 49166383931](https://github.com/rollingstorms/groggy/actions/runs/49166383931)
targets production-equivalent **a464813e** and passes all **21 required jobs /
19 wheels**, including native gates and source rebuilding; publication is skipped.
The [downloaded/validated receipt](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/benchmarks/history/2026-12/algorithm-regression-ci-qualification-2026-12-13.json)
compares all 506 production sources with local qualification. The downloaded source
distribution also matches all 506 files. Linux CPython 3.12 runs the full maintained
Python/docs gate; other wheels run ownership/application checks, and source rebuilding
runs smoke. These platform gates do not supply throughput measurements.
The initial a68d0aad run stopped at an existing generated capability count mismatch
from the earlier 09.4 closeout, was cancelled, and is not credited. Regenerating
that count changes no runtime or capability claim. Publication is not requested.

## Cost attribution

The historical `to_subgraph` copied membership and wrapped a **live selection**;
its `PySubgraph::from_core_subgraph` did not freeze or capture read state. Current
calls promise an immutable read capture. The unchanged read-only fixtures make
algorithm results comparable, but the versions do not promise identical snapshot
ownership semantics. In particular, the historical `held_capture` control holds
a live selection object, not a historical immutable pin; it produces little
lifetime effect. This source difference and the current held-input controls
support attributing much of the additional public-call work to the stronger
snapshot boundary, rather than a slower PageRank iteration kernel. Snapshot
correctness is retained; the next optimization targets its implementation cost.

The separate profiled controls isolate an unchanged full input held outside the
measurement from a fresh capture per call. Their public-apply duration excludes
Python score/partition normalization, validation and destruction; it must not be
substituted for the canonical end-to-end duration. Counters overlap.

At 10k/20k, median PageRank `pr.compute` stays about **3.9 ms** across the historical,
before and after builds. The new kernel math is therefore not the dominant
regression in this fixture. After repair, cold profiled public apply is about
**17.8 ms**, versus **6.9 ms** with an unchanged capture held; components is about
**13.3 ms** versus **2.7 ms**. Holding a capture changes the input/cache lifetime;
it is a diagnostic control, not a substitute for normal cold calls. The before
build's PageRank output/wrapping timer is about **2.2 ms**, after about **0.6–0.7 ms**;
components drops about **1.7 ms** to **0.2 ms**. The native pipeline also saves
about **2.7–2.9 ms** on these unweighted inputs. These nested differences must not
be summed as a disjoint accounting of the whole call.

The same-binary allocation control holds topology and allocator constant and
alternates the exact former factory with the shared factory. At 10k/20k with an
existing capture held, requested allocation volume drops **885,103 → 175 bytes**
(**11 → 4 calls**); additional requested peak drops **737,304 → 175 bytes**.
Without a held capture, volume falls **11,639,395 → 10,754,467 bytes** and peak
**8,803,495 → 8,360,808 bytes**. The residual fresh snapshot still performs
**60,044 allocations** on this property-free fixture. These are requested Rust
allocation bytes within scope preparation, not RSS, allocator overhead or full
algorithm memory; timings include instrumentation. No O(1) cold-capture claim.

## Remaining work within existing rows

- **32.3:** cold immutable capture/materialization dominates the remaining public
  regression; investigate columnar/shared snapshot construction through the existing
  read authority. Preserve historical values, source proofs and weak lifetimes.
  Current-after cold calls still trail the rebuilt historical source.
- **32.1/32.3:** obtain quiet-machine repetition and choose workload/latency/memory
  budgets; widen distributions, payloads, history depths and graph/numerical kernels.
  This investigation does not certify the broader scale targets.
- **32.2:** million-fixture archive/recovery and retained-state growth remain their
  own existing obligations. No new master rows or deferrals are introduced.

The main README retains its benchmark link and no result table. Local and platform
qualification are separate from throughput measurements; see the linked receipts
for their exact source and completion boundary.


## Finite next repair candidate: captured read indexes

Source inspection narrows the next cost beyond a generic “make snapshots faster.”
`PinnedReadState::from_snapshot` in `src/state/read_state.rs` eagerly builds and
sorts both neighbor and incident indexes, including temporary pair vectors and
separate neighbor/edge vectors per occupied row. PageRank then builds its own CSR
from selected edge endpoints. A public call can therefore prepare adjacency that
its kernel never reads. The current measurements do not assign an exclusive
fraction of capture cost to this constructor; row-property materialization also
remains. This is a concrete next experiment, not an implemented third repair.

A bounded candidate is to retain eager membership/endpoint validation but prepare
neighbor and incident indexes only on first use, shared within the same immutable
read payload. Preserve sorted aligned edge/neighbor occurrences, directed sinks,
isolates, loops, parallel identities, thread-safe shared reads and existing borrow
lifetimes. Invalid snapshots must still reject at construction, before any reader
or algorithm runs. Do not weaken input checks, replace the weak current cache with
a permanent pin, or change serialization/history semantics.

Exit: directed/undirected retained-read parity and first-use/shared-index lifetime
coverage, full native/packaged/platform gates, and the same historical/before/
after fixtures plus allocation controls. Measure first traversal as well as the
no-traversal algorithm path so moving work is visible. This stays within existing
32.3; no new checkbox or performance budget is introduced.


## Keep the parent exit finite

32.3 should not remain open just because a larger workload can always be imagined.
Reuse the already completed numerical-corpus evidence rather than restart numerical
implementation. The concrete graph-side remainder is the captured-index repair
above, including first-traversal behavior, plus requested-allocation/peak controls
for representative complete graph-kernel calls (the allocation receipt here covers
scope preparation only). Review these alongside the maintained vector/dense/sparse
corpus for a finite analytics closure. Budget selection belongs to 32.1; billion-scale
ingest/history aspirations remain 32.2. They must not silently become an expanding
completion bar for this bounded investigation or every analytics optimization.
