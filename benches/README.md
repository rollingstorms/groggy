# Benchmarks

## Shared archive dependency collection — December 18, 2026

[24 matched nested-source observations](results/shared-source-walk-2026-12-18.json)
compare frozen ba425a26/current d6959170 wheels using the unchanged maintained
chain fixture. Three fresh processes per variant/depth alternate order at
8/32/128/512 levels. Every layer and original leaf identity/value is checked after
recovery. [All outcomes, timer/RSS bounds and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/shared-source-walk-2026-12-18.md).
This measures the shared dependency collector; full buffers and wider workloads
remain. Main README timing headlines stay unchanged.

## Streamed source identity — December 18, 2026

[Matched 1k sources](results/source-identity-streaming-2026-12-18.json) and
[matched 10k sources](results/source-identity-streaming-larger-2026-12-18.json)
retain 12 fresh alternating observations each. At 10k nodes/equal edges, requested
save/reopen peaks fall 818.3/651.6 → 662.1/495.4 MB, with unchanged recovered live
bytes. [Small public-call controls](results/source-identity-small-controls-2026-12-18.json)
retain overlapping timing ranges. [Current six-case corpus](results/source-identity-corpus-2026-12-18.json)
passes all 24 fresh processes. [Implementation, all outcomes and limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/source-identity-streaming-2026-12-18.md).

`nested_source_archives.py` verifies every frozen chain layer after dropping
original owners and reopening. Nine fresh processes pass at depths 8/32/128.
Run with the rebuilt in-tree extension, `--depth 128` and a new `--output` path.
`retained_source_journal.py` also passes three current 1k-source processes, with
17,000 rows and 68 references checked per process. These are bounded warm-cache
baselines; no arbitrary-depth, memory-budget or matched journal speedup claim.
Main README timing headlines remain unchanged.

This is the home for Groggy's maintained performance tools, run commands and
recorded results. Python comparisons and native Rust workloads have different
measurement boundaries; each result should be read with its fixture and metadata.

## Journal workflow baselines — December 18, 2026

[Current results and timer boundaries](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/journal-workflow-baselines-2026-12-18.md)
rerun the existing durable program, explicit checkpoint and optional request-receipt
fixtures on qualified b6742b0f. Six fresh native processes and twelve public batch
cases pass, with thirty identical retries. [Native data](results/journal-workflow-baselines-2026-12-18.json)
and [public data](results/durable-request-receipts-2026-12-18.json) retain provenance
and scope. These are local warm-cache/scalar baselines, not general budgets or a
before/after speedup. Current engine source/API/manifests remain unchanged.
The new `retained_source_journal.py` fixture also passes three fresh 1k-node
vector/text source processes, verifying every frozen row/reference after recovery.
Run it with the active in-tree build and a new `--output` path; `--nodes`,
`--revisions` and `--copies` control its bounded fixture.

## Frozen-source payloads — December 18, 2026

[12 alternating comparisons](results/frozen-source-typed-values-2026-12-18.json)
use an unchanged 1,000-node/equal-edge source, 17 vector/text revisions and 68
referencing meta-nodes. Requested save/recovery peaks fall 372.8/314.8 → 222.7/164.6
MB; recovered live requested bytes are unchanged. [12 one-node public-Python controls](results/frozen-source-small-controls-2026-12-18.json)
retain modestly higher small-call medians with overlapping ranges.
[Implementation, old-reader compatibility, qualification and limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/frozen-source-typed-values-2026-12-18.md).
Both [before](results/retained-archive-corpus-2026-12-18.json) and
[after](results/retained-archive-typed-source-corpus-2026-12-18.json) six-case corpus
passes retain 24 observations each. All observations, including the initial
small-control harness error, are retained. Main README timing headlines stay
unchanged; requested allocation and process RSS are separate measurements.

## Retained-history and payload corpus

`retained_archive_scale` and `retained_archive_allocations` share one fixture with
three explicit cases: sparse property revisions on a ring (`history`), a hub with
256-dimensional f64 vectors and 1,024-byte text (`payload`), and independently
owned frozen source revisions reused by four evidence nodes each (`groups`).
Every revision updates 10% of source nodes and edges at an explicit effective
time. The fixtures check retained values, exact vector contents, endpoints,
immutable initial captures and, for history/payload cases, selected effective
states and the saved seed branch. The group case checks every reference, source
identity and frozen source values
after the source owner is dropped. Archive save includes its existing full
validation and sync. Recovery checks run separately from the recovery timer.

Run an individual case with the normal benchmark command:

```sh
cargo bench --locked --bench retained_archive_scale -- history 10000 128
cargo bench --locked --bench retained_archive_scale -- payload 10000 16
cargo bench --locked --bench retained_archive_allocations -- groups 1000 16
```

For repeatable fresh-process measurements, build both targets, then stop local
builds/tests before running `python3 benches/run_retained_archives.py`. Supply
`--binary` and `--allocations-binary` with the executable paths from Cargo's build
output, and a new `--output` report path. `--smoke` selects 20-node fixtures;
otherwise the maintained six-case corpus uses 100–10,000 source nodes and up to
128 revisions. The default is three plain observations and one separate allocation
diagnostic per case. The runner retains failures, raw output, per-process peak
RSS, source/binary hashes and host context; it refuses to overwrite a report.
A timeout kills the entire measurement process group before any next attempt.
Run `python3 benches/test_retained_archive_runner.py -v` for failure/timeout
controls. No additional Python package is required. A candidate-only corpus
establishes a baseline, not a before/after speedup or a general memory budget.

## Typed archive payloads — December 17, 2026

[Matched 10k/100k report](results/archive-typed-values-2026-12-17.json) records
32 processes with the unchanged native workflow. At 100k nodes plus 100k edges,
requested save/recovery peaks fall 35.2%/53.3%; plain process RSS medians fall
867,532,800 → 595,001,344 bytes. [Six million-scale plain controls and two
allocation diagnostics](results/archive-typed-values-million-2026-12-17.json)
retain their own outcomes and host/VM/disk context. [Changes, compatibility and
qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-typed-values-2026-12-17.md). These are
scoped observations, not general production performance budgets. Main README
timing headlines remain unchanged.

## Archive allocation follow-up — December 17, 2026

[Paired allocation/timing report](results/archive-validation-memory-2026-12-17.json)
uses the unchanged workflow at 10k/100k: 32 independent processes across
instrumented and plain variants. At 100k, each archive save/recovery avoids
236,372 allocation calls and about 42.6 MB of allocation volume. Save requested
peak falls only about 1.3%; recovery peak is unchanged, and whole-process RSS
results are mixed. [Changes, all samples and limits](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-validation-memory-2026-12-17.md).
This completes two disposable-copy removals, not a general memory-budget goal.
[Six million-node/equal-edge controls](results/archive-validation-million-2026-12-17.json)
reuse the same plain binaries, with host/VM pressure and all outcomes retained.
Two separate allocation diagnostics show unchanged million-scale requested peaks;
plain RSS medians increase after the change. This is an allocation-work improvement.

The prior report's explanation of a retained temporal plan is corrected:
`read_view(self)` consumes its plan before save. Original measurements remain
unchanged, with an explicit interpretation erratum in that report.

## Release-core workflow rerun — December 16, 2026

[Current 1k/10k/100k report](results/release-core-workflow-2026-12-16.json) retains
15 independent process observations using the existing directed-ring ingest,
captured query/index/traversal, effective-read and archive-recovery harness.
[Measurements, qualification and limits](../notes/planning/release-storage-inventory-2026-12-16.md)
include source/binary hashes, host load and whole-process RSS ranges. This is a
small-scalar, two-version workload; it makes no matched old/new speed, general
memory budget, large-history or journal-throughput claim. Main README timing
headlines remain unchanged.

## Algorithm comparisons

[algorithm_comparison.py](algorithm_comparison.py) compares Groggy, NetworkX,
igraph and NetworKit on identical seeded, undirected, unweighted simple graphs.
Each fixture has exactly two connected components. PageRank and connected-
components results are checked against NetworkX before timing. Betweenness is
available explicitly for graphs of at most 300 nodes. LPA is checked for valid
partitions and reports modularity; its different update/stopping rules mean those
times are not an equivalent-algorithm ranking.

From the repository root, using the Python environment with the release extension:

```sh
maturin develop --release --manifest-path python-groggy/Cargo.toml
python benches/algorithm_comparison.py \
  --sizes 1000:2000,10000:20000 --repeats 5 --warmups 1 \
  --output /tmp/groggy-algorithms.json
```

NetworkX is required for reference validation; igraph and NetworKit are optional
and skipped when unavailable. No dependencies are installed by the script. Use
`--libraries groggy networkx` for a smaller comparison. To include betweenness,
select a small fixture, for example `--sizes 100:200 --algorithms betweenness`.
Output is written only with `--output`; overwriting requires explicit `--force`.
The script can be invoked by absolute path from another directory as well.

### Isolated historical/before/after comparisons

[algorithm_artifact_run.py](algorithm_artifact_run.py) runs the maintained PageRank
and connected-components comparison against a separately unpacked wheel without
installing it. It asserts package/extension import locations and records the
extension hash, declared runtime source, current harness hash/revision, CPU/load
and explicit thread environment. Build provenance must be established separately;
`--source` is a declaration, not an inference from a binary. Use fresh output paths.

```sh
python -m zipfile -e /path/to/groggy.whl /tmp/groggy-artifact
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 \
  python benches/algorithm_artifact_run.py --artifact /tmp/groggy-artifact \
  --source FULL_SOURCE_SHA --phases --output /tmp/groggy-isolated.json
```

`--phases` adds separate profiled public-call controls, including reuse of a held
unchanged full input. These follow the canonical timed comparisons; their timing
boundary differs, and nested counters must not be added as exclusive durations.
Alternate artifact order and stop local builds/tests before measurement. Record
background load rather than stopping unrelated user applications. Requested native
allocations can be measured separately with `cargo bench --bench full_scope_preparation`;
its same-binary former/current preparation controls include allocator instrumentation
and distinguish a fresh capture from reuse. They do not measure process RSS.

### Captured-read repair and analytics closeout: December 13, 2026

[Qualified corpus and full trade-offs](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/captured-read-indexes-2026-12-13.md)
complete checklist **32.3** within its finite measurement scope. Source **4c2a7de5**
passes local/native/packaged checks and all **21 release qualification jobs / 19
wheels**. The existing 55-case numerical corpus is rerun (385 finite checksum
matches), alongside nine native capture/read/kernel phase families at three sizes.

Observed public PageRank calls took about **31–38% less time** and components
**39–46% less time** than the previous qualified source on 1k/10k/100k synthetic
fixtures, in both artifact orders under recorded external load. At 10k/20k,
capture-only requested allocation volume is **11.79 → 7.14 MB**; complete consuming
native kernels also use less requested volume and peak. These are decimal MB of
requested Rust allocations, not RSS or a whole-process memory budget.

First index construction moves to its consumer. Repeated bare-row lookups remain
allocation-free but pay measured synchronization overhead; the 1k capture-plus-both
traversal case measured about 6% longer, while that combined case improved at 10k
and 100k. All raw samples and unfavorable results are retained. Current historical
comparisons also retain the old live-selection versus new immutable-capture
contract boundary. These observations are not universal speed guarantees.

Native controls: `cargo bench --bench captured_read_kernels`. Public artifact
commands use the isolated runner above; numerical commands reuse the maintained
corpus below. The main README contains no new timing headlines.

### Regression investigation: December 13, 2026

[Findings, source/artifact provenance and remaining costs](../notes/planning/algorithm-regression-investigation-2026-12-13.md)
record rebuilt historical, current-before and current-after artifacts in both
orders, with all raw samples retained. Reference-result checks pass at 1k/2k, 10k/20k
and 100k/200k nodes/edges. Repairs share validated full captures, avoid repeated
full-result membership validation and remove discarded unweighted pair maps.

Observed current-before → after public-call median milliseconds:

| Nodes / edges | PageRank | Connected components |
| --- | ---: | ---: |
| 1k / 2k | 2.400 → 1.774 | 1.916 → 1.415 |
| 10k / 20k | 27.912 → 21.735 | 22.166 → 16.234 |
| 100k / 200k | 386.630 → 318.971 | 338.764 → 265.885 |

Ten pooled samples per cell; sustained external machine load, explicit thread
environment values one, no local builds/tests during timing. Cold calls remain
slower than historical; PageRank kernel time is nearly unchanged at 10k/20k.
Capture reuse is a separate diagnostic control. Requested scope-preparation
allocations at 10k/20k with an unchanged capture held drop 885,103 → 175 bytes;
that does not describe cold snapshots or whole-process memory. These observations
are not quiet-machine budgets or general speed guarantees. The main README
continues to link here without result headlines.

### Earlier run: December 9, 2026

[Full JSON report](results/algorithm-comparison-2026-12-09.json): freshly built
Groggy **0.6.0**, NetworkX **3.2.1**, igraph **0.11.9**, NetworKit **11.0.1**;
macOS 26.3.1 arm64, Python **3.9.6**, seed **42**, one warmup and five measured
samples. Source revision: `cd2585a03c3b7d724f0646ba52bfa627f792efba`.
The fixtures' hashes match the October baseline. Median **milliseconds** include
the public algorithm call and result materialization; graph construction is
excluded.

| Nodes / edges | Algorithm | Groggy | NetworkX | igraph | NetworKit |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,000 / 2,000 | PageRank | 1.965 | 3.953 | 0.835 | 7.802 |
| 1,000 / 2,000 | Connected components | 2.183 | 0.432 | 0.312 | 0.306 |
| 10,000 / 20,000 | PageRank | 25.168 | 34.556 | 10.281 | 8.429 |
| 10,000 / 20,000 | Connected components | 18.245 | 7.211 | 3.066 | 2.973 |

All PageRank score and connected-components partition checks passed. All LPA
partitions passed coverage/disjointness and disconnected-component checks;
modularity and timing are in the report. Different LPA update/stopping rules
prevent interpreting those timings as an equivalent-algorithm ranking.

At 10,000 nodes / 20,000 edges, Groggy PageRank was **1.37× faster than
NetworkX**, while connected components took **2.53× as long as NetworkX**.
igraph and NetworKit were faster than Groggy on both operations at that size.
Compared with the October Groggy 0.5.2 record below, current PageRank took
**2.54× as long** and connected components **3.59× as long**. This observed
regression needs profiling of the public execution/view/materialization path;
the measurements alone do not identify its cause or isolate kernel performance.
The historical and current runs were not a controlled, same-session comparison
of the two Groggy builds, so the ratios are observations rather than causal
attribution to a particular change.

The report retains all 24 library/algorithm/size rows, raw samples, validations,
versions, fixture/script hashes and source revision. CPU model, explicit thread
controls and peak memory are not recorded. No memory conclusion or general
performance guarantee follows from this run.

### Historical baseline: October 27, 2026

[Full JSON report](results/algorithm-comparison-2026-10-27.json): Groggy **0.5.2**,
NetworkX **3.2.1**, igraph **0.11.9**, NetworKit **11.0.1**; macOS arm64,
Python **3.9.6**, seed **42**, one warmup and five measured samples. The table
shows median **milliseconds**, including the public algorithm call and result
materialization. Graph construction is excluded. These are historical baseline
measurements, not a benchmark of current 0.6.0 or a general performance guarantee.

| Nodes / edges | Algorithm | Groggy | NetworkX | igraph | NetworKit |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,000 / 2,000 | PageRank | 0.842 | 4.206 | 0.801 | 4.888 |
| 1,000 / 2,000 | Connected components | 0.521 | 0.363 | 0.270 | 0.261 |
| 10,000 / 20,000 | PageRank | 9.899 | 29.801 | 9.158 | 7.549 |
| 10,000 / 20,000 | Connected components | 5.087 | 5.376 | 2.802 | 2.671 |

At 10,000 nodes / 20,000 edges, recorded Groggy PageRank was about **3.0× faster
than NetworkX**; connected-components times were similar. igraph and NetworKit
were faster than Groggy on both larger-fixture operations. On the 1,000-node
fixture, Groggy connected components was slower than all three comparison
libraries. These differences include API/materialization overhead, not just core
kernels. LPA timings and partition-quality diagnostics remain in the full JSON;
they are deliberately excluded from this equivalent-result table.

The report retains raw samples, validation errors, versions, graph/script hashes
and the recorded Git revision. CPU model, explicit thread controls and peak
memory were not recorded. No memory conclusion can be drawn from this suite.
The December run above uses the same comparison-library versions and fixture
hashes; the original October records remain unchanged.

## Native workloads

These existing registered Cargo targets run release builds using Groggy's native
APIs. They do not require another graph library.

| Workload | Command | What it measures / result context |
| --- | --- | --- |
| Captured-read and complete native kernels | `cargo bench --bench captured_read_kernels` | Capture, first/repeated indexes, full traversals and complete consuming PageRank/components calls; [matched timing/allocation/peak controls and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/captured-read-indexes-2026-12-13.md). |
| Dense/sparse/vector numerical corpus | `GROGGY_NUMERICAL_PROFILE=/tmp/groggy-numerical.json cargo bench --bench numerical_completion` | Operation timing and requested Rust allocations. [Recorded 55-case analysis](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/priority-numerical-2026-11-14.md). |
| Graph application workflow | `cargo bench --bench core_workflow_scale -- 10000` | Bulk ingest, indexed/scanned pages, neighborhoods, temporal reads and archive recovery. [Recorded 1k/100k/1m fixtures](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-10/core-workflow-scale-2026-10-28.md). |
| Workflow allocations | `cargo bench --bench core_workflow_allocations -- 10000` | Per-phase requested allocations/peaks for the same workflow; these are not process RSS. |
| Retained archive costs | `cargo bench --bench graph_archive` | Explicit save/restore costs for 1k/10k/100k-node fixtures; separate from ordinary mutation throughput. |

Additional focused `.rs` and `.py` controls live beside these targets. Not every
historical file is a registered Cargo target; use `Cargo.toml` for the registered
set. Performance analyses and release qualification receipts remain under
[notes/benchmarks](../notes/benchmarks/) and [notes/planning](../notes/planning/).
Tests, examples, build times and CI pass counts are qualification evidence rather
than algorithm throughput results. Running the complete Cargo benchmark set can
be expensive; choose the workload being investigated.

## Historical records

- [October 21/22 record](results/algorithm-comparison-2026-10-21_215426.json),
  [October 26 record](results/algorithm-comparison-2026-10-26.json), and
  [October 27 record](results/algorithm-comparison-2026-10-27.json). File names and
  original payloads are retained; the first file's UTC creation time is October 22.
- March 6 legacy report: [Markdown](results/legacy/algorithm-comparison-2026-03-06.md)
  and [CSV](results/legacy/algorithm-comparison-2026-03-06.csv). Its older harness,
  graph fixtures and settings differ. Its memory fields do not establish peak
  memory and should not be compared with allocation-counter reports.
- [Legacy graph-library harness](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/development/benchmark_graph_libraries.py)
  remains historical development material, with machine-specific paths and RSS
  sampling that require review before reuse.

Use `benches/algorithm_comparison.py` for maintained comparisons. The old
notes-based forwarding CLI has been removed; older scripts remain in Git history.


## Optional durable receipt overhead

Run `python benches/durable_request_receipts.py --output /tmp/receipts.json` on the
in-tree release build after local builds/tests finish. The paired 1k/10k-node ring
fixtures compare ordinary and keyed mixed batches, checkpoint size, explicitly
forgotten checkpoint size and original-result retry time. Three repeats alternate
execution order; fixture construction is excluded. This measures public-call/file
costs, not RSS or a universal throughput budget.
[Recorded receipt](results/durable-request-receipts-2026-12-13.json) and
[interpretation](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/durable-request-receipts-2026-12-13.md).


## Non-null value-count controls

`cargo bench --bench non_null_count` checks identical array/scalar count outcomes
and System allocation calls/requested bytes over 0/1/1k/100k/1m slots, with all-null,
one-in-three-null and fully present text columns. Seven observations follow warmup;
fixture construction is excluded. This counts non-null values without numeric
coercion. Distinct counts, Boolean true-counts and whole meta/table publication
have separate boundaries. The prior incorrect meta count used O(1) list length;
these controls make no before/after speedup or RSS claim.
[Recorded observations](results/non-null-count-2026-12-14.json) and
[interpretation/qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/array-count-shape-contracts-2026-12-14.md).

The same harness now also runs matched former/current native numeric-summary
controls for 0/1k/100k/1m integer and fractional values (seven samples each), with
identical output assertions on these fixtures. [Raw summary/count observations](results/native-array-summary-2026-12-14.json)
and [interpretation](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/array-summary-exit-2026-12-14.md) retain the
accuracy/allocation/time trade-off: the exact summary avoids the projected input
allocation but is slower than the former naive sum. Requested bytes are not RSS;
this is not a universal speed claim or an additional release performance budget.


## Native matrix collection stacking

`cargo bench --bench matrix_collections` compares bulk MatrixArray stacking with
repeated correct native concatenation, using dense/CSR 32×32 inputs at 1/10/100
matrices. Seven observations per algorithm alternate order; output shape, storage,
values and checksum match. [Raw observations](results/matrix-collections-2026-12-14.json)
and [interpretation](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/matrix-collections-closeout-2026-12-14.md)
record requested allocations/time, excluding fixture construction/checks/drop.
This measures native output construction, not Python/GIL cost, RSS or a speedup
over the former invalid placeholder.

## Native matrix callback controls

`cargo bench --bench matrix_collections -- --callbacks` compares native callback
payload construction with a correct per-cell control and the native owned-transfer
round trips used by the Python bridge. The control preserves shape and labels;
the former broken callback output is not a valid baseline. Eight dense/CSR cases
include both empty axes and 32×32/512×32 grids, with seven observations per path. The direct_wire path adds the current callback
wire, alongside bulk_payload, correct_per_cell and reconstructed owned_wire controls.
The reconstructed control shares current native kernels; it is not a byte-identical
previous release baseline.
Every output's full values, shape, storage and positional labels are checked.

This isolates native affine callback preparation/construction and requested
allocation calls/bytes. It does not time Python callbacks, GIL scheduling, RSS or
peak memory. CSR callbacks intentionally materialize every logical transformed
cell. Run after local builds/tests finish and retain background-load metadata;
small-case overhead is part of the result rather than an exception to omit.

For real Python callback wall time against a separately unpacked wheel:

```sh
python -I benches/matrix_callback_artifact_run.py \
  --artifact /tmp/unpacked-groggy --source FULL_SOURCE_SHA \
  --output /tmp/callback-python.json --repeats 7
```

This validates package/extension import paths and records the extension/harness
hashes, interpreter, interval and load. Its source argument is a declaration;
connect it to the wheel SHA and separate build receipt. Run old/new artifacts in
counterbalanced order after builds/tests finish. Fixture creation, validation and
output destruction are excluded; Python callbacks and output construction are
included. This measures wall time, without RSS or allocation instrumentation.

Add `--workflow-only` to measure apply followed by Python list conversion, including
intermediate matrix destruction. This checks consumer costs when physical result
layout changes; these workflow times are not exclusive phases to subtract.

## Native entity traversal captures

`GROGGY_ENTITY_READ_CONTROLS=1 cargo bench --bench legacy_path_helpers` measures
NodeOperations neighborhood and batched-path reads with cold versus explicitly
retained default captures. Both return the same immutable selections; the warm
mode excludes its initial capture. Two chain sizes and optional properties retain
first-use cost and sharing behavior. Fixture/warmup/check/drop costs are excluded;
this is wall time without allocation/RSS measurement, not a broken-live-result
baseline or a universal performance guarantee.

The [2026-12-15 raw sampler-adapter timing receipt](results/entity-traversal-reads-2026-12-15.json)
contains all eight cases / 112 observations and source/toolchain/host-load hashes.
[Analysis and immutable capture boundaries](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/entity-traversal-reads-2026-12-15.md)
keep cold acquisition distinct from explicit source reuse.

## Graph neighborhood sampler controls

`GROGGY_SAMPLER_READ_CONTROLS=1 cargo bench --bench legacy_path_helpers` measures
all four Graph helpers through standalone/shared owners, cold and caller-retained
sources, at128/2048 nodes with/without scalar properties.32 cases/448 observations
retain seven samples per mode, alternating order. Both modes return correct frozen
selections; retained setup, fixtures, warmup, validation and output destruction
are excluded. This is not a comparison with the former invalid standalone results,
a memory measurement or a representative production budget.

[Full Graph sampler results](results/neighborhood-sampler-reads-2026-12-15.json)
retain32 cases/448 observations. [Existing node-helper followup](results/entity-traversal-reads-after-samplers-2026-12-15.json)
retains8 cases/112 observations. For steady retained-source use, run
`GROGGY_PRIMED_NEIGHBORHOOD_CONTROLS=1 cargo bench --bench legacy_path_helpers`.
Its [four-case/56-observation receipt](results/neighborhood-primed-reads-2026-12-15.json)
compares first and repeated queries on the same captured source. Both exclude
capture; prepared mode also excludes its earlier query/index/cache preparation.
[All costs and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/neighborhood-sampler-reads-2026-12-15.md)
keep startup, repeated calls and workload budgets distinct.

## Related-entity compatibility controls

`cargo bench --bench related_entities` measures correct owned canonical handles
and GraphEntity boxes on128/4096-node captured chains. Both ordering caches are
warm; construction and value scans include their owned vectors. Capture,fixtures,
warmup,full checks and final destruction are excluded. This measures compatibility
boxing/validation/dispatch costs, not an old-empty-result speedup or memory budget.

[Two-size / 28-observation receipt](results/related-entity-reads-2026-12-15.json)
and [qualification and measured costs](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/related-entity-reads-2026-12-15.md)
record this bounded comparison. Additional complete per-ID/value/source checks
strengthen the harness outside timing; its hash is separate from production source.
