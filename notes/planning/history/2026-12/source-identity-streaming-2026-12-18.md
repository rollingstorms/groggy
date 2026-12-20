# Streamed frozen-source identity — 2026-12-18

## Follow-up — shared archive dependency collection

The [d6959170 follow-up](shared-source-walk-2026-12-18.md) resolves the repeated-root
dependency-document traversal noted below. The measurements and qualification
here remain the historical ba425a26 identity-buffer evidence; broader buffer/scale
limits retain their separate scope.

## Completed component

Existing **10.4 / 32.2 / AR6 / AR7** hardening now removes the whole-group
legacy JSON tree and serialized byte buffer used solely to calculate frozen
source identity. This follows the [typed source payload work](frozen-source-typed-values-2026-12-18.md).
The runtime is **ba425a266d730194bd4cc5a92dee2fd7a50db885**; later benchmark/report commits preserve those
production bytes. No API, FFI, Python, dependency, format version or retention
policy change is introduced.

[One shared group document constructor](../../../../src/storage/retained_group.rs)
now builds either typed archive values or private identity wrappers. Each wrapper
serializes one property's existing canonical legacy JSON representation. The
serializer writes through a fixed **8 KB buffer** into incremental xxh3 rather
than assembling the whole group's JSON document and encoded bytes. Metadata,
field order and sorted property-object keys, including temporal fields, retain
the exact content-ID contract. Serializer/flush errors propagate before an ID is
accepted. Archive parsing and full semantic/prepublication validation remain.

Owned selected snapshots, identity field containers, a single property's JSON
tree and complete archive document/frame buffers still exist. This does not make
memory constant in graph size, remove all serialization intermediates or provide
an out-of-core reader. No new retained hash/cache authority is introduced.

## Independent identity and reader controls

One new native oracle checks exact legacy JSON bytes and one-shot/incremental
hash agreement, including large escaped Unicode/NUL/quoted strings, temporal
fields, signed zero and an 8,192-element NaN vector. Seven-byte hash chunks check
incremental behavior separately from the serializer's buffering.

The preserved **b6742b0f** executable reads new rich archives/journals and a
reencoded archive; the new executable reads the old files. Each direction passes
all five existing portable-source conformance cases. The unchanged checked-in
[bf8cff6a fixtures and provenance](../../../../tests/data/retained-portable-legacy/README.md)
remain an independent oracle. No current writer regenerates those fixtures.
These controls prove compatible content IDs and restored semantics; complete
archive bytes differ normally with namespaces, clocks and hash representation.
The existing malformed JSON/missing-source rejection controls remain intact.

## Matched measurements

[1k fixture, all 12 observations](../../../../benches/results/source-identity-streaming-2026-12-18.json)
and [10k fixture, all 12 observations](../../../../benches/results/source-identity-streaming-larger-2026-12-18.json)
compare preserved b6742b0f binaries with ba425a26 using unchanged native fixture
sources. Each variant has three fresh plain processes and three separately
allocation-instrumented processes, alternating order. Sources have equal ring
edge counts, 256-dimensional f64 vectors and 1,024-byte text; sparse revisions
change 10% of source rows. Four meta-nodes share each source version: 68 references
at 1k/17 sources and 20 at 10k/5 sources. Owners/captures drop before recovery;
every frozen source/reference/value/endpoint assertion passes.

| Fixture | Requested Rust allocation metric | Before | After | Reduction |
| --- | --- | ---: | ---: | ---: |
| 1,000 nodes/equal edges; 17 sources | Save requested peak bytes | 222,693,712 | 205,398,344 | 7.8% |
| 1,000 nodes/equal edges; 17 sources | Reopen requested peak bytes | 164,642,607 | 147,347,239 | 10.5% |
| 10,000 nodes/equal edges; 5 sources | Save requested peak bytes | 818,334,352 | 662,121,284 | 19.1% |
| 10,000 nodes/equal edges; 5 sources | Reopen requested peak bytes | 651,618,007 | 495,404,939 | 24.0% |

Recovered-owner requested live bytes are unchanged: **74,658,271** at 1k and
**215,540,279** at 10k. Lower transient serialization use does not shrink retained
values. After recovered-owner release the fixture bookkeeping remains, separately
recorded in the raw data.

| Fixture | Plain process median | Before | After |
| --- | --- | ---: | ---: |
| 1k / 17 sources | Source preparation s | 1.3191 | 1.1218 |
| 1k / 17 sources | Save s | 0.6925 | 0.5561 |
| 1k / 17 sources | Reopen s | 0.3275 | 0.2840 |
| 1k / 17 sources | Separate assertions s | 0.1654 | 0.1651 |
| 1k / 17 sources | Whole-process peak RSS bytes | 546,537,472 | 297,222,144 |
| 10k / 5 sources | Source preparation s | 5.1797 | 4.4433 |
| 10k / 5 sources | Save s | 2.0702 | 1.8839 |
| 10k / 5 sources | Reopen s | 1.1853 | 0.9939 |
| 10k / 5 sources | Separate assertions s | 0.5956 | 0.6001 |
| 10k / 5 sources | Whole-process peak RSS bytes | 1,816,969,216 | 1,010,597,888 |

No local build/test overlaps measurements. Host load, VM/swap context, raw outputs,
source/harness/binary hashes and all RSS ranges are retained. Host activity is not
otherwise controlled. Requested allocation excludes allocator overhead and
physical residency; RSS spans all process phases and allocator retention. The
10k assertion median is slightly higher. These are scoped observations, not
universal speed/RAM budgets, isolated per-call FFI costs or journal-throughput gains.

## Small public-call controls

[All 12 observations](../../../../benches/results/source-identity-small-controls-2026-12-18.json)
use separately unpacked qualified old/new CPython 3.9 wheels, without installation.
Each process runs 3,000 ordinary evidence calls on one scalar source node/zero
edges. Unique mode includes source updates/captures; reused mode uses one capture.
Group counts and first/final frozen values are checked after source-owner deletion.
Three processes per mode/variant alternate order. Median seconds/ranges overlap;
there is no general small-call speedup or regression conclusion.

| Mode, 3,000 calls | Before median (range) | After median (range) |
| --- | ---: | ---: |
| unique | 0.07309 (0.07296–0.07648) | 0.06892 (0.06829–0.07350) |
| reused | 0.02801 (0.02794–0.03283) | 0.02757 (0.02728–0.03170) |

## Current corpus, nested sources and journal controls

The [same six-case corpus](../../../../benches/results/source-identity-corpus-2026-12-18.json)
passes **24 fresh processes** on current production bytes: three plain and one
separate allocation diagnostic per case. It retains up to 128 revisions,
10k-node payloads and shared frozen sources. This is a current baseline with full
fixture assertions, not another matched speed comparison.

The maintained [nested source fixture](../../../../benches/nested_source_archives.py)
retains one selected meta-node/reference per chain layer and explicitly references
the deepest retained group from a final owner meta-node. It drops original owners
before reopen and checks every nested layer, leaf source identity and escaped
leaf value. Nine fresh processes pass, three per depth; medians are below.

| Nested depth | Distinct sources / owner nodes | Archive bytes | Save s | Warm reopen s |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 9 | 10,013 | 0.011066 | 0.000166 |
| 32 | 33 | 34,152 | 0.012497 | 0.000644 |
| 128 | 129 | 131,651 | 0.020252 | 0.001557 |

Raw files are `benches/results/nested-source-archives-2026-12-18-depth{8,32,128}-run{1,2,3}.json`.
An initial smoke omitted the final reference and incorrectly expected an
unreferenced group in the public group index. Correcting that fixture assumption
made the smoke pass; no engine defect was inferred. Nested timings exclude setup,
selection/retention and post-recovery assertions. This is warm-cache synthetic
chain coverage, not an arbitrary-depth, fanout, memory or concurrency guarantee.

Three fresh [current source-journal runs](../../../../benches/results/source-identity-journal-2026-12-18-run1.json)
(`run1` through `run3`) also pass using the unchanged maintained journal fixture.
Each reconstructs 17 frozen 1k-node/equal-edge vector/text sources and verifies all
17,000 source rows/endpoints and 68 references after dropping initial owners.
Medians of process medians are **32.91 ms** for the
first reference per source and **20.10 ms** for later
references; warm reopen median is **245.95 ms**. Ordinary calls still
include source normalization/hash/collision checking, validation, encoding,
append/fsync and publication. See the [timer boundaries](journal-workflow-baselines-2026-12-18.md).
These runs are current baselines, not old/new journal throughput comparisons.

## Qualification and remaining work

Local Mac: **794 core / six ignored**, **26 cases across seven relevant suites**,
**11 Rust docs / 47 ignored**, serial checkpoint recovery, strict all-target
Clippy/fmt, bidirectional reader controls; packaged **5,463 Python / one skip /
52 expected warnings**, **347 executable examples**; alternate package **36
workflow/ownership cases**. Both packages match all 63 Python source files.
Standard exact-source Linux CI passes **1,971 native / 53 ignored** across 287
result groups, including 11 docs. The new byte/hash oracle adds one to the
canonical count; repeated controls are not added again. A full Mac integration
sweep is not claimed. Three existing FFI warnings remain.

All **21 required platform jobs / 19 wheels**, source rebuild and native gates
pass at exact ba425a26 in [run 50386168414](https://github.com/rollingstorms/groggy/actions/runs/50386168414).
The downloaded source distribution matches all 510 production files and four
unchanged independent legacy fixture files. Six tiny native Linux fixture
observations also match the current source fingerprint. Full maintained Python/
examples run only on Linux 3.12; other wheels run bounded ownership/workflow
checks. Cargo locks resolve independently. One Linux 3.9 job stalled during
Python setup before building Groggy; only that job was retried, retaining the
other 20 successful required results. The retry passes. Publish remains skipped.
[Local/source receipt](../../../benchmarks/history/2026-12/source-identity-streaming-local-qualification-2026-12-18.json),
[platform receipt](../../../benchmarks/history/2026-12/source-identity-streaming-ci-qualification-2026-12-18.json).
No release/tag/package upload is performed.

**Completed:** whole-group identity tree/byte-buffer removal, exact byte/hash
oracle, bidirectional reader controls, larger matched measurements, nested-source
baseline and current corpus/journal reruns. Broader **32.1 / 32.2 / AR6 / AR7**
work remains: full snapshot/property/frame buffers, varied/wider sources and
histories, sustained mixed journal workloads and application budgets. Archive
collection still traverses each root's nested dependencies before discarding
already-emitted documents; the chain baseline does not remove that repeated
work. This is an existing nested-scale boundary, not a newly added gate or row.

Stable checklist **228 checked / 40 open / 268 IDs/titles/states**, allocation
**22 / 6 / 1 / 11**, remains unchanged. This completes the bounded identity-buffer
component; it does not close the broader original-vision parents or create a
feature deferral. Final release review/publication remains separate.
