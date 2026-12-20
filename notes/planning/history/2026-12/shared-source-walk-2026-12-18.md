# Shared archive source dependency walk — 2026-12-18

## Completed component

The next existing **10.4 / 32.2 / AR6 / AR7** component follows the
[streamed source identity fix](source-identity-streaming-2026-12-18.md).
Runtime **d69591703bf73a1a6c7646327b6d99b2fe439fd4** removes repeated dependency-document construction across
archive roots. Later benchmark/report commits preserve these production bytes.
No public API, FFI/Python, dependency, format version or retention policy changes.

Previously each sorted retained root collected and serialized its complete
nested closure, then the archive discarded documents whose IDs were already
emitted. A shared leaf could be materialized repeatedly. The private iterative
collector now owns one local completed-ID set across all supplied roots. Each
unique source document is built once, with the same dependency-before-parent
and first-occurrence order. The one-root journal adapter delegates to that same
collector. This adds no persistent cache, new source authority or retained pin.

[Shared collector and regression](../../../../src/storage/retained_group.rs),
[pool archive caller](../../../../src/storage/pool/archive.rs).
Cycle detection, typed property conversion, source aliases and full semantic/
prepublication restore validation remain. Complete archive/snapshot/property
buffers remain; this does not make the engine out of core or remove all copies.

## Correctness and compatibility

One new native regression constructs a shared-leaf diamond, overlapping and
repeated roots, and empty input. Each unique source appears once; dependencies
precede parents. Exact output document values/order match the previous collector's
first-occurrence result. Existing identity-byte/hash coverage remains.

New readers load ba425a26 archives/journals. The preserved b6742b0f reader loads
new files and a reencoded archive. Each direction passes all five existing rich
portable-source cases; independent [bf8 legacy fixtures](../../../../tests/data/retained-portable-legacy/README.md)
remain unchanged. Compatible content IDs/semantics are established, not byte
identity of complete files with independently generated namespaces/clocks.

## Matched nested-source measurements

[All 24 observations, raw output, hashes and embedded driver](../../../../benches/results/shared-source-walk-2026-12-18.json)
compare frozen qualified ba425a26 and current qualified d6959170 CPython 3.9
wheels, unpacked separately without installation. Both use the unchanged
[nested fixture](../../../../benches/nested_source_archives.py). Three fresh processes
per variant/depth alternate variant and depth order. Every chain layer and the
original escaped leaf value/source identity are checked after dropping original
owners and reopening. The final owner explicitly references the deepest group.
Depth D contains D+1 distinct sources and owner meta-nodes.

| Depth | Save ms, before / after | Warm reopen ms, before / after | Whole-process peak RSS median bytes, before / after |
| ---: | ---: | ---: | ---: |
| 8 | 12.099 / 10.888 | 0.366 / 0.338 | 89,227,264 / 89,047,040 |
| 32 | 11.160 / 9.803 | 0.469 / 0.468 | 90,046,464 / 89,882,624 |
| 128 | 20.020 / 12.810 | 1.852 / 1.569 | 91,701,248 / 91,488,256 |
| 512 | 141.838 / 21.467 | 6.120 / 6.963 | 97,910,784 / 97,845,248 |

At depth 512 the save median is 141.84 → 21.47 ms (about 6.6× faster in this
fixture), while reopen is 6.12 → 6.96 ms. Whole-process peak RSS remains about
98 MB with overlapping ranges. These observations support reduced save work;
they do not establish a read-speed or general RAM improvement.

Save includes normal validation/encoding/sync; setup and post-recovery assertions
are excluded from operation timers. Whole-process RSS includes interpreter,
setup, timed operations, assertions and allocator retention, not phase allocation
peaks or retained live bytes. All ranges and outcomes are in the raw report.
No local build/test overlaps measurements; other host activity is uncontrolled.
These are warm-cache synthetic chains, not arbitrary-depth, wide fanout,
vector-payload, cold disk, concurrency, power-loss or universal performance/RAM
certification. The table retains all outcomes rather than generalizing one size.

## Exact-source qualification

Standard Linux CI passes **1,972 native / 53 ignored** across 287 result groups,
including **11 docs**. Local Mac passes **795 core / six ignored**, **26 cases
across seven relevant suites**, **11 docs / 47 ignored**, serial checkpoint
recovery, formatting and preserved reader controls. Strict all-target Clippy
passes in exact-source CI; its duplicate local run was cancelled after that pass
and is excluded from completed-local-check claims. No completed
full Mac integration sweep is claimed. The new collector oracle adds one to the
canonical count; repeated controls are not counted again.

The root unpacked package passes **5,463 Python / one skip / 52 expected
warnings** and **347 executable examples**; alternate packaging passes **36
workflow/ownership cases**. Both packages match all 63 Python source files.
Three existing FFI warnings remain. All **21 required platform jobs / 19 wheels**,
native gates and source rebuild pass in
[run 50392203472](https://github.com/rollingstorms/groggy/actions/runs/50392203472).
Downloaded source matches all 510 production files. Full maintained Python/docs
run on Linux 3.12; other wheels run bounded workflow/ownership checks. Cargo locks
resolve independently. Manual qualification cannot publish; publish is skipped.
[Local/source receipt](../../../benchmarks/history/2026-12/shared-source-walk-local-qualification-2026-12-18.json),
[platform receipt](../../../benchmarks/history/2026-12/shared-source-walk-ci-qualification-2026-12-18.json).

## Remaining scope

**Completed:** shared archive dependency-document collection, overlap/ordering
regression, old/new reader controls, matched depths 8/32/128/512 and fresh source/
platform qualification. Together with the preceding identity fix, this removes
two specific measured sources of avoidable serialization work.

Existing 32.1 / 32.2 / AR6 / AR7 retain full snapshot/property/archive buffer work,
wider/deeper and varied source/history/payload workloads, sustained mixed journal
baselines and application budgets. The previous note's repeated-root traversal
boundary is resolved by this component; the broader scale parents remain open.
All **268 stable IDs/titles/states**, **228 checked / 40 open**, allocation
**22 / 6 / 1 / 11**, remain unchanged. No new master row, release gate, feature
deferral or universal complexity/budget promise. Candidate remains unpublished.
