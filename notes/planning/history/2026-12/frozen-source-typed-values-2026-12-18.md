# Typed frozen-source payloads — 2026-12-18

## Completed component

Existing **10.4 / 32.2 / AR6 / AR7** hardening now includes frozen sources. The
[retained workload corpus](retained-archive-corpus-2026-12-18.md) first exposed the
remaining JSON value trees in source documents. Pool/history payloads already
used the shared typed codec at bf8cff6a; group documents now use that same capture
and restoration authority. This adds no public API, dependency, storage version,
retention policy, master row or release gate.

The private generic group document has one metadata/field definition. Its default
payload is the existing typed portable value. A deliberately separate legacy JSON
identity adapter preserves the old root field order and canonical object ordering
inside property values, including dates/instants/durations. Content IDs remain
unchanged. Source comparison uses normalized typed values, including exact NaN
bits. A complete legacy JSON document/buffer still exists for each group hash;
archive frames and typed documents still occupy memory. This is not an out-of-core
reader or a claim that all serialization intermediates are eliminated.

[Group document and identity adapter](../../../../src/storage/retained_group.rs),
[shared codec](../../../../src/storage/value_codec.rs).
Existing source/alias/membership, JSON/temporal, hash, metadata, graph-state and
prepublication validation remain. Ordinary inline/journal JSON adapters retain
their established role. Keyed public batches emit no source bundles, so their
byte-exact request payload encoding remains unchanged.

## Independent compatibility controls

Before modifying production source, a preserved executable using bf8cff6a's
production bytes wrote/read rich archive and journal fixtures. The test builder
adds all 24 portable/storage cases to both foreign node and edge properties,
including exact float/vector bits, signed zero/NaNs, compressed/compact values,
bytes, large JSON numbers and temporal types. The source is an effective-time
selection; the journal includes imported baseline, explicit retained-group and
nested evidence records. New readers load old files; the preserved old reader
loads new files and a reencoded archive. Each validates content IDs through the
actual restore parser. These checks establish compatible semantics/IDs, not
byte-identical files; namespaces, clocks and hash bytes vary normally.

[Checked-in legacy fixtures and provenance](../../../../tests/data/retained-portable-legacy/README.md)
are an independent ongoing oracle. They are never regenerated with the current
writer; journals are copied before opening. Five native cases include the two
extended earlier cases and three added conformance cases. Reordered frozen value
fields remain valid. Correctly reframed malformed JSON and missing group sources
must fail in their value/source validators, before a generic content-hash error.
[Conformance cases](../../../../tests/archive_portable_values.rs).

## Matched frozen-source measurements

[All 12 observations and driver/source/binary/host metadata](../../../../benches/results/frozen-source-typed-values-2026-12-18.json).
The unchanged fixture uses 1,000 source nodes/equal ring edges, 16 sparse revisions
after seed, vectors of width 256 and 1,024-byte text. Seventeen frozen versions are
shared by 68 destination meta-nodes. Three plain and three allocation-instrumented
processes per variant alternate variant order; instrumentation and plain timings
remain separate. All fixture assertions pass, with source owners/views dropped
before save and the initial destination owner dropped before recovery. No local
build/test overlaps these measurements. Host load and VM/swap context remain.

| Requested Rust allocation median, bytes | Before | After |
| --- | ---: | ---: |
| Save absolute peak | 372,849,724 | 222,693,768 |
| Recovery absolute peak | 314,798,619 | 164,642,663 |
| Recovered owner live | 74,658,271 | 74,658,271 |
| After recovered owner release, with fixture bookkeeping | 6,621 | 6,621 |

Save/recovery requested peaks fall **40.3% / 47.7%** in this fixture. Allocation
calls fall 2,338,583 → 1,560,051
during save and 1,548,642 → 1,161,110 during recovery.
The unchanged recovered live footprint is separate from the earlier pool/history
short-string capacity trade-off, which remains recorded in its original report.

| Plain timing/process observation | Before | After |
| --- | ---: | ---: |
| Source group preparation seconds | 1.652 | 1.238 |
| Save seconds, including validation/sync | 0.771 | 0.477 |
| Recovery seconds | 0.465 | 0.322 |
| Separate post-recovery assertion seconds | 0.139 | 0.143 |
| Whole-process peak RSS median, bytes | 622,215,168 | 547,143,680 |
| RSS range, bytes | 608,813,056–652,804,096 | 546,406,400–549,568,512 |

Requested allocation excludes allocator overhead and physical residency. RSS spans
all phases, allocator retention and assertion work. The post-recovery assertion
median is slightly higher; these samples establish no universal latency/RAM
budget, isolated whole-library speedup or journal-throughput claim.

## One-node scalar controls

[All 12 corrected observations](../../../../benches/results/frozen-source-small-controls-2026-12-18.json)
use separately unpacked old/new qualified CPython 3.9 wheels, without installation.
Each process executes 3,000 ordinary public evidence calls on a one-node, zero-edge
scalar source. Unique mode includes source property updates/captures; reused mode
uses one capture. Group counts and first/final frozen values are checked after
source-owner deletion. Three independent processes per mode/variant alternate
order. This includes Python translation and publication, not isolated hash cost.

| Median seconds for 3,000 calls (range) | Before | After |
| --- | ---: | ---: |
| unique | 0.07722 (0.07156–0.08086) | 0.07975 (0.07054–0.08259) |
| reused | 0.03225 (0.03149–0.03628) | 0.03544 (0.03487–0.03548) |

Medians are modestly higher, with overlapping ranges. These runs establish no
stable general regression or speedup. The remaining per-group identity adapter
stays within existing 32.2/AR6/AR7 work, without new caching/retention policy or
release gate. This pass does not isolate the cause of the timing difference. A first measurement-harness attempt called Python's `group_ids`
property as a method; its [failed observation](../../../../benches/results/frozen-source-small-controls-initial-harness-error-2026-12-18.json)
is retained separately. It is a harness error, not a library failure.

## Source qualification and remaining scope

**Qualified at b6742b0f.** Exact-source standard Linux CI passes **1,970 native /
53 ignored**, including 11 doctests across 287 result groups, plus separate serial
checkpoint recovery and strict all-target Clippy. The native job additionally
passes three runner failure/unit controls and six tiny fixture observations,
retained as an artifact. Current local Mac checks pass 793 core / six ignored,
26 cases across seven relevant integration suites, 11 docs / 47 ignored, serial
recovery, strict all-target Clippy/fmt and all preserved reader controls. No full
Mac integration sweep is claimed; an earlier unchanged-source sweep was stopped
before completion to free the host for measurements.

The rebuilt in-tree extension and root wheel pass **5,463 Python / one skip /
52 expected validation warnings / 347 executable examples**. Alternate packaging
passes 36 ownership/workflow cases; both match 63 packaged Python source files.
[Platform run](https://github.com/rollingstorms/groggy/actions/runs/50314507250)
passes all 21 required jobs / 19 wheels and source rebuild; publication is skipped.
Downloaded sdist matches all 510 production files. Full CI Python/docs runs on
Linux 3.12; other wheels have bounded workflow/ownership checks. Local packaging
is Mac 3.9. Cargo locks resolve independently; no bit-for-bit dependency identity
is claimed. Three existing FFI warnings remain.

[Local/source receipt](../../../benchmarks/history/2026-12/frozen-source-typed-values-local-qualification-2026-12-18.json),
[platform receipt](../../../benchmarks/history/2026-12/frozen-source-typed-values-ci-qualification-2026-12-18.json).
The benchmark-only run 50312497962 passed its native/fixture job but was superseded
and cancelled when production source changed; its unfinished matrix is not counted.
The current run qualifies the exact final production source.

This completes the retained workload corpus component and typed frozen-source
payload component. Broad 10.4 / 32.1 / 32.2 / AR6 / AR7 remain open for wider/nested
sources, varied payloads/histories, journal throughput, lifecycle/platform failure
corpora and application budgets. All four finite 0.6.0 gates stay qualified within
their stated domains. **228 checked / 40 open / 268 stable rows**, allocation
**22 / 6 / 1 / 11**, remain unchanged. The candidate remains unpublished; later
reporting/docs commits preserve these production bytes.
