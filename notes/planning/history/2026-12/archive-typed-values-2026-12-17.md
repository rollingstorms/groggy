# Typed archive payloads — 2026-12-17

Existing **10.4 / 32.2 / AR6** storage/scale work, with shared codec ownership under
AR7. No new master row, release gate or owner policy. The prior qualified runtime
8f971e98 remains the comparison baseline. Its independent qualification is recorded below.

## Implemented component

Pool columns and history changes now carry the existing codec's typed portable
values instead of complete `serde_json::Value` trees. Serialization and decoding
operate directly on the portable tagged representation. Scalar tags no longer
allocate an owned JSON object and strings for each property across the document;
vector payloads use typed numeric buffers rather than JSON-number objects.

The existing value codec owns capture, storage normalization and restoration.
Inline exports retain their JSON adapter and explicitly reject group references;
retained formats carry those references and validate their sources against the
restored pool. JSON syntax, temporal ranges, float widths/bits, attribute targets,
logical clocks, hashes, branches and selected-state validation remain enforced.
Full encode/decode/restore validation still precedes archive publication.

[Shared codec](../../../../src/storage/value_codec.rs),
[pool document](../../../../src/storage/pool/archive.rs),
[history document](../../../../src/state/history/archive.rs).
The public API, FFI, packaged Python surface and archive versions are unchanged.

## Compatibility and corruption checks

The preserved old test executable, linked to qualified 8f971e98, writes an old
archive. The new reader loads it and writes an archive that the old reader also
accepts. The shared fixture checks 24 portable/storage value cases on nodes and
edges, including exact f32/f64 NaN payloads/signed zero, vectors, bytes, large JSON
numbers, compressed/compact values and temporal types. It also checks effective
reads, absence versus null, endpoint revisions, external identity, a branch and
checkpoint, plus foreign frozen sources containing a temporal property.

Frozen group documents retain their previous representation and identity codec.
Valid CBOR map field order is not a byte-identity guarantee; the tests also place
a property's value before its type tag. No new format version is introduced.
Two independent, correctly reframed corruption cases add unselected raw columns:
a dangling group reference and invalid JSON. Both must still fail during restore.
Codec tests cover malformed tags/payloads, temporal ranges, float bits and the
inline-versus-retained reference boundary. These protect existing contracts rather
than represent previously failing correctness defects.
[Native fixtures](../../../../tests/archive_portable_values.rs).

## Paired measurements

[Raw report](../../../../benches/results/archive-typed-values-2026-12-17.json):
32 fresh processes using the unchanged 10k/100k directed-ring workflow, equal
numbers of edges, one bucket column plus entity_type and two accepted versions.
Three instrumented and five plain observations per size/variant alternate size
and binary order. Compilation/tests stop before measurement. All samples,
source/binary/config/toolchain hashes and host load are retained. Before binaries
match the source-qualified 8f971e98 artifacts; no dependency install is used.

At 100k nodes plus 100k edges, median requested Rust allocation peaks:

| Phase | Before, bytes | After, bytes | Reduction |
| --- | ---: | ---: | ---: |
| Save absolute peak | 587,399,957 | 380,568,950 | 35.2% |
| Recovery absolute peak | 388,271,014 | 181,440,007 | 53.3% |

Save allocation calls fall 8,070,319 → 4,670,295; recovery calls fall
3,903,447 → 2,303,435. Plain whole-process RSS medians are 867,532,800 → 595,001,344
bytes, with ranges 862,748,672–879,394,816 and 588,496,896–595,918,848 respectively.
Plain median save/recovery durations are 1.463/0.848 s before and 1.176/0.717 s after.
These are bounded host/workload observations, not universal memory or speed
budgets. Instrumented durations are not compared with plain durations. Process
RSS includes all phases, allocator retention and OS residency; requested bytes
are a different measurement. No timing headline is added to the main README.

## Million-node/equal-edge controls

[Raw larger-scale report](../../../../benches/results/archive-typed-values-million-2026-12-17.json)
retains six plain processes and two separate instrumented diagnostics (one per
binary, not statistical medians). All existing workflow assertions pass; compiler,
source/binary hashes, all observations and host/VM/disk context remain available.
No local build/test overlaps measurement.

| Plain median | Before | After |
| --- | ---: | ---: |
| Save seconds | 25.772 | 15.736 |
| Recovery seconds | 14.152 | 10.941 |
| Process peak RSS GiB | 3.283 | 3.182 |
| RSS range GiB | 3.168–4.222 | 3.044–4.367 |

| Requested peak diagnostic, bytes | Before | After |
| --- | ---: | ---: |
| Save absolute peak | 5,957,765,213 | 3,888,222,396 |
| Recovery absolute peak | 3,863,284,522 | 1,893,537,581 |

Million-scale plain RSS ranges overlap substantially; these six samples alone
do not establish a consistent reduction in physical resident memory.

Each profiler reports 72,727 live requested bytes after owner release, including
fixture/profiler bookkeeping. Requested allocation size is not process RSS or
physical residency. Instrumented timings are not compared with plain timings.
Unchanged pre-archive phases also vary with the host; these observations do not
establish universal latency/memory budgets or isolated whole-library speedups.
This remains a low-degree scalar, two-version ring, not varied deep histories,
large retained-group payloads, journal throughput or billion-node certification.

## Qualification and remaining scope

**Qualified at bf8cff6a.** Standard full Linux CI passes **1,967 native / 53
ignored**, including eleven doctests across 287 result groups, plus separate
serial recovery and strict Clippy. Local Mac passes 793 core units / six ignored,
33 cases across seven archive/journal/checkpoint/compaction/purge/integrity suites,
the two codec units, two new integration cases, both old/new reader controls,
eleven Rust docs / 47 ignored, serial recovery and strict Clippy/fmt. No full local
Mac integration sweep is claimed; the full suite is the standard exact-source CI
run. New native conformance counts total four, not previously failing bug cases.

The rebuilt in-tree extension and root wheel pass **5,463 Python / one skip /
52 expected validation warnings / 347 executable examples**. Alternate packaging
passes 36 ownership/workflow cases. Both packages match 63 Python source files.
[Platform run](https://github.com/rollingstorms/groggy/actions/runs/50212341199)
passes all 21 required jobs / 19 wheels and source rebuild; publish is skipped.
Downloaded sdist matches all 510 production files. Full CI Python/docs runs on
Linux 3.12; other wheels run workflow/ownership checks. Local packaging is Mac 3.9.
CI resolves ignored lockfiles independently; bit-for-bit dependency identity is
not claimed.

[Machine-readable qualification](../../../benchmarks/history/2026-12/archive-typed-values-local-qualification-2026-12-17.json),
[platform receipt](../../../benchmarks/history/2026-12/archive-typed-values-ci-qualification-2026-12-17.json).
The candidate is unreleased; no tag, package upload or release publication.
Later documentation/reporting commits preserve these production bytes.

One small retained-memory trade-off remains: live requested bytes after recovery
increase by 80 kB / 800 kB / 8 MB at 10k / 100k / 1m nodes. A same-byte local reproduction shows
Ciborium 0.2.2 typed string decoding gives short strings an 8-byte minimum capacity,
whereas the former value-tree route allocated their exact length. The four-byte `base` entity-type labels retained in both pool and history
account for the linear difference. At 1m
this is below 1% of the recovered owner footprint; capacity is not physical
allocator residency. The raw report includes the reproduction and all values.
A borrowed short-text adapter remains within existing 32.2 / AR6 / AR7 work, with no
new master row or release gate. This pass retains its large peak reductions and
complete compatibility/validation checks.

This completes the typed pool/history payload component, not 10.4 / 32.2 / AR6 or
AR7. Deeper/varied histories, retained group payloads, wider workload coverage,
format lifecycle and general production budgets remain in their existing rows.
Stable inventory stays **228 checked / 40 open / 268 rows**, allocation 22/6/1/11.
