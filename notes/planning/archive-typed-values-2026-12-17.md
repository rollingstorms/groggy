# Typed archive payloads — 2026-12-17

Existing **10.4 / 32.2 / AR6** storage/scale work, with shared codec ownership under
AR7. No new master row, release gate or owner policy. The prior qualified runtime
8f971e98 remains the comparison baseline. This new runtime requires fresh gates.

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

[Shared codec](../../src/storage/value_codec.rs),
[pool document](../../src/storage/pool/archive.rs),
[history document](../../src/state/history/archive.rs).
The public API, FFI, packaged Python surface and archive versions are unchanged.

## Compatibility and corruption checks

The preserved old test executable, linked to qualified8f971e98, writes an old
archive. The new reader loads it and writes an archive that the old reader also
accepts. The shared fixture checks24 portable/storage value cases on nodes and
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
[Native fixtures](../../tests/archive_portable_values.rs).

## Paired measurements

[Raw report](../../benches/results/archive-typed-values-2026-12-17.json):
32 fresh processes using the unchanged10k/100k directed-ring workflow, equal
numbers of edges, one bucket column plus entity_type and two accepted versions.
Three instrumented and five plain observations per size/variant alternate size
and binary order. Compilation/tests stop before measurement. All samples,
source/binary/config/toolchain hashes and host load are retained. Before binaries
match the source-qualified8f971e98 artifacts; no dependency install is used.

At100k nodes plus100k edges, median requested Rust allocation peaks:

| Phase | Before, bytes | After, bytes | Reduction |
| --- | ---: | ---: | ---: |
| Save absolute peak | 587,399,957 | 380,568,950 | 35.2% |
| Recovery absolute peak | 388,271,014 | 181,440,007 | 53.3% |

Save allocation calls fall8,070,319 →4,670,295; recovery calls fall
3,903,447 →2,303,435. Plain whole-process RSS medians are867,532,800 →595,001,344
bytes, with ranges862,748,672–879,394,816 and588,496,896–595,918,848 respectively.
Plain median save/recovery durations are1.463/0.848s before and1.176/0.717s after.
These are bounded host/workload observations, not universal memory or speed
budgets. Instrumented durations are not compared with plain durations. Process
RSS includes all phases, allocator retention and OS residency; requested bytes
are a different measurement. No timing headline is added to the main README.

## Qualification and remaining scope

Focused codec, old/new reader compatibility and unselected-value corruption
controls pass. Fresh full native/platform and packaged Python/documentation gates
are **pending** for this runtime. The previous candidate's success is not credited
to changed source. The candidate remains unreleased.

This completes the typed pool/history payload component, not10.4 /32.2 /AR6 or
AR7. Deeper/varied histories, retained group payloads, wider workload coverage,
format lifecycle and general production budgets remain in their existing rows.
Stable inventory stays **228 checked /40 open /268 rows**, allocation22/6/1/11.
