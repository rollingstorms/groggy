# Archive validation allocation slice — 2026-12-17

Existing **10.4 / 32.2 / AR6** compatible hardening, within the approved release
split. No new checklist row, release requirement, public API, file format or
retention policy. The previously qualified dc5447d5 candidate remains a valid
historical baseline. This small new runtime change needs its own qualification;
it does not imply that the prior candidate failed its bounded gates.

## Completed change

Archive preparation reconstructs the selected accepted state and compares it
with the working graph before building detached pool/history documents. It now
releases that validation snapshot immediately after comparison, instead of
retaining it through document construction. The full encode/decode/restore check
still runs before any destination is published.

History recovery builds the expected ordered set of logical change keys. It now
compares that set directly with borrowed keys from the existing ordered
publication map. It no longer clones that map's keys into a second tree merely
for equality checking. Exact key equality, timestamp checks, content hashes,
referential validation and branch-head validation remain required.

A new native conformance test restores a valid node/edge/property publication,
then rejects each missing key, each equal-length substitution and an extra key.
It checks the logical-clock validation error rather than accepting rejection
only from a later hash mismatch. This protects existing corruption rejection;
it is not a previously failing correctness case.

## Matched observations

[Raw report](../../benches/results/archive-validation-memory-2026-12-17.json):
**32 independent paired workflow processes**, using the unchanged existing
harness at 10k and 100k nodes with equal edges. Each size/variant has three
allocation-instrumented runs and five plain runs. Variant and size order
alternate. Local builds/tests were stopped during measurements. Binary, source,
harness, configuration and toolchain hashes, host load and every sample are
retained. The before plain executable matches the qualified December 16 baseline.
Exploratory single runs isolate the snapshot-lifetime change from the additional
borrowed-key change and are kept separate from the formal medians.

At **100k**, median requested Rust allocations:

| Phase / metric | Before | After |
| --- | ---: | ---: |
| Save allocation calls | 8,306,691 | 8,070,319 |
| Recovery allocation calls | 4,139,819 | 3,903,447 |
| Save allocation volume, bytes | 1,467,868,357 | 1,425,293,331 |
| Recovery allocation volume, bytes | 805,349,443 | 762,774,417 |
| Save absolute requested peak, bytes | 595,172,457 | 587,399,961 |
| Recovery absolute requested peak, bytes | 388,271,022 | 388,271,018 |

Each save/recovery avoids **236,372 allocation calls / about 42.6 MB of allocation
volume**. This does **not** establish a comparable reduction in peak memory.
Save's absolute requested peak falls about 1.3%; recovery's peak is unchanged
apart from a few clock-encoding bytes. The large transient archive representation
and complete restore validation still dominate these boundaries. Releasing the
owner leaves 72,727 requested bytes in both variants, including the profiler and
fixture bookkeeping; high process RSS is not the amount still reachable by the
original graph.

Plain median save/recovery is **1.334 / 0.786 s before** and **1.331 / 0.763 s
after** at 100k. At 10k it is **118.30 / 64.38 ms** and **118.34 / 61.19 ms**.
These are narrow, host-specific observations. Whole-process RSS does not show a
reliable improvement: the 100k median increases from 851,984,384 to 868,892,672
bytes, with overlapping ranges. Both favorable and unfavorable samples remain
in the report. Instrumented times are not compared with plain times.

This is the existing low-degree directed ring, one bucket column plus built-in
entity_type and two accepted versions. It does not certify deep history, varied
payloads, high-degree graphs, journal throughput or a production memory budget.
No timing headline is added to the main README.

## Baseline interpretation correction

The December 16 report incorrectly described the prepared temporal plan as
retained through save/recovery. `EffectiveReadPlan::read_view(self)` consumes it;
the historical view, source view and index are explicitly dropped before save.
The raw measurements remain valid. Their scope text is corrected with an explicit
erratum; no measured sample is replaced. The live-allocation profile after owner
release corroborates the ownership boundary. RSS still includes allocator/cache
retention and peaks from all stages; it is neither a per-phase measurement nor
the live logical graph size.

## Qualification and remaining scope

Fresh native, corruption/recovery, strict lint/format, in-tree extension,
packaged Python/documentation and platform checks are **pending** for this new
source. Previous dc5447d5 evidence is not reused as proof of changed runtime bytes.

The slice completes the two identified disposable-copy removals, not **32.2** or
**AR6**. Stable inventory remains **228 checked / 40 open / 268 rows**, allocation
**22 / 6 / 1 / 11**. The existing follow-up is larger archive representation and
recovery peaks plus broader payload/history/degree fixtures. A format or decoder
redesign is separate work, not an added 0.6.0 gate or silently dropped validation.
