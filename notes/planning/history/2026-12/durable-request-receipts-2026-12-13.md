# Durable batch request receipts — 2026-12-13

Existing **10.4 / A16.2** optional receipt component is complete at source
**0a0ca70ffb8539a521ce5a94ecd7b26e02100dff** (implementation `c5666855`, bulk-decoder
correction `0a0ca70f`). This implements the owner's accepted retry policy without
adding a checklist row. The broader bounded-storage lifecycle parent remains
partial: decoded-memory targets, future format migrations and broader platform /
power-loss failure corpora remain existing obligations. Inventory is unchanged:
**225 checked / 43 open; 32 release-scope / 11 deferred**.

## Supported contract

[Public API and executable example](../../../../docs/api/durable-request-receipts.md).
Native `DurableGraph::apply_batch_request` accepts `BatchRequest`; Python
`DurableGraph.apply_batch(..., request_id=...)` and its `GraphWriter.apply_batch`
marshal to that authority. The existing typed mixed batch covers creations,
property/bulk/timed writes, endpoints, names, absence and removals. Ordinary
unkeyed calls retain their existing path.

Keys are exact nonempty strings, graph-wide across branches. Canonical identity
is a version-1 deterministic CBOR tuple through the lossless value codec: typed
batch, message, author and explicit additional schema. Columns normalize map
insertion order; operation/row order, explicit timestamps, float families and IEEE
bits remain significant. Physical compact forms follow the established logical
codec. Expected head and generated clocks are acceptance guards rather than
payload. Installed policy is checked on first execution; a supplied extra policy
is part of identity.

First execution validates the complete current owner/branch/head and schema,
then appends/syncs **one frame** containing mutation plus request ID. In-memory
acceptance records its actual native result. Recovery executes that frame once
and reconstructs the same result; there is no separate receipt frame whose loss
could cause duplicate execution. Matching retry returns original state/created
IDs without new graph state, IDs, clocks, file append or graph switch. Conflicting
reuse rejects. An optional coordinate must still belong to this owner incarnation
on replay; its former branch/head may be stale. A new request needs the full guard.
A writer that reads an older result can become stale and must explicitly refresh
before a new write.

Receipts survive reopen, durable backup, checkpoint, compaction and explicit
branch/history purge. They contain canonical bytes and result IDs, without
view/history pins: an original result may name entities or a state explicitly
purged later. Replay does not resurrect them. `forget_request(id, expected_state)`
checks the current head and syncs metadata removal without publishing a graph
delta. Unknown keys return false; forgetting ends the retry guarantee, so reuse
can execute anew. Old physical frames disappear at an explicit checkpoint.
No automatic expiration is imposed.

A graph-only archive or fresh `create_from_graph` does not carry owner receipt
metadata; use durable backup to preserve it. Separate backup lineages do not
coordinate distributed retries. Other mutation entry points such as merge,
restore, specialized upsert and pipeline methods do not acquire request-ID
support through this API. These are explicit surface boundaries, not newly
invented roadmap tasks.

## Failure, recovery and compatibility evidence

Nine new native cases cover exact outcomes after later writes/reopen, payload
identity and rejection, append/preparation faults, uncertain append poisoning,
partial tails, checkpoints/compaction/backup, explicit forgetting, purge without
history pins, malformed/noncanonical catalogs and a 1,000-node bulk baseline.
Catalog checks reject duplicate keys, trailing bytes, unsupported identity version,
noncanonical encoding, inconsistent result cardinalities and unissued IDs/state.
Five Python cases cover the public writer/reopen/forget and typed-conflict surface;
17 focused cases pass with existing checkpoint/write-coordinate checks.

Large-payload investigation caught a real Ciborium decoder boundary missed by
small fixtures: requesting borrowed bytes hit its scratch capacity during
checkpoint verification. The original journal was retained; the candidate did
not replace it. `0a0ca70f` uses the owned byte-buffer visitor and adds regression
coverage above 64 KiB. Final source also passes a **9 MiB property payload**
checkpoint/reopen/original-result check through chunked baseline framing:
[functional receipt](../../../benchmarks/history/2026-12/durable-request-receipts-large-payload-2026-12-13.json).
This is functional coverage, not a throughput or memory claim. Qualification for
superseded `c5666855` is not credited to the correction.

[Real older-build compatibility](../../../benchmarks/history/2026-12/durable-request-receipts-compatibility-2026-12-13.json)
uses isolated imports of qualified `4c2a7de5` and the final in-tree extension.
The new build reads its receipt-free journal; the old build rejects a new
receipt-bearing record without changing bytes. After explicit forget/checkpoint,
the old build reads the receipt-free retained baseline, including the new graph
mutation. Ordinary records omit absent optional fields; receipt-bearing baselines
have new fields and are not promised readable by old releases. Canonical payload
versioning is explicit; this does not solve every future storage migration.

## Qualification and measured optional cost

Final source passes **1,884 native tests**, including ten doctests, with 53 ignored
across 274 suite results; strict all-target Clippy, formatting and an additional
serial process-death recovery gate pass. Fresh `maturin develop --release` and
unpacked wheel qualification pass **5,347 Python / one skipped / 52 expected
validation warnings / 342 executable documentation examples**. Seventeen focused
Python checks, Python 3.8 syntax and scoped Black/isort pass. The existing three
FFI warnings remain. All **507 production / 63 packaged Python files** match;
production fingerprint is
`183aad9f6134837f804065c327d37616786b53fa924583f41a4b6c8474bbd4f0`.
[Local receipt](../../../benchmarks/history/2026-12/durable-request-receipts-local-qualification-2026-12-13.json),
[wheel receipt](../../../benchmarks/history/2026-12/durable-request-receipts-wheel-qualification-2026-12-13.json).
The capability matrix is regenerated and validates 50 families / 105 exports /
268 stable rows against that source.

The same-binary [optional-cost harness](../../../../benches/durable_request_receipts.py)
and [raw paired observations](../../../../benches/results/durable-request-receipts-2026-12-13.json)
use 1k/10k-node rings, equal edge counts, one integer property/node, three repeats
and alternating keyed/plain order. Public parsing, preparation, sync, acceptance
and result conversion are timed; fixture construction is excluded. Local
builds/tests had finished; external load remained high (load average about 57).
These are bounded observations, not throughput budgets or peak-memory claims.

| Nodes / edges | Ordinary first call median | Keyed first call median | Original-result retry median | Ordinary checkpoint bytes | Keyed checkpoint bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 12.386 ms | 12.761 ms | 2.025 ms | 251,891 | 307,462 |
| 10k / 10k | 67.897 ms | 88.886 ms | 30.180 ms | 2,555,887 | 3,124,460 |

The optional first call is about 3% / 31% longer in these loaded samples. Each
mutation frame adds only **17 bytes** for the key: the existing batch frame
already contains caller inputs, so it is not duplicated there. Checkpoints retain
canonical payload plus original results, adding about **22%** in these fixtures.
Explicit forget/checkpoint returns size to within twelve bytes of the corresponding
receipt-free control (clock encoding varies). Retry re-encodes caller input and
copies result IDs; it is O(input), not a constant-time key-only lookup. All 30
retries preserve exact results, graph head and journal bytes. Exact payload
retention and optional first-call cost are deliberate, visible trade-offs; no
improvement claim is made for receipt-enabled calls. Main README results remain
unchanged.

Fresh [platform run 49206797450](https://github.com/rollingstorms/groggy/actions/runs/49206797450)
targets the exact corrected source and passes **21 required jobs / 19 wheels**,
including native gates and source rebuilding; publication is skipped. The
[downloaded/validated receipt](../../../benchmarks/history/2026-12/durable-request-receipts-ci-qualification-2026-12-13.json)
checks the full CI log and artifact receipts against local qualification; the
actual downloaded source distribution byte-matches all 507 production files.
Linux CPython 3.12 runs full maintained Python/docs; other wheels run
ownership/application checks, and source rebuilding runs smoke. CI executes the
341 documentation examples committed at the runtime revision; local qualification
executes 342 including the new receipt example, with identical production bytes.
The cancelled/superseded 49204923937 run is not final-source qualification.
