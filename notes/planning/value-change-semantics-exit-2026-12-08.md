# 07.4 — Value-change semantics exit review

Status: **07.4 complete**, implementation source `d216b6b5b2f7ccc382496115fd797f8363140024`.
The existing stable row closes; no row is added and no other row closes by implication.
Scope follows the [finite closure plan](priority-execution-block-2026-12-02.md#active-milestone-closure-plan--2026-12-08).

## Finite exit evidence

| Required family | Implementation and executable evidence |
| --- | --- |
| Null, absence, deactivation and restoration | `tests/property_unset.rs` and Python counterpart distinguish absent/Null, active-state validation and timed unsets. `tests/retained_integrity.rs`, `tests/state_restore.rs` and tracked/durable restore suites cover deactivated entities and explicit retained-state restoration. The existing 11.2/13.3 exits define these contracts. |
| All current value variants and type changes | `tests/value_change_semantics.rs` inventories all 23 current AttrValue variants on both nodes and edges, rotates each key into another type, unsets every key and restores each original value. Its oracle checks floating bits and vector widths and permits documented compact/compressed normalization. The shared `state::change::same_value` unit matrix checks all-family pairwise identity against the retained codec. |
| Scalar, bulk and mixed operations | Existing property, unset, batch and JSON validation suites cover scalar/bulk/mixed rejection, no partial writes or consumed IDs, explicit times and batch clock defaults. New exact-upsert regressions cover eight native floating replacement pairs in manual/publishing modes; Python covers scalar/vector f64 signed zero and NaN replacements, exact repeats and durable replay. |
| Recorded/effective reads and ties | The new 23-variant matrix verifies recorded and effective states at assignment/type-change/unset/reassignment boundaries. `tests/property_unset.rs`, temporal interval and effective-time suites cover backdating, cutoffs and later accepted writes at equal effective timestamps. |
| History operations | Existing branch, restoration-float-bits, tracked restore, merge, delta-payload identity and group-revision suites exercise the shared exact change/codec machinery. These retain earlier views, exact floats, immutable group references and absence; their existing exit reviews remain evidence, not work to repeat. |
| Retained storage and maintenance | The new node/edge 23-variant matrix exercises archive save/load, actual journal delta replay before a baseline replacement, explicit reclamation compaction, backup and reopen. Existing retained-purge/storage-compaction suites cover explicit destructive cleanup, branch roots, nested groups and open pins. Active JSON export is deliberately not the retained-storage oracle. |
| Large-value reuse and deduplication | Existing explicit per-column compaction is the implemented policy. The new large-value case verifies six ordinary retained slots reduce to one per column for repeated large text, bytes and f64 vectors on nodes and edges, without a logical state change or loss of open pins. Existing float/JSON compaction cases protect exact payload distinctions. No automatic interning, cross-column sharing or byte-diff representation is promised. |

## Demonstrated repair: exact upsert replacements

Four native upsert routes (manual and published, node and edge) used public query
equality to suppress writes. This silently dropped signed-zero or NaN-payload
changes. A failing regression reproduced the problem before the repair.
All four now use the existing exact retained-value comparison used by history,
merges and effective property reads. Exact repeats still produce no new values,
state or journal record. FFI contains no new business logic.

## Malformed payload boundary

A second failing regression showed malformed explicit native compressed values
could enter a manual column. Shared property preflight now decodes/validates
explicit compressed text/vectors and validates compact inline length/UTF-8 before
any allocation, property write or identity reservation. Ordinary text, vectors and
scalars retain their existing validation path. The regression covers eight corrupt
forms (invalid UTF-8/inline length, broken RLE, wrong size, vector byte alignment,
unsupported compression), manual/publishing graphs, scalar/bulk/upsert/mixed calls.

Explicit already-compressed inputs now pay for decoding during preflight; no
constant-time, allocation-free validation or throughput improvement is claimed.
This applies before storage optimization of ordinary input, so a normal text or
float-vector assignment does not gain this explicit-compression validation cost.
Raw pool mutation and unchecked internal/deserialization escape paths are not
promoted to checked Graph contracts; wider migration stays in 09.4b.2.

## Qualification / closeout

Final-source local qualification passed:

- `cargo test`: **1,841 passed / 53 ignored**, including ten passing doctests;
  265 completed result blocks, zero failures.
- Separate serial `killed_checkpoint_process` recovery: **one passed**.
- Fresh in-tree FFI release rebuild; two established unrelated FFI warnings.
- Unpacked final wheel: **5,163 Python passed / one skipped**, with 52 established
  validation warnings; **334 executable documentation examples passed**.
- Strict all-target Clippy, root Rust formatting, scoped Black/isort, Python 3.8
  grammar and whitespace checks passed.
- All **505 production sources / 63 packaged Python/stub files** match the pinned
  source/artifact. Production fingerprint:
  `ddbffa3c085cb6d67914d2758e484acc09192dfc3a191623b8c146c571640bad`.

Receipts: `notes/benchmarks/value-change-local-qualification-2026-12-08.json`
and `notes/benchmarks/value-change-wheel-qualification-2026-12-08.json`.

Fresh [platform run 48171976296](https://github.com/rollingstorms/groggy/actions/runs/48171976296)
targets this implementation and is pending at local closeout. It is a separate
release gate; older matrices do not qualify this source and local closure does
not claim the new platform matrix passed. No release is published.

The master inventory moves **218 → 219 checked / 50 → 49 open**, retaining
268 stable rows: **40 release-scope rows and nine deferred**. The next active
row is 07.3; its extra numeric-width choice is explicitly pending owner input.

No new property widths, automatic deduplication policy, byte-level value-diff
encoding, schema evolution or service contract is introduced. Those remain in
their original scope. The next queued major row is 07.3.
