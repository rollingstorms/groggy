# 07.3 — Property types: finite remaining work

Status: **open**. The additional numeric-property-width decision is pending.
The current-type/reference inventory and f32 integer conversion repair are
locally qualified at source `9247a7aa2a1fd62c40fee6e2d685ef5092ceb421`
(implementation `ed6fef80`; the later commit adds ontology regression evidence). This does not add a stable
checklist row or reopen completed 07.3a/07.3b work.

## Current inventory and portability evidence

| Family | Current native representations | Evidence / boundary |
| --- | --- | --- |
| Signed integers and Boolean | Int(i64), compact SmallInt(i32), Bool | `tests/property_values.rs`, `tests/property_float64.rs` and the 07.4 23-variant matrix. Compact i32 is storage optimization of signed integer properties; it does not imply u32/u64 or all NumPy integer widths. |
| Floating scalars and vectors | Float(f32), Float64(f64), FloatVec, CompressedFloatVec, Float64Vec | `tests/property_float64.rs`, `tests/restoration_float_bits.rs`, Python float64/default tests and 07.4 storage cases retain widths, finite precision, signed zero and NaN bits. Explicit narrowing is a conversion, not a lossless identity operation. |
| Text | Text, CompactText, CompressedText | Logical UTF-8 content survives normalization of physical storage. Malformed compact/compressed input now rejects in shared checked preflight; see 07.4. |
| Collections, binary and structured | IntVec, TextVec, BoolVec, Bytes, Json | Typed empty values, exact JSON spelling/large JSON numbers, binary bytes and historical type replacement have existing property/history/codec coverage, supplemented by the 23-variant matrix. Structured JSON does not imply first-class arbitrary object types. |
| Null / absence | Null is a value; absence is no mapping / optional history value | Existing 11.2 and 07.4 exits distinguish null, unset, entity deactivation and historical restoration. |
| Temporal values | UtcInstant, Date, Duration | Accepted native microsecond UTC/date/fixed-duration contract is complete under 07.3b. Temporal native/Python/schema/history/archive/journal tests remain evidence; local calendar/timezone-name types are not inferred. |
| Entity ID collections | NodeArray, EdgeArray | Numeric typed ID values, not implicit ownership or liveness references. Independently scoped group archive cases preserve numeric IDs without remapping them into the root graph. |
| Pooled references | SubgraphRef and retained immutable source revisions | Full graph archives and journals carry frozen source groups and aliases; active JSON deliberately rejects references without their backing pool. New detached revision tests exercise source-owner destruction, node-ID scope overlap, old/new revisions, exact f32/f64 values, native temporal values, general edge reference properties, real retain-group journal records, duplicate-revision no-op, backup and explicit compaction. |

All 23 current AttrValue variants are accounted for. Per-family Rust/Python/schema
fixtures plus `tests/value_change_semantics.rs` establish existing value semantics;
they are not claims about unimplemented numeric types. The new direct native
`retain_group_revision` tests are in `tests/property_type_portability.rs`.

## Concrete repair: checked f32-to-integer conversions

Before repair, `AttrValue::Float(2^31).to_numeric_type(Int32)` returned a saturated
maximum integer, because `i32::MAX as f32` rounds up to 2^31. The Int64 route
accepted any finite f32, so large finite values saturated as well. A failing
boundary regression reproduced the problem.

Both routes now widen the original f32 exactly to f64 and reuse the existing
checked integer conversion. This removes duplicate weaker bounds logic while
preserving rounding halfway away from zero, valid lower endpoints, largest
representable interior values, target widths and nonfinite rejection. Native
boundary tests independently assert rejected overflow and exact in-range results.
No new numeric width or conversion policy is introduced.

## Remaining exit requirements

1. **Complete:** source-pinned local qualification of the conversion repair; see below.
2. Obtain the explicit owner answer about numeric property widths. The question
   offers the implemented i64/f32/f64 contract (plus compact i32), additional u64,
   or a broader explicitly defined set. No answer is assumed.
3. Implement any additional approved types through their complete
   native/Python/schema/history/storage lifecycle, if required by that answer.
4. Update the API/type contract and close this existing row only when the chosen
   scope and its qualification are complete. Keep any further type ambition
   explicit rather than silently retiring it.

The portability portion is bounded and evidenced above; it must not trigger
another general reader/algorithm audit. The next queued major row is 08.3.

## Qualification

- `cargo test`: **1,844 passed / 53 ignored**, ten passing doctests, zero failures;
  266 completed result blocks. The separate serial process-kill recovery test passes.
- Fresh FFI release rebuild and unpacked wheel: **5,164 Python passed / one skipped**,
  with 52 established validation warnings; **334 documentation examples passed**.
- Strict all-target Clippy, Rust formatting, scoped Black/isort, Python 3.8 grammar
  and whitespace checks pass. Two unrelated established FFI warnings remain.
- All **505 production sources / 63 packaged Python/stub files** match the pinned
  tree/artifact; production fingerprint:
  `14f62ddd58744059763e35bb50aca9711f3c772d1c7b36c9b7cebcbe82fe3963`.

Receipts: `notes/benchmarks/property-types-local-qualification-2026-12-08.json`
and `notes/benchmarks/property-types-wheel-qualification-2026-12-08.json`.

Fresh platform qualification is still a release gate for this changed runtime.
Run 48171976296 targets preceding `d216b6b5`; it cannot qualify this conversion
repair. The extra widths answer is pending, so 07.3 remains open despite completed
current-type/reference work. Master remains **219 checked / 49 open**, including
40 release-scope rows and nine deferred. No release is published.
