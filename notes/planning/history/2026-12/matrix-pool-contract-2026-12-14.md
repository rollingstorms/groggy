# Native matrix memory-pool correction — 2026-12-14 / 29.4

Component implementation **ad8c251e** with capacity correction **ed269b08** fixes four
existing native storage paths. **29.4 remains open** pending its finite complete
matrix-method/domain reconciliation. This adds no stable row or feature deferral;
master remains **226 checked / 42 open / 31 release-scope / 11 deferred** after the
[array-operator closeout](array-summary-exit-2026-12-14.md).

## Observable behavior

- `memory::get_memory_pool<T>()` used to panic for every NumericType. It now returns
  one synchronized process-lifetime instance per concrete type, including all six
  built-ins and external NumericType implementations. Existing four typed helpers
  name those same pools and cache the reference for warm lookup. The private
  registry uses Any's checked type downcast; no new unsafe reinterpretation.
- Reusing a cached buffer now adds its **actual capacity bytes** to outstanding
  usage. Previously only fresh allocation added bytes, so returning a reused
  buffer subtracted from zero and wrapped the usize counter. Reusing a larger
  bucket for a smaller request is accounted correctly and clears its values.
- Rounded bucket keys no longer authorize an undersized cached buffer. A 192-element
  allocation and 256-element allocation share the rounded key 256; a cached 192
  must not satisfy a later 193-element request. Reuse checks actual capacity,
  retaining existing allocation sizes rather than padding every request to a power
  of two.
- Clearing caches preserves outstanding usage. Returning an allocation after
  `clear()` no longer subtracts from an incorrectly reset zero counter. Invalid
  alignment/bucket/layout sizes reject before changing caches or successful
  request statistics, avoiding wrapping size arithmetic/unbounded bucket growth.

The pool follows an explicit return protocol: return buffers with `deallocate`
to the pool that allocated them. Dropping without returning does not automatically
update its checkout counters. Cached bytes are excluded; counters are not RSS,
allocator-wide telemetry or a coherent concurrent stats snapshot. Historical peak
and counters survive `clear`. Registry entries live for the process lifetime;
`clear` releases their cached buffers. Existing GraphMatrix allocation/backend
selection is unchanged. No automatic pool routing or acceleration is claimed.

[Public contract](../../../../docs/api/matrix-memory-ownership.md#explicit-native-memory-pools).
The five focused tests in `tests/matrix_memory_pool.rs` cover generic/typed
identity across threads, exact reuse/clear/zero initialization, invalid-size
atomicity, rounded-bucket capacity and balanced concurrent returns. The old implementation fails the
observable singleton/counter cases; these are not tests that mirror an algorithm.

## Qualification

Final production runtime **ed269b08ab242cc1e4ef6eeaae4b38c3525cbae5** passes
**1,902 native / 53 ignored**, including ten doctests across 277 suite result
groups. Serial checkpoint-process recovery passes separately, together with strict
all-target Clippy and root formatting. The five pool cases pass again after the
**2e5d77cc** test-only slice-size spelling fix; production bytes are unchanged.

The rebuilt editable extension and fresh unpacked wheel pass **5,373 Python /
one skip / 52 expected validation warnings / 343 maintained documentation
examples**, plus the foundation example separately. The build retains three
preexisting FFI warnings. All **507 production / 63 packaged Python files** match;
source/configuration and gate-log hashes are retained in the
[local receipt](../../../benchmarks/history/2026-12/matrix-pool-local-qualification-2026-12-14.json) and
[wheel receipt](../../../benchmarks/history/2026-12/matrix-pool-wheel-qualification-2026-12-14.json).
No wheel installation or new dependency was needed for the packaged checks.

[Final platform run 49351813896](https://github.com/rollingstorms/groggy/actions/runs/49351813896)
targets fixture 2e5d77cc, production-equivalent to ed269b08, and passes **all 21 required jobs / 19 wheel combinations**, native gates and
source rebuilding; publication skipped. The [validated receipt](../../../benchmarks/history/2026-12/matrix-pool-ci-qualification-2026-12-14.json)
also records an exact comparison of all 507 production files with the actual
downloaded source archive. Earlier ad8c251e local gates/run
49348231090 were superseded/cancelled for the rounded-bucket defect. Run
49349316752 was superseded for the test-only lint fix. Neither cancelled run is
credited as complete platform qualification. The preceding array-only 8efe96f4
has its own successful 21-job/19-wheel gate; it does not qualify the newer pool
source. CI resolves dependency locks independently.

## Remaining matrix exit

Reconcile the **provided dense/logical-layout/CSR numerical methods**, Python
spellings and native-only aliases against the completed arithmetic, indexing,
constructor/conversion, reductions, sparse expansion/factors, solve/refinement,
rank/condition and PCA-consumer suites. Reuse existing tests and documented
unsupported domains. A raw declaration count does not itself close 29.4.
Decomposition promises retain 29.5, throughput/budgets retain 29.6/29.26, and
connected graph/table ownership and unsupported frontend integration retain their
existing rows. This component does not certify lazy/device storage, external
accelerators or universal differentiation.
