# Checked raw CSR readers — 2026-12-07

Bounded component of **01.2 / 02.2 / 03.2 / 19.2 / 28.16 / AR2 / AR7.11**.
No new stable checklist row; broader liveness and adjacency parents remain open.

## Component checklist

- [x] Reproduce the public BFS source-index panic before repair.
- [x] Validate raw CSR shape, complete neighbor domain, unique row identities and source.
- [x] Add fallible raw BFS/Dijkstra entry points, keeping compatibility signatures.
- [x] Reject invalid unreachable Dijkstra weights and accumulated distance overflow.
- [x] Clear both caller buffers on failure while retaining reusable capacity.
- [x] Make the public Dijkstra heap entry nameable from external crates.
- [x] Share native BFS/Dijkstra kernels rather than retain duplicate traversal loops.
- [x] Verify 1,024 small directed/reverse-expanded topologies against independent closure.
- [x] Verify captured topology remains readable after owner deactivation.
- [x] Document raw-buffer scope, direction/parallel semantics and validation costs.
- [x] Complete native/Python checks for the raw-reader implementation.
- [ ] Record matched raw/prepared-call timing controls.

## Reproduced and repaired

`compatibility_bfs_rejects_out_of_range_source_without_panicking` fails on the
prior source at `utils.rs:283`, indexing row 1 into a one-row distance buffer.
Raw traversal previously trusted offsets, source and row IDs, and Dijkstra did
not reject negative/nonfinite unreachable weights or nonfinite path sums.
Its public signature also exposed a crate-private heap-entry type.

`Csr::validate()` checks mutable caller-owned buffers without sorting, deduplicating,
or changing topology. New checked helpers return explicit errors. Compatibility
helpers return zero on invalid input, with both buffers empty. Valid output
sentinels and capacity reuse remain. Missing Dijkstra pairs retain unit cost;
unused weight-map entries are ignored. The opaque queue type is public, with
internal fields. This is Rust API work; no new Python facade is introduced.

Native captured readers and raw adapters share trusted-topology fill kernels.
Captured inputs retain their existing preparation and cancellation boundaries;
only raw adapters repeat complete buffer/mapping/weight validation. No graph
capture, pool-liveness inference, index, checkpoint or retained cache is added.

## Regression scope

Six external-crate tests cover malformed offsets/neighbors, empty/default layouts,
mismatched or duplicate row IDs, bad source indices, buffer reuse, a singleton,
parallel/unsorted incidences, self-loops, signed-zero cycles, negative/NaN/infinite
unreachable weights, unused map entries and path overflow. The exhaustive test
checks all 512 three-node adjacency masks with and without reverse expansion,
all three sources, against independent Floyd–Warshall hop/weighted closures.
A captured-input test compares both raw and prepared readers after deletion from
the live owner. Graph construction and analysis use Groggy APIs exclusively.

## Open scope

Raw CSR cannot certify graph liveness or historical provenance. Direct `neighbors`
access and the low-level scratch builder retain trusted caller preconditions.
The legacy whole-forest `TemporalIndex::from_history` remains distinct from an
explicit-lineage retained index. Wider reader/algorithm domain certification,
alternate invocation adapters and production performance budgets remain open.
Master inventory remains **218 checked / 50 open / 268 total**.


## Local implementation checks

The raw-reader source passes **1,813 native tests**, strict all-target Clippy and
formatting. An in-tree release extension rebuild passes **5,078 maintained Python
tests / 329 executable examples**, with one skip and 52 existing validation
warnings. These checks precede the separate temporal-coordinate follow-up;
combined final-source qualification and performance controls are recorded separately.
No platform qualification or release publication is claimed here.


## Measured validation follow-up

The initial matched controls compare pre-repair `adf69a94` with checked readers
at `8ed52fa7`. Raw BFS medians rise 1.69–2.17x on 1k/10k/100k directed chains;
prepared BFS ratios span 0.773–0.967x and prepared Dijkstra 0.757–1.256x.
These unisolated timings establish validation cost, not a broad speed claim.
Every sample and binary/helper identity is retained in
`../benchmarks/raw-csr-reader-controls-2026-12-07.json`.

The follow-up validates strictly ascending row IDs with a linear window scan,
avoiding the temporary uniqueness set for canonical captured mappings. Arbitrary
unsorted unique mappings retain the checked set fallback. Complete raw-buffer and
Dijkstra weight validation remain. Repeat controls and combined-source gates
will qualify the follow-up separately.
