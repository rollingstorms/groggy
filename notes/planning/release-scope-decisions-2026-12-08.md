# Release scope decisions — 2026-12-08

These owner answers supersede older pending markers. Deferral preserves future
work; approval of a feature is not evidence of implementation.

## Subsequent release-boundary decision — 2026-12-15

The owner approved the [0.6.0 /0.6.1 split](release-split-2026-12-15.md).
It supersedes the old expanded release closure requirement, while preserving the
specific numeric/schema/service/retry/broadcast decisions below. Current inventory
is 228 checked/40 open/268 stable rows: 22 shared gate/follow-up rows, six primary
0.6.1 rows, one later-feature row and 11 previously deferred rows. No work is marked
complete by rescheduling it. The estimate is 20–35 agent-hours for 0.6.0 (about 28),
then another 30–50 for 0.6.1; this is a conditional forecast, not implementation proof.


| Topic / existing rows | Accepted decision | Remaining work |
| --- | --- | --- |
| Numeric property widths — 07.3 | Keep implemented i64, compact i32 storage, f32 and f64 for 0.6.0. Additional unsigned/other numeric widths are deferred to a future release. | The existing 23-variant portability/conversion exit is locally qualified. Close 07.3 within this accepted scope; retain wider types as future work. |
| Benchmark workload — A15.1 / 29.26 / 32 | Reuse existing algorithm time/memory comparison scripts and receipts before designing more benchmark infrastructure. | Review current harness validity and uncovered application/storage workloads. Exact hardware and acceptance budgets remain unspecified. |
| Multi-client service — A15.2 / 09.5 / 33.3 | Embedded library first for 0.6.0. Multi-client scheduling/isolation and service deployment are deferred beyond this release. | Preserve implemented writer guards, immutable readers and exclusive durable ownership. A service is not necessary for embedded use. Keep both service rows unchecked and deferred. |
| Durable retries — A16.2 / 09.4 / 10.4 | Approve optional graph-scoped request IDs: an identical retry returns its original result; reuse with different contents rejects. | The decision itself added no implementation. Implemented 2026-12-13 for durable mixed batches and their Python writer, including exact payload identity, same-frame recovery, retained original results and explicit forgetting. See [finite exit](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/durable-request-receipts-2026-12-13.md); broader 10.4 stays partial and no master row is added. |
| Broadcasting — A13.1 / 29.3–29.6 | Preserve verified supported shape/scalar/broadcast behavior; explicitly reject unsupported combinations. Broader automatic broadcasting is deferred. | Finish existing operation/domain exits without expanding to NumPy broadcasting parity. |
| Schema ownership — A07.1 / 08.3 | One installed global policy for 0.6.0; branch-specific policies deferred. | Finish the finite supported enforcement review. Historical states stay readable. |

## Existing benchmark inventory

- `notes/development/benchmark_algorithms_comparison.py`: reproducible simple
  undirected graph fixtures, result validation, repeated timing and public-call
  materialization for PageRank, connected components, LPA and betweenness.
  Its current source explicitly does **not** measure memory. LPA differences
  are reported separately. This file has pre-existing uncommitted edits; this
  decision record does not alter or qualify those edits.
- `notes/development/benchmark_graph_libraries.py`: older graph-library timing
  harness with process RSS samples before/after graph construction. An ending
  RSS sample is not a measured peak, despite its printed label. Reuse requires
  reviewing measurement semantics, not crediting old samples as peak memory.
- Existing dated algorithm-comparison receipts under `notes/benchmarks/` and
  native numerical/allocation controls under `benches/` and `notes/benchmarks/`
  are starting evidence, not universal application/storage coverage.

No external graph-library analysis was executed for this planning update. Existing
benchmark files and user edits remain untouched. No new performance result or
production-scale guarantee is asserted.

<a id="milestone-and-release-accounting"></a>

## Historical milestone and release accounting — 2026-12-08

07.3 closes on the owner's explicit width scope and existing source-pinned exit,
not on new implementation in this documentation change. Sources and gates remain
those in `property-types-exit-2026-12-08.md`: 1,844 native tests, 5,164 packaged
Python tests and 334 examples; fresh platform qualification remains a release gate.

Inventory: **220 checked / 48 open / 268 stable rows**. Of the open rows,
**37 remain in 0.6.0 scope and 11 are deferred**. Newly deferred whole rows are
09.5 and 33.3. Additional widths, branch-specific schemas and broader broadcasting
are deferred portions of existing work, not three new rows. Next major-row target:
**08.3 schema evolution**. No release has been published.
