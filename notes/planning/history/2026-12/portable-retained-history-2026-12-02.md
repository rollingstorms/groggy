# Portable retained-history steps — 2026-12-02

Completes the seven retained-history producer implementations within existing
09.4b.2, 30.1 and AR7.8. This is work toward expanded 0.6.0, not a release or a
change to the established graph/time model. Stable checklist counts remain
217 checked / 51 open (42 expanded-release rows, nine deferred).

- [x] Port `temporal.snapshot_at`, retaining global explicit state reads and
  recorded timestamp selection on the captured owner's first-parent lineage.
- [x] Port `temporal.diff_nodes` and `temporal.diff_edges`, retaining full-owner
  net state differences and endpoint revisions independent of pending selection.
- [x] Port `temporal.window_aggregate`, retaining typed/count/numeric reducers,
  inclusive state bounds and accepted property timelines.
- [x] Port `temporal.filter` and `temporal.mark_changed_nodes`, retaining lifecycle,
  creation/deletion/property change masks and explicit Context head/window inputs.
- [x] Port `temporal.window`, retaining selected pending survivors and accepted
  existence intervals, without inventing retained history for provisional nodes.
- [x] Propagate immutable history authority through recursively prepared loops
  and fixed foreach frames; keep registry/custom callbacks off workers.
- [x] Preserve configuration/allocation/frozen group materialization, snapshot and
  index provenance, cancellation, no-effect readonly execution, atomic failure and
  journal recovery. Ordinary snapshots remain distinct from explicit owned copies.

## Implementation and bounds

Durable preparation captures a map of accepted `Arc<Commit>` references only when
one of the sealed kernels requires history, including nested children. Context is
supplied at execution, so all currently retained records are captured: native
callers can choose another retained head and explicit state reads remain global.
No graph, raw pool copy, mutable history registry or writable scratch owner crosses
the worker boundary. Retained delta values and frozen source groups are shared.
Ancestry preparation reuses `RecordedReadPlan` reconstruction; temporal indexing
uses the same checked per-record processing as owner-based indexing.

Snapshot/diff input covers accepted full-owner history. Window/lifecycle membership
follows pending selection and removals while values come from accepted lineage.
A new provisional node rejects when a lifecycle query encounters it. Pending
property writes do not become historical values or generate implicit versions.
State zero remains the empty index/window root, not a capturable accepted commit.
Recorded timestamp lookup retains second-resolution timestamp/state-ID tie rules;
it is not property effective-time reconstruction. Effective-time APIs are unchanged.

Capture preserves original history identity. Explicit reference snapshots and
indexes must belong to that history; indexes must also match the Context head.
A captured read remains executable after owner destruction or later history
collection. Acceptance retains the existing owner/branch/head/allocation/schema
checks, so an old proposal cannot publish into a newly opened owner. No index
is installed into variables, cached on the graph or persisted implicitly.
Ordinary snapshot materialization retains existing legacy membership-only group
errors; frozen retained groups remain readable. Full owned copying stays explicit.

## Verification

`tests/durable_temporal_steps.rs` checks all seven producers, known typed values,
net endpoint/property masks, surviving pending rows, nested loops, actual worker
threads, memory parity, closed-owner reads, explicit Context heads, cancellation,
output restoration and exact journal recovery. Native unit tests check index
provenance/head mismatch, recorded timestamp sibling isolation and ordinary
snapshot configuration/frozen-group materialization without a raw pool copy.

`tests/test_durable_temporal_steps.py` covers directed/undirected queries, seven
reducers, lifecycle/change predicates, empty root windows, flat/loop/foreach frames,
full-owner diff reads through partial/empty selections, immutable output lifetime,
provisional rejection and no journal/ID effects. Older rejection fixtures now use
invalid plans instead of treating supported history reads as unported kernels.
The executable API example is in [durable pipelines](../../../../docs/api/durable-pipelines.md).

Runtime `a65ccc9605fda67c360a2e39c1ee832dce4d482d` passes **1,722 Rust tests**
(54 ignored), **3,881 packaged Python tests** (one skipped, 23 established warnings),
**307 executable examples**, strict all-target Clippy, formatting, Python 3.8 syntax
and all 500 production/62 packaged Python-source comparisons.
[Local qualification](../../../benchmarks/history/2026-12/retained-temporal-local-qualification-2026-12-02.json)
and [wheel qualification](../../../benchmarks/history/2026-12/retained-temporal-wheel-qualification-2026-12-02.json).
Earlier platform CI qualifies its own pinned source; this source has no final
cross-platform claim yet.

[Cost baseline](../../../benchmarks/history/2026-12/retained-temporal-performance-2026-12-02.json) uses
one node and 1/100/1,000/10,000 accepted versions, with nine samples after three
warmups. History preparation medians range from 0.46 to 29.46 microseconds;
combined snapshot/count-index execution ranges from 7 microseconds to 4.21 ms.
Ordinary preparation at the largest fixture is 1.04 microseconds and takes no
history capture. Setup, journal initialization, publication and metadata checks
are outside timing. This is a baseline, not a before/after speedup, allocation/RSS
measurement, production budget or broad graph-scale guarantee.

Full-owner diff values do not expand durable write authority: explicit attachment
still validates the selected current frame. Tests reduce a global diff and
broadcast the scalar into the selected rows; an empty selection remains readonly,
and attaching an out-of-selection diff target rejects without journal effects.
Legacy memory root-target rules are unchanged; wider adapter/domain certification
remains within the existing parent requirements.

## Next existing priorities

1. Finish edge-aware register results and remaining public facade/IR/alternate
   plan lowering, preserving typed node/edge identity and full failure behavior.
2. Complete remaining fixed-child/provisional topology through canonical staging
   and acceptance; do not silently relax fixed selection or allocation authority.
3. Continue expanded-release certification, provenance and concurrency/service work
   from the existing checklist. A14 naming/cache/run-history and A15 production
   workload/budget choices remain explicit owner questions.

The seven history producers are complete components; these broader overlapping
parents still contain the requirements listed above and are not closed by this slice.
