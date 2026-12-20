# Pipeline history policy closeout — 2026-12-02

Checklist 30.2 asks whether pipeline runs and intermediate outputs themselves
become retained graph history. That policy was already decided by the owner in
[workbook A14.2](../../open-questions-appendix-2026-10-20.md): transient runs by default,
with explicit result/provenance persistence (decision recorded 2026-10-22).

- [x] Ordinary computation, diagnostics and emitted immutable outputs are transient.
- [x] Explicit graph/property writes use the canonical operation/delta boundary.
- [x] Readonly pipeline work creates no version or journal bytes, including durable
  retained-snapshot output and empty/zero numeric-register execution.
- [x] Keep A14.1 naming/cache and an explicit run-recording feature in the remaining
  builder/provenance scope; no dedicated recording API is claimed by this closeout.

The existing decision is verified by `test_recorded_timestamp_snapshot_is_pinned_and_readonly_creates_no_version`
in `tests/test_durable_temporal_steps.py`, `test_empty_edge_registers_and_zero_iteration_plans_do_not_publish`
in `tests/test_checked_edge_registers.py`, and the native readonly worker and atomic
publication suites. Final source `324590fc` passes 1,727 Rust tests, 4,000 Python
tests and 308 executable documentation examples. This closes the policy row;
implementation of optional run recording remains explicit open work under 30.1.

Stable inventory changes from 217 checked / 51 open to **218 checked / 50 open**:
41 expanded-release rows and nine deferred. No stable row is added or removed.
