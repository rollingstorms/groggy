# Effective builder update strategy

Completes the strategy-selector facade within existing pipeline row 30.1.
Previously the setter accepted `sync`/`async` then discarded the selection.
It now selects the per-builder default for later message-pass contexts:
`sync` records ordered=false (Jacobi), `async` records ordered=true
(Gauss-Seidel). Both existing native modes evaluate serially. Explicit block
options override the default, and blocks capture the default at creation.

Historical behavior remains ordered when callers never select a strategy.
Ordinary column operations, explicit neighbor-mode operators, loop limits and
publication policy retain their own explicit contracts. This scoped selector
is not a global scheduler or a claim of concurrency. No FFI or Rust change is
needed: the previously working execution-block kernels already implement both
visibility modes. Invalid modes and calls inside message blocks reject without
changing defaults. Existing plans and other builders remain independent.

Verification: 37 strategy cases cover actual chain propagation, normal/atomic,
transient/persistent and optimizer combinations, explicit overrides, captured
contexts, invalid selections, scope guards and durable recovery. Combined with
grouping, convergence and atomic-property regressions: **255 cases pass**.
Existing message-block variable-redefinition validation warnings are visible;
no warning is suppressed to establish this result. Full packaged qualification
and final source/platform evidence remain pending at the implementation commit.

User guide/example: `docs/api/builder-update-strategy.md`.
