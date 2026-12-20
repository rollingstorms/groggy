# Atomic standalone sampler — 2026-12-02

Finite component of 09.4b.2, 30.1 and AR7.8 toward expanded 0.6.0.
`AlgorithmBuilder.build_sampler(atomic=True)` now uses the same program executor,
effect checks, staging, output rollback and acceptance as builder algorithms.
The standalone implementation no longer maintains a separate step loop/factory.

- [x] Share native definition/step construction, effect-order checks, execution,
  local/inherited staging, cancellation and acceptance with algorithm builders.
- [x] Validate the final sampler array and complete immutable output pins before
  publishing; missing/wrong output, foreign owner and pin failures reject first.
- [x] Support checked root creation and nested property foreach/loops with one
  accepted operation and complete failure/ID/output behavior.
- [x] Preserve immutable snapshots at collection creation; pass-through retains its
  existing pin, and explicit fresh child emission captures updated values.
- [x] Add keyword-only atomic mode to public sampler construction and retain the
  established non-atomic default. Preserve ordered programs in atomic mode instead
  of passing effects through an optimizer without property dependency edges.

Python results are frozen by the public adapter in both modes. Low-level Rust
non-atomic selector compatibility remains owner-connected. Atomic mode freezes
results before acceptance, so fallible public pin construction cannot fail after
publishing. A readonly sampler creates no version; explicit writes use the
existing coordinator. Fixed-child topology and unsupported custom effects retain
their existing guards. Direct standalone sampling is still a creator-thread
operation; this does not add standalone durable dispatch or GIL release.

`tests/atomic_sampler.rs` checks one publication for creation/properties/selection,
immutable output values, missing/bad outputs, late errors, cancellation, prior
Context output restoration, stale inputs and continued allocation.
`tests/test_atomic_sampler_pipeline.py` checks both graph kinds, nested loops,
shared sibling writes, per-child pins, archive/effective-time recovery, public
IR/optimization flags, inherited sampler construction, invalid output/body
rollback, root added-position references, empty/readonly work and stale sources.

Updated sampler/foreach contracts distinguish Python immutable results from
low-level Rust compatibility selectors and include an executable atomic example.
Final source `5cf2684298c3bbef59b343c8109a85365a0082d1` passes **1,730 native tests**
(53 ignored), **4,021 packaged Python tests** (one skipped, 23 established warnings),
**309 executable examples**, strict all-target Clippy, formatting, Python 3.8 syntax
and all 500 production/62 packaged source comparisons.
[Local receipt](../../../benchmarks/history/2026-12/atomic-sampler-local-qualification-2026-12-02.json) and
[wheel receipt](../../../benchmarks/history/2026-12/atomic-sampler-wheel-qualification-2026-12-02.json).
[Final matrix run](https://github.com/rollingstorms/groggy/actions/runs/46987700446)
passed all 21 qualification jobs, 19 wheels and the source rebuild at this exact
code source. The [verified CI receipt](../../../benchmarks/history/2026-12/atomic-sampler-ci-qualification-2026-12-02.json)
checks 500 production sources. Maintained Python/docs suites ran on Linux 3.12;
other wheels ran application/ownership checks and the source rebuild ran isolated
smoke checks. Publication was skipped. The serial native SIGKILL checkpoint-recovery
test also passed locally, separately from the 1,730-test count.
The prior sampler run 46987485727 was cancelled after the inherited native-step
factory repair and is not counted as successful qualification.

The native-step factory now retains its registered StepSpecs when used through
`BuiltSampler`. A final `emit_subgraphs` deliberately makes fresh selections using
current pending values; direct foreach output preserves the child pins. Tests cover
both choices, then change the owner and verify returned values stay immutable.
The fixed inventory remains 218 checked / 50 open (41 expanded-release rows,
nine deferred); this completes a component of the existing broad parents.
