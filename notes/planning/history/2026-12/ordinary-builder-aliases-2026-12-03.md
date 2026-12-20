# Ordinary builder immutable aliases — 2026-12-03

Finite public facade component of 09.4b.2 / 30.1 / AR7.8. Stable checklist counts
remain 218 checked / 50 open; no new row or blanket parent closeout.

- [x] Route ordinary AlgorithmBuilder aliases to the existing native immutable
  binding, retaining actual names for compiled-loop imports.
- [x] Share the same alias encoding in sampler builders while retaining their
  established implicit-output chaining.
- [x] Preserve statement order when aliases precede later producers, until the
  optimizing IR models alias/mutation dependencies. Atomic mode already keeps
  the original program. Keep malformed aliases visible to native validation.
- [x] Cover exact integers and logical values, both builder modes, optimizer
  settings, memory/durable workers, recovery, sampler outputs and atomic failure.

## Reproduced failure

A public builder initializes original=2, binds saved=original, updates original
in place to 9 and attaches saved. Before this change, it attaches 9. The facade
removed aliases and substituted source names. Native aliases already had the
correct immutable copy-on-write semantics; the facade bypassed them.

Both public encoders now emit native aliases in order, through one shared encoder.
No graph algorithm, storage logic or value-copy implementation moves into Python
or FFI. The native kernel remains authoritative. `_resolve_with_alias` stays as a
compatibility helper for explicit callers/nested lowering; ordinary top-level
encoders no longer populate a second runtime alias model.

Evidence: `tests/test_builder_alias_capture.py`. The finite fix follows the
[ordered compiled bindings](ordered-typed-loop-bindings-2026-12-03.md); it does not
certify every alternate IR/parallel-plan feature or custom/streaming route.
Exact source **1d1c3049** passes **4,263 packaged Python tests** (one skipped,
23 established warnings), **313 executable examples**, Python 3.8 syntax,
**501 production-source** archive comparisons and **62 packaged Python/stub**
byte checks. All **439 Rust sources and Cargo inputs** match qualified 0e3f2b63;
its **1,750 native tests** (53 ignored / ten passing doctests), strict all-target
Clippy and serial SIGKILL recovery apply unchanged. [Local receipt](../../../benchmarks/history/2026-12/builder-alias-local-qualification-2026-12-03.json)
and [wheel receipt](../../../benchmarks/history/2026-12/builder-alias-wheel-qualification-2026-12-03.json).
Final platform qualification is recorded separately. The prior ordered-binding
matrix does not qualify these later Python facade changes. No publication.

[Matched public-call control](../../../benchmarks/history/2026-12/builder-alias-performance-2026-12-03.json)
compares valid readonly alias chains on fresh owners. Two warmups and five timed
samples per case, eight cases / 40 timed samples, after local jobs ended. Medians:

| Nodes | Aliases | Before ms | After ms |
| --- | --- | --- | --- |
| 1,000 | 1 | 1.36 | 1.82 |
| 1,000 | 100 | 1.77 | 2.09 |
| 10,000 | 1 | 16.41 | 18.30 |
| 10,000 | 100 | 15.55 | 15.73 |

The receipt pins helper source, both wheels/imports, exact sources and all samples.
This measures real alias execution against former name substitution in a workload
where both results are valid. Mutation-heavy correctness fixes cannot be timed as
valid old/new equivalents. The machine was otherwise unisolated; setup and
all-result/one-acceptance assertions are excluded. Real alias
execution adds lookup/validation and retained bindings compared with substituting
a source name. No universal performance or allocator/RSS guarantee is claimed.

## Child-body completion

- [x] Loop and foreach body encoders share one ordered lowering helper. Foreach
  aliases now use the same native immutable capture, including real names imported
  by compiled child loops. Compatibility mappings are shadowed after a new bind.
- [x] Remove the obsolete unreachable alias-as-no-op encoder branch.

Eight additional memory/durable, IR/legacy and nested-loop fixtures verify saved
child values, single acceptance, immutable emissions and recovery. This completes
the same finite facade task; no new stable row is added. Final combined-source
qualification supersedes the earlier root-only facade evidence above.

### Final combined-source qualification

Source **462b3ae3** passes **4,271 packaged Python tests** (one skipped, 23
established warnings), **313 executable examples**, Python 3.8 syntax and all
**501 source / 62 packaged-file** checks. Its 439 Rust sources and Cargo inputs
remain identical to the **1,750-test** native qualification, strict Clippy and
serial crash-recovery source. [Final local receipt](../../../benchmarks/history/2026-12/builder-child-alias-local-qualification-2026-12-03.json)
and [final wheel receipt](../../../benchmarks/history/2026-12/builder-child-alias-wheel-qualification-2026-12-03.json).
Intermediate matrices 47166710317 and 47168385317 were cancelled as superseded;
their partial successes are not credited as complete platform qualification.
Final combined-source CI is recorded separately. No publication.

[Final bounded control](../../../benchmarks/history/2026-12/builder-child-alias-performance-2026-12-03.json)
retains the helper, both qualified wheels, every sample and an uncredited
preliminary pair that may overlap the Rust audit probe. The primary quiet pair
ran after that probe and all local jobs ended: 1k nodes / 1 and 100 aliases,
**1.74→1.39 / 1.74→1.72 ms**; 10k nodes / 1 and 100 aliases,
**18.07→17.61 / 18.48→18.00 ms**. Timings varied across repeated runs, including
the earlier root-only measurements above. No speedup or unchanged-cost claim
follows; real bindings still perform lookup/validation and retain shared values.

## Final platform handoff

[Combined-source run 47170476940](https://github.com/rollingstorms/groggy/actions/runs/47170476940)
targets final production source 462b3ae3 (the publication commit has identical
production bytes). All **21 qualification jobs / 19 wheels / 501 production
sources** pass in the [verified receipt](../../../benchmarks/history/2026-12/builder-child-alias-ci-qualification-2026-12-03.json).
The full maintained Python/docs suites ran on Linux 3.12; other wheels ran
application/ownership checks, plus an isolated source rebuild. Publication was
skipped. Earlier intermediate matrices were cancelled as superseded and are not credited.
