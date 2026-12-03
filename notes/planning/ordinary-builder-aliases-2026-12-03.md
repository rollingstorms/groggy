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
Qualification and bounded costs follow after final artifact gates. Real alias
execution adds lookup/validation and retained bindings compared with substituting
a source name. No universal performance or allocator/RSS guarantee is claimed.
