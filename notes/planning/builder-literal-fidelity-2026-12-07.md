# Preserve literal/default domains during loop compilation

Existing 30.1/AR7.8/29.3 compatibility component; no master row added. This is
independent of the unanswered compilation-decorator contract.

## Reproduced failure and correction

A public legacy builder loop initializing `9007199254740993` returned
`9007199254740992.0`: automatic lowering coerced the integer through a float-only
register field. Similar coercions changed bool/null/text defaults or failed
before optional compilation could return to ordinary native execution.

The compiler now permits only finite f64 values in float-only constant,
initialization and missing-attribute default fields, including declarative
expression constants. It returns no optional plan for other domains; the builder
retains ordinary native execution. This preserves exact integer values and types,
null/bool/text initialization/defaults, existing native arithmetic/promotion and
canonical publication. No Rust/FFI change, new executor or silent mixed program.

Typed imported register values still preserve integer domains and execute through
the existing checked native kernels. Finite f64 literal/default paths still
compile. Existing compiled scalar/map fixtures now spell intentionally f64 register
literals as floats; they continue testing the same compiled native operations.
Alias-import fixtures exercise both compiled f64 and ordinary integer routes. New tests separately prove integer fallback,
actual published types, durable recovery and late-error rollback.

## Qualification and limits

Focused suite covers all five float-only literal/default routes, invalid/nonfinite
controls, IR/legacy initialization, node/edge missing defaults, declarative
constants, exact arithmetic imports, durable reopening and atomic rollback.
Full exact-wheel/source qualification will be recorded after gates complete.

Automatic integer-literal/default programs can now be slower because they use the
correct ordinary path. No elapsed-time or universal performance claim is made.
There is no blanket integer ban and no change to explicit native instruction
formats. Wider compiler/effect vocabulary and machine-code JIT remain open in
existing parent scope.

## Ordinary-loop export validation follow-up

The full suite caught the frontend validator assuming that post-loop named values
always came from register exports. Once faithful integer fallback retained an
ordinary body, this incorrectly rejected a valid alias created inside that body.
Validation now shares one loop-definition helper: ordinary successful positive
loops expose their actual named outputs/aliases (including nested loops),
compiled bodies expose only explicit named stores, and zero-count loops expose
only initialized carries. Temporary registers remain private. Native execution
is unchanged. Focused combined compatibility checks pass **254 cases**; the final
accepted-source exact-wheel gate is still required.

## Final local qualification

Final accepted source **4111291d** passes **5,078 packaged maintained Python cases /
329 executable documentation examples**, one skip and 52 visible existing
validation diagnostics. All 505 production sources and 63 packaged Python/stub
files match pinned bytes; sixteen changed Python files accept Python 3.8 grammar.
[Local receipt](../benchmarks/builder-literal-exports-local-qualification-2026-12-07.json),
[wheel receipt](../benchmarks/builder-literal-exports-wheel-qualification-2026-12-07.json).

Earlier focused source ef27a124 exposed the four full-suite compatibility failures
that motivated the export/fixture follow-up; its failed gate is not qualification
for the final source. All final Rust/FFI bytes and tracked build inputs match the
completed source 9973bcfc native gates: 1,807 tests (ten doctests included),
53 established ignored cases, strict all-target Clippy, root formatting and
separate serial recovery. That reuse is explicitly verified, not described as a
fresh native run. Final platform CI must qualify its own combined source.
No tag, release publication or main merge. Broader rows remain open.
