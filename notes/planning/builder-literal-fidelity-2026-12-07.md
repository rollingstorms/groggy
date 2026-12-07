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
compile. Three older scalar fixtures and one arithmetic-map fixture now spell
those intentionally f64 register literals as floats; they continue testing the
same compiled native operations. New tests separately prove integer fallback,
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
