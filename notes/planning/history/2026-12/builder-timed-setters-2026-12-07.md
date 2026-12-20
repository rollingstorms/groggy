# Timed bulk builder setters and faithful attachment lowering

Existing 09.4b.2/30.1/AR7.8 component; no new master row.

The canonical native attachment kernels already support explicit effective time.
`AttrOps.save` and `save_edge` now expose keyword-only `effective_at`, validating
signed i64 microseconds (excluding bool) before recording. Omission/None retains
the engine clock. Legacy lowering forwards the timestamp to the native kernel.
Foreign node handles now reject like foreign edge handles. No FFI/Rust change.

The existing native contract requires persistent atomic execution for timed
attachments. Public calls preserve that guard; this is not a new implicit
transaction default. Node/edge, optimizer/recording modes, ordinary loops and
durable reopening retain exact clocks and canonical rollback behavior.

A focused compiler probe found a related semantic mismatch: register
`StoreNodeProp` exports a runtime binding, not a graph attribute. The old private
`_lower_store` treated `attach_attr` as that instruction, and missed the public
setter's input/name spelling. Enabling those spellings would compile a program
that never writes the graph attribute. Automatic compilation now rejects this
unsupported effect and retains the ordinary body. The erroneous lowering is
removed; no existing native register instruction or explicit binding API is
retired. This guard applies to both timed and untimed property attachments.
A future compiled property-write operation must use canonical staging explicitly.

Focused verification: **116 public cases pass**, including timed setters,
existing register plans and immutable binding-order suites. New cases cover
explicit clocks, mode rejection, invalid controls before recording, default
clock/last-write rules, ordinary loop stores with exact wide integers, durable
history reconstruction, and late failure rollback. Full final-source packaged
gates and qualification will be recorded separately. The compilation-decorator
contract question is independent and remains unanswered at this point.

## Source-specific qualification

Source **dbae6733** passes **4,998 packaged maintained Python cases /
328 executable documentation examples**, one skip and 52 visible existing
validation diagnostics. All 505 production files and 63 packaged Python/stub
files match pinned bytes; eleven changed Python files accept Python 3.8 grammar.
[Local receipt](../../../benchmarks/history/2026-12/builder-timed-setters-local-qualification-2026-12-07.json),
[wheel receipt](../../../benchmarks/history/2026-12/builder-timed-setters-wheel-qualification-2026-12-07.json).

All Rust/FFI files and tracked build inputs match source 9973bcfc, so the completed
1,807-test, strict all-target Clippy, root-format and serial checkpoint gates are
reused with explicit source/log hashes, not described as freshly rerun for this
Python-only follow-up. Platform CI must run fresh native gates on its own source.
No release publication, tag or main merge. Broader parent rows remain open.

The final combined source **4111291d**, including subsequent literal/export fixes,
passes all 21 required jobs / 19 wheels / 505 production-source checks in
[run 47899391401](https://github.com/rollingstorms/groggy/actions/runs/47899391401),
including fresh native gates and source rebuilding.
[Verified receipt](../../../benchmarks/history/2026-12/builder-literal-exports-ci-qualification-2026-12-07.json).
Publication skipped; the cancelled intermediate run is not used as qualification.
