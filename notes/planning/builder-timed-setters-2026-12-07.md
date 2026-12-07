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
