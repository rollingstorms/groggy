# Native grouped builder values

## Scope

Complete the existing `AttrOps.groupby` facade in row 30.1. The table engine
already supports typed grouping and aggregations; this connects that machinery
to native builder values. No master row is added.

The public result is a node map, matching loaded attributes and ordinary
arithmetic. Each original node receives its group's aggregate. A dedicated
`GroupByHandle` pins labels through the existing immutable alias boundary;
rebinding the original logical variable cannot change that capture. Values
are read when each aggregate runs. Compact group tables remain the table API.

Implemented methods: sum, mean, min, max and row count. Shared BaseTable
`group_transform` reuses stable typed key grouping and checked table numeric
reductions. Scalar finite/null keys only; numeric reductions skip nonnumeric
and null cells, count includes them. Exact unique node membership must match
between labels and values and remain within the working selection. Native
column inputs align by ID; the output uses the existing node-map consumer
contract. Python contains no grouping or reduction loop. No FFI changes.

Normal/atomic and transient/persistent execution, ordinary loops and durable
read adapters share the native read kernel. Invalid input, numeric failures
and cancellation leave the output binding untouched; atomic coordinator
rollback remains authoritative. Until numeric IR represents this stage, its
submitted statement order is retained. Grouping inside a message block rejects
before recording. Partitions are recomputed per aggregate, with no implicit
persistent cache or history.

## Verification

Focused Rust tests cover sparse/reordered column and map inputs, numeric/null
rules, typed large keys and sums, mismatched/foreign/duplicate IDs, invalid keys,
nonfinite values, overflow, empty inputs and cancellation. Public tests cover
IR/legacy recording, optimizer choices, publication modes, immutable label
aliases, composable arithmetic, ordinary loops, durable recovery and recording
guards. Executable example: `docs/api/builder-grouped-values.md`.

Final qualification and source-specific receipts will be appended after gates
finish. Prior source qualification is historical evidence only.

Focused final checks: **3 native group tests / 26 public Python cases pass**
after a fresh in-tree release rebuild. Black/isort and Python 3.8 grammar checks
pass for the new Python surface/tests. Full native, packaged Python/docs and
platform qualification remain pending at this implementation commit.
