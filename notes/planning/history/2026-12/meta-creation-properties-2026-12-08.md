# Initial meta-node properties — 17.1 component

Status: **bounded component complete**, qualified source `e43cb8fb`. Parent
17.1 and correction/withdrawal 17.2 remain open.

## Concrete gap and implementation

A retained evidence source could already become a meta-node, but initial content
and semantic labels required later property mutations. This left an intermediate
published node without its content and prevented creation under a schema requiring
episode fields when that label is supplied. The existing source-retention operation
is separate and stays explicit.

Extend the existing Python `create_meta_node(group, *, attrs=None,
effective_at=None)` on Graph and DurableGraph. Old calls remain valid. Native
`create_meta_node_with_attrs` methods lower to one shared
`Graph::prepare_meta_node_creation`: validate user properties, reject managed
identity/reference fields, validate all supplied retained references, then prepare
one batch. Existing manual/publication clocks and durable schema/framing/replay
paths remain authoritative. Rust owns validation/execution; FFI only converts
values and timestamps. Existing Rust creation methods delegate with empty attrs.
No format variant, provenance-specific value type or new graph ownership model is
introduced by this component.

## Bounded acceptance inventory

- Native publishing/manual creation, semantic label normalization, exact text,
  bytes, explicit Null, managed reference/kind, immutable prior capture and archive.
- Rejection of managed fields, malformed labels and missing references before
  IDs/pending state/history change, including manual compatibility.
- Durable stale-head rejection with unchanged bytes, one accepted version, replay
  and backup.
- Python automatic/manual/durable parity with implicit/explicit times; exact
  nested JSON/f64 vector content, input independence, historical effective reads,
  schema-required content and schema rejection without ID consumption.
- Existing pending manual work is preserved; explicit timed creation cannot
  silently flush it. Extra valid source-reference properties are checked normally.
- Existing evidence foundations: repeated episodes share a supporting revision;
  parallel edge facts remain distinct; later edits produce new frozen revisions;
  raw text/bytes survive source drop, replay and backup. Explicit rename retains
  allocated identity although frozen current-name properties differ. Independent
  owners with coincident numbers are not joined by membership queries.

## Remaining parent exit

The owner accepted **continuing stable fact identity plus its exact pinned
supported version**. Initial attributes do not complete that typed link/read API.
Group revision IDs describe content/state, and source-local numbers or frozen
external names alone do not establish cross-owner/rename identity. Combined
retention-plus-episode acceptance, first-class multi-source link reads and the
complete recovery/purge exit remain in the finite existing 17.1 inventory.
Correction and withdrawal stay under 17.2. No master rows or deferred commitments
are added. No performance improvement or general provenance completion is claimed.

See [the finite provenance exit](provenance-exit-inventory-2026-12-08.md) and
[public creation contract](../../../../docs/api/meta-composition.md#initial-meta-node-properties).

## Source-pinned qualification

Fresh source **e43cb8fb** passes **1,848 Rust tests** (including ten doctests),
**53 ignored**, strict all-target Clippy, root formatting and a separate serial
checkpoint process-kill recovery test. Fresh in-tree release extension and unpacked
wheel pass **56 focused Python / 5,212 maintained Python / one skipped / 52
established warnings**, **336 documentation examples**, Python 3.8 syntax and
scoped Black/isort. All **505 production files / 63 packaged Python/stub files**
match the commit/artifact. Two established unrelated FFI warnings remain.

[Local receipt](../../../benchmarks/history/2026-12/meta-attrs-local-qualification-2026-12-08.json),
[wheel receipt](../../../benchmarks/history/2026-12/meta-attrs-wheel-qualification-2026-12-08.json).
Production fingerprint:
`464a06db85780bf2e1ddd36d0c83049985fea156a1b5879142acb7f7feedc607`.

[Final-source platform run](https://github.com/rollingstorms/groggy/actions/runs/48227015514)
was dispatched for `e43cb8fb`; completion/receipt remains a separate gate. Earlier
[run 48224626976](https://github.com/rollingstorms/groggy/actions/runs/48224626976)
qualifies b45d512e-equivalent code with 21 required jobs / 19 wheels and publication
skipped, not this later Rust/FFI change. No release has been published.

Inventory remains **221 checked / 47 open; 36 release-scope / 11 deferred**.
This is a concrete initial-content component within 17.1, not an extra master row.

## Existing benchmark reused

`cargo bench --bench meta_creation` passes on e43cb8fb, using the existing
1k/10k/100k-member fixtures and five meta creations per owner mode. Setup and
correctness checks are excluded from creation timing; separate global-selection
checks still scan active nodes. These are current-source short observations, not
a matched speedup, allocation/RSS, FFI or production-latency guarantee.

| Source members | Mode | Median creation ms |
| ---: | --- | ---: |
| 1,000 | manual | 0.0090 |
| 1,000 | publishing | 0.0337 |
| 10,000 | manual | 0.0175 |
| 10,000 | publishing | 0.0380 |
| 100,000 | manual | 0.0296 |
| 100,000 | publishing | 0.0437 |

[Recorded samples](../../../benchmarks/history/2026-12/meta-attrs-creation-current-2026-12-08.json).
