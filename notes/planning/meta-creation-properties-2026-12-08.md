# Initial meta-node properties — 17.1 component

Status: implementation and focused native checks pass; complete artifact gates
pending. Parent 17.1 and correction/withdrawal 17.2 remain open.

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
[public creation contract](../../docs/api/meta-composition.md#initial-meta-node-properties).
