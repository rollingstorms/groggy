# Native entity conversions

EdgeOperations.as_subgraph returns an immutable selection of exactly that active
edge and its endpoints. Canonical Edge, MetaEdge and compatibility EntityEdge
share this conversion. Later property edits, rewiring or deactivation leave the
returned source readable. Loops select one node; parallel edges are not included.
Explicit bulk setters use the existing checked source authority, preserving the
old read and rejecting stale or foreign writeback. The conversion publishes no
state. Unknown or inactive unchecked edge handles reject before a result.

The first conversion may acquire the owner's current immutable capture; source
preparation is a real cost. Holding a source permits the existing weak cache to
reuse it. No constant-time cold-capture or new throughput guarantee is claimed.
Native low-level Subgraph::new and specialized constructors remain explicit live
execution-scope constructors; this does not change their established contract.

EdgeOperations.parallel_edges returns ascending distinct edge IDs other than the
receiver. Directed edges require matching source and target orientation;
undirected endpoint pairs may reverse. Separate parallel facts remain separate
IDs, and loop incidence does not duplicate one ID. Current endpoint revisions and
active membership govern this live lookup. The separate connects helper retains
its documented endpoint-membership test in either direction.

NodeOperations.expand_to_subgraph, is_meta_node and contained_entities recognize
the canonical contains_subgraph property. They retain contained_subgraph as a
historical alias when the primary property is absent. An explicit primary null
does not fall back to that alias. Both legacy integer scalar representations and
typed SubgraphRef values retain the existing ID mapping. The predicate keeps its
historical reference-presence meaning; it does not change managed entity_type.

Expansion reads the explicitly retained group revision, including foreign-source
values and inactive members. It does not reconstruct properties from the current
owner. A missing reference or membership-only legacy group requires explicit
source pinning through Graph.pin_legacy_group; it cannot silently invent a source.
An absent/null reference returns None. Invalid referenced groups reject.

Canonical node expansion keeps the base Subgraph return shape. The compatibility
EntityNode preserves its specialized neighborhood wrapper, centers (including
order/duplicates), hops and content ID derivation. Its contained_entities behavior
therefore remains central-only for that specialized shape. Both wrappers share
native source resolution; captured reads and owner write authority stay separate.
No new Python API, persistent representation or property-validation policy is added.

[Implementation and qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/entity-conversion-reads-2026-12-16.md).
