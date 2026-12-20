# Evidence corrections and withdrawal

Corrections and withdrawal use the existing typed, timed bulk setters. No extra
lifecycle object or implicit ontology is required. A correction to an episode's
content or supporting revision changes that meta-node's properties; a correction
to a source fact changes the source graph explicitly. Neither automatically edits
the other. Existing evidence keeps its exact source pin until explicitly replaced.

```python
from groggy import AttrValue, Graph

facts = Graph()
facts.add_node(value=1)
identity = facts.node_identity(0)
episodes = Graph()
episode = episodes.create_evidence(facts.read_view(),
    attrs={"content": "Original source", "valid": True}, effective_at=10)
original = episodes.read_view_at(25)
facts.set_node_attr(0, "value", 2)
revision = episodes.retain_group(facts.read_view(), kind="evidence")
episodes.writer().set_node_attrs({
    "content": {episode: "Corrected source"},
    "contains_subgraph": {episode: AttrValue.subgraph_ref(revision)},
}, effective_at=20)
corrected = episodes.read_view_at(25)
assert original.node_attr(episode, "content") == "Original source"
assert original.meta_subgraph(episode).node_attr(0, "value") == 1
assert corrected.meta_subgraph(episode).node_attr(0, "value") == 2
assert corrected.build_group_index().fact_groups(identity) == [revision]
episodes.writer().set_node_attrs({"valid": {episode: False}}, effective_at=30)
assert episodes.read_view_at(29).node_attr(episode, "valid") is True
withdrawn = episodes.read_view_at(30)
assert withdrawn.node_attr(episode, "content") == "Corrected source"
assert withdrawn.filter_nodes("valid == true").node_ids == []
assert withdrawn.build_group_index().fact_node_references(identity) == [
    (revision, episode, "contains_subgraph")]
```

`valid` is an explicit application property in this example. It is not a reserved
field, automatic expiration rule, structural deletion, or built-in interpretation
of contradictory facts. Supply it, its initial value and any label/schema policy
explicitly. A missing value stays absent. To query currently supporting episodes,
select an effective/recorded view and apply the application's validity predicate
before building the transient group index. An unfiltered index reports retained
typed references, including withdrawn evidence; it does not infer validity.

## Publication and time

Use one `writer().set_node_attrs` batch for the related content, reference and
validity changes. Each accepted batch publishes one delta with one recorded clock;
`effective_at` is explicit here, or follows existing clock defaults when omitted.
Late corrections can have earlier effective times. Later accepted writes win
same-key/equal-effective-time conflicts. `read_view_at(t, recorded_by=cutoff)` can
reconstruct what had been accepted before a late correction. A previously returned
view/index retains its original content, source values and validity.

The source revision must already be retained for a reference switch. Retention is
an explicit metadata operation; it does not publish a property delta. Its acceptance
is separate from the setter batch. If the subsequent correction rejects or a
partial frame is discarded during recovery, that explicitly retained source may
remain unreferenced until explicit purge. Only initial
[create_evidence](atomic-evidence.md) combines new source registration and episode
creation in one acceptance. No combined correction/import API is implied.

Existing expected-state/schema validation and managed identity rules still apply.
An unknown reference or failed installed policy rejects the whole property batch;
other fields do not leak through. A source revision containing opaque legacy
identity is not silently requalified: source-qualified fact queries reject that
index, following the [identity contract](source-identity.md).

## Retention, recovery and reclamation

Original content, validity and supporting references remain historical property
values. A current reference switch does not rewrite the earlier source revision,
retarget other episodes or erase old content. Complete retained archives, durable
reopen, storage checkpoints and backup preserve those deltas, source IDs and pins.
Incomplete trailing mutation frames recover the prior complete property batch;
indeterminate writes require reopening under the existing durable contract.

Explicit purge retains source revisions referenced by retained property history
or shared branches. Pruning an unshared correction branch can make its replaced
values and source revision reclaimable; revisions still used on another branch
remain. Already returned immutable views/indexes keep readable payloads after the
owner prunes/purges/closes. There are no new permanent audit pins, automatic
expiration, backup requirement or mandatory grace period. Explicit destructive
reclamation can remove the owner's ability to reconstruct discarded history.

Structural node/edge deactivation and explicit destruction remain separate graph
operations. This workflow preserves episode identity while marking support
invalid. It introduces no automatic fact inference, confidence propagation,
withdrawal cascade or application-specific conflict resolution. Caller policy
chooses which evidence is valid and how several supporting episodes are combined.
