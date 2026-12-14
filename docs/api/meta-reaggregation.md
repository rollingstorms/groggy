# Atomic meta-node re-aggregation

`MetaNode.re_aggregate` computes chosen columns from the meta-node's retained
source revision, then submits every output together through the ordinary native
bulk setter. Later subnode edits do not silently change that source revision.
Changing the source reference is explicit. Native string-based trait calls and
the older typed hierarchy wrapper share the same implementation.

A nonempty successful call publishes one delta on an ordinary graph. In manual
mode it stages one validated update for the next explicit publication. Empty
function maps and attributes with no source observations publish nothing. A bad
function, nonfinite numerical aggregation, invalid destination property or inactive
meta-node rejects the entire operation; existing pending manual work is preserved.
`first` and `last` use ascending source node identity. `count` counts non-null
property values of any type, including false, zero, empty strings/vectors and
nonfinite numbers. An observed all-null column produces integer zero; entirely
absent attributes remain absent and do not produce an update. The direct native
value reducer returns zero for an empty list, like array/table value counts.
Composition's `node_aggs={"size": "count"}` and its legacy row-count helper count
selected nodes instead, including those missing properties. Edge row-count
aggregation and generated `edge_count` metadata also retain their row semantics.
These counts serve different inputs. Other numeric reduction semantics are
unchanged. This corrects older re-aggregation counts that included explicit Null.
Legacy groups without a retained source reject expansion/re-aggregation explicitly;
choose and pin their source with `pin_legacy_group` before using them.

```python
from groggy import Graph

graph = Graph()
graph.add_nodes([{"cost": 2, "observations": 4}, {"cost": 3, "observations": 6}])
meta = graph.induced_subgraph([0, 1]).collapse(edge_strategy="drop_all")
graph.set_node_attr(0, "cost", 100)
prior = graph.read_view()
head = graph.current_state_id
meta.re_aggregate({"cost": "sum", "observations": "count"})
assert graph.current_state_id == head + 1
assert graph.get_node_attr(meta.id, "cost") == 5
assert graph.get_node_attr(meta.id, "observations") == 2
assert prior.node_attr(meta.id, "cost") is None
assert meta.expand().get_node_attribute(0, "cost") == 2
```

This updates the meta-node's properties. It does not edit its subnodes or create a
new group revision, and computation alone does not record a separate history event.


```python
from groggy import Graph

graph = Graph()
graph.add_nodes([{"value": None, "all_null": None}, {"value": 3, "all_null": None}, {}])
meta = graph.induced_subgraph([0, 1, 2]).collapse(node_aggs={"size": "count"}, edge_strategy="drop_all")
meta.re_aggregate({"value": "count", "all_null": "count", "absent": "count"})
assert graph.get_node_attr(meta.id, "size") == 3
assert graph.get_node_attr(meta.id, "value") == 1
assert graph.get_node_attr(meta.id, "all_null") == 0
assert graph.get_node_attr(meta.id, "absent") is None
```
