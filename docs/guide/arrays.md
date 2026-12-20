# Working with Arrays

Use arrays for one column or a sequence of IDs. A graph property read returns
a `BaseArray`, including when the values are numeric. A `NumArray` is a typed
numeric sequence with a separate numerical and missing-value contract.

## Array Types in Groggy

Run this setup before the examples below.

```python
from groggy import Graph, NumArray

g = Graph(directed=True)
a, b, c = g.add_nodes([
    {"name": "Alice", "score": 2, "team": "red"},
    {"name": "Bob", "score": 4, "team": "blue"},
    {"name": "Carol", "score": 6, "team": "red"},
])
ab, bc = g.add_edges([(a, b, {"weight": 1.5}), (b, c, {"weight": 2.5})])
```

## BaseArray: Generic Attributes

### Getting BaseArrays

A property column presents the values for that read; it does not automatically
update after you write the graph. Keep a captured selection or a sourced table
when you need to preserve graph row identity with the values.

```python
names = g.nodes["name"]
assert sorted(names.to_list()) == ["Alice", "Bob", "Carol"]
preview = names[:2]
assert len(preview) == 2
assert names[0] in {"Alice", "Bob", "Carol"}
```

### Inspection

`len(column)` counts positions. `count()` counts non-null values. Here the
table conversion makes the row order and missing-value position explicit.

```python
from groggy import BaseTable

column = BaseTable.from_dict({"value": [1, None, 3]})["value"]
assert len(column) == 3
assert column.count() == 2
assert column[1] is None
```

## NumArray: Numeric Operations

### Statistical Operations

Use native reductions instead of converting to a list just to compute a
summary. Typed `NumArray` reductions can return floating results even when
the input dtype is an integer.

```python
scores = g.nodes["score"]
assert scores.sum() == 12
assert scores.mean() == 4

typed = NumArray([2, 4, 6], dtype="int64")
assert typed.median() == 4.0
assert typed.var() == 4.0  # Sample variance.
```

Use the [BaseArray reduction contract](../api/array-reductions.md) for property
columns, and the [NumArray contract](../api/numarray-reductions.md) for typed
numeric arrays. They do not have identical null, empty, or nonfinite behavior.

### Edge Weight Example

```python
weights = g.edges["weight"]
assert weights.sum() == 4.0
assert weights.max() == 2.5
```

## NodesArray: Node IDs

`g.nodes.ids()` gives a numeric ID array. `g.nodes.array()` gives a specialized
entity collection. Its length counts accessors, not individual nodes. A captured selection instead exposes `selection.nodes.ids`.

```python
assert set(g.nodes.ids().to_list()) == {a, b, c}
entities = g.nodes.array()
assert len(entities) == 1
assert entities.total_node_count() == 3
selected = g.nodes[[a, c]]
assert set(selected.nodes.ids.to_list()) == {a, c}
```

## EdgesArray: Edge IDs

```python
assert set(g.edges.ids().to_list()) == {ab, bc}
edges = g.edges.array()
assert len(edges) == 1
assert edges.total_edge_count() == 2
selected_edges = g.edges[g.edges["weight"] > 2]
assert selected_edges.edges.ids.to_list() == [bc]
```

## Common Patterns

### Filtering by Value

Filter the graph if you need matching entities and topology. A numeric column
or mask alone is not the resulting selection.

```python
selected = g.query().filter_nodes('team == "red" AND score >= 4')
assert selected.node_count() == 1
assert selected.node_attr(c, "name") == "Carol"
```

## Array vs Table vs Subgraph

| Use | When |
| --- | --- |
| Array | Inspect or reduce one sequence of values. |
| Table | Keep IDs and several columns aligned for sorting, grouping, or export. |
| Subgraph or graph view | Keep selected relationships and read more captured properties later. |

## Performance Considerations

Avoid repeated conversion to Python objects when you can use a native
reduction. A capture can retain more state than its selected values; do not
assume the capture or a column export is zero-copy.

```python
from groggy import Graph

owner = Graph()
node = owner.add_node(score=2)
old_values = owner.nodes["score"]
owner.set_node_attr(node, "score", 10)
assert old_values.to_list() == [2]
assert owner.nodes["score"].to_list() == [10]
```

## See Also

- [Array reference](../api/topics/arrays.md)
- [Accessors](accessors.md) and [tables](tables.md)
