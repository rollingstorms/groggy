# Accessor column assignment

`graph.nodes[name] = values` and `graph.edges[name] = values` marshal the entire
column and call the existing native bulk setter once. Empty, small and large
columns use the same checked mutation boundary. Array length must match the
accessor's selected entity IDs, in its existing ID order. Read `.ids()` when
matching positional input to explicit entity IDs; ascending order is not implied. Initial values are decoded before mutation;
semantic kind, liveness and property validation belong to native preparation.

```python
from groggy import Graph

graph = Graph()
graph.add_nodes(2)
old = graph.read_view()
head = graph.current_state_id
ids = graph.nodes.ids().to_list()
graph.nodes["value"] = [1.25, 2.5]
assert graph.current_state_id == head + 1
assert old.node_attr(0, "value") is None
assert graph.read_view().node_attr(ids[1], "value") == 2.5
head = graph.current_state_id
try:
    graph.nodes["labels"] = [["Good"], ["Duplicate", "Duplicate"]]
except ValueError:
    pass
else:
    raise AssertionError("Invalid later label row must reject the whole column")
assert graph.current_state_id == head
assert graph.get_node_attr(0, "labels") is None
```

Publishing owners accept one delta for a nonempty column, using the existing
batch clock default. Empty input publishes nothing. Explicit manual owners stage
one prepared bulk update and preserve earlier pending work. Rejection changes no
prefix rows, history, IDs or pending values. Previously returned immutable reads
keep their captured values. This is an explicit owner mutation; assigning through
an immutable read result is not enabled by this change.

The old FFI split at ten entities is retired. Its small-input branch called the
scalar setter per row, creating several publications and allowing a bad later row
to leave a changed prefix. Its large-input branch converted native values back to
Python dictionaries before decoding them again. The shared path preserves typed
values directly and leaves operation semantics in Rust. This is correctness and
consolidation under 09.4/09.4b/19.2; no general throughput guarantee is implied.
