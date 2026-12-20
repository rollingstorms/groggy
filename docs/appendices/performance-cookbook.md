# Appendix C: Performance Cookbook

Start with a representative operation, not a target node count. Measure an
end-to-end baseline and check its output before changing the implementation.
The [performance guide](../guide/performance.md) and
[benchmarks](../benchmarks/index.md) explain where existing measurements apply.

Run the Python recipes in order: the filtering example reuses the graph from Recipe 1.

## Understanding Groggy's Performance Model

Separate graph capture, selection or traversal, computation, and output
materialization when profiling. They scale with different inputs. An
interactive query over an existing view, a first capture of the graph, and
conversion to a Python object are not equivalent work.

## Recipe 1: Batch Operations Over Loops

Use a checked bulk operation when the application wants one acceptance boundary.
A loop of independent writes is not an equivalent benchmark if intermediate
versions or independent failures are part of the behavior.

```python
from groggy import Graph

g = Graph()
nodes = g.writer().add_nodes_with_attrs([{"score": 1}, {"score": 2}])
assert [g.get_node_attr(node, "score") for node in nodes] == [1, 2]
assert len(g.commit_history()) == 1
```

See [publishing writes](../api/publishing-writes.md) for validation and effective time.

## Recipe 2: Minimize FFI Crossings

If profiling shows many tiny Python-to-Rust calls, try a supported column
projection, bulk operation or native builder. Measure data conversion too: a
single call returning a large list may still allocate substantial Python data.

## Recipe 3: Use Views, Materialize Only When Needed

Reuse a pinned view for repeated questions about the **same** input. Capture
again when the question is about the latest state. Immutable does not imply
zero-copy, constant memory, or a view onto just the selected rows. An older
capture can keep backing data alive. See
[default immutable graph selections](../api/default-immutable-views.md).

## Recipe 4: Leverage Columnar Filtering

When the task admits early selection, filter before materializing a large
table. Check that the order of filtering and traversal preserves the meaning:
removing a node before finding paths may disconnect two nodes you still need
to compare.

```python
selected = g.query().filter_nodes("score >= 2")
assert list(selected.node_ids) == [nodes[1]]
```

## Recipe 5: Choose the Right Data Structure

Keep topology in a graph or view for graph traversal. Use a table for a row
projection or join, columns for typed values, and a matrix for numerical
operations. Convert at an actual data boundary; check row/entity identity and
whether the conversion preserves it.

## Recipe 6: Attribute Sparsity Optimization

Measure missing-value patterns before choosing a representation. A missing
attribute is not the same as an explicit null or a numeric zero. Project only
the columns the task needs; inspect how the receiving API represents missing
values before replacing them.

## Recipe 7: Efficient Subgraph Operations

Apply supported operations to the exact selected input rather than copying an
entire graph to make a selection. A separate owned graph is useful when you
actually need independent ownership or edits. If converting, verify what happens
to IDs, direction and properties instead of assuming an isomorphic copy.

## Recipe 8: Matrix Operation Optimization

Choose a representation supported by the operation and its dtype. Estimate
the dense allocation with rows × columns × bytes per entry before creating it,
then profile the actual peak; conversions and intermediate buffers add cost.
See [matrix formats and methods](../api/topics/matrices.md) for support boundaries.

## Recipe 9: Memory Management

Measure what stays alive alongside the current graph: earlier captures,
materialized outputs, indexes, retained history and backing values. Dropping a
Python reference is not a promise of immediate RSS reduction. Do not trade away
history as a generic optimization. Document the history the workload must keep
before considering explicit [retention or reclamation](../api/topics/storage.md).

## Recipe 10: Algorithm Selection

Choose the operation that answers the question. Unweighted hop distances are
different from weighted shortest paths; directed reachability is different
from weak connectivity. Measure the correct algorithm rather than substituting
an easier problem to improve timing.

## Recipe 11: Parallel Processing

Some supported native paths release the GIL or dispatch work across native
workers; neither implies that every Python call parallelizes. Test the route
you actually use, including input size and concurrent workload, and do not
share a writable owner across threads on the strength of a read-only example.
See [Python owner lifetimes](../api/python-owner-lifetimes.md).

## Performance Checklist

- Match data, graph type, result and publication semantics across variants.
- Record elapsed time, peak memory and build/environment details.
- Separate first capture from reuse, and in-memory writes from durable writes.
- Measure the smaller and larger cases you actually expect to run.
- Recheck correctness after optimizing.

## Profiling Tools

Use `time.perf_counter()` for elapsed time and a process-level peak RSS measure
when native allocations matter. Python's `tracemalloc` measures traced Python
allocations and is not a substitute for whole-process RSS. Record whether a
trial includes setup, conversion, I/O and warm-up; use fresh processes for
comparable peak memory measurements.

## Performance By Graph Size

There is no general small/medium/large cutoff. Compare workloads using node
and edge counts, degree distribution, property payload, retained history,
query selectivity and output size. Report the range you measured rather than
extrapolating a product-wide limit.

## See Also

- [Performance guide](../guide/performance.md)
- [Benchmarks and evidence](../benchmarks/index.md)
- [Storage formats and limits](../api/topics/storage.md)
