# Explicit message-block results

`messages.apply(value)` selects the value written to the target when each node's
body finishes. The last explicit apply selects the result. Expressions computed
after that call do not override it. Applying an existing target or an imported
value reads that input; it does not move its original producer into the block.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph()
graph.add_nodes(2)
builder = AlgorithmBuilder("explicit block result")
target = builder.init_nodes(7)
imported = builder.init_nodes(9007199254740993)
with builder.message_pass(target=target) as messages:
    messages.apply(imported)
    target + 100  # Evaluated, but not selected as the result.
builder.attr.save("answer", target)
graph.view().apply(builder.build(atomic=True), persist=True)
assert [graph.get_node_attr(n, "answer") for n in range(2)] == [9007199254740993] * 2
```

The builder records an explicit body marker with a unique stage ID. Preexisting
producers remain outside the block and retain their own IDs. Foreign builder
handles reject before capture or marker allocation. Native execution resolves
the selected row/scalar through the existing typed resolver and retains its value
at the marker; exact integers, floats, booleans, nulls and text retain their types.

Ordered Gauss-Seidel and synchronous Jacobi modes retain their existing neighbor
visibility. Multiple applies select the last result; they do not publish
intermediate graph writes. Saving afterward remains explicit, with existing
ordinary/atomic clocks, transient/persistent behavior and durable recovery.
Raw native bodies with unnamed apply markers retain input resolution; older raw
bodies without markers retain their last-computed-value fallback. New Python
builders always emit explicit markers. Malformed apply arity rejects at preflight,
including zero-iteration enclosing loops.

Standalone numeric mask union, neighbor-ID, component-label and multi-source
path stages remain explicitly unsupported inside message-pass blocks. Compute
those outside. Flat block expansion remains an inspection/alternate-path boundary;
it does not reproduce ordered per-node execution by flattening instructions.
