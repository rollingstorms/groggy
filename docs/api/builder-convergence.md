# Native bounded convergence loops

`builder.iter.until_converged(watched, tol=1e-6, max_iter=1000)` checks actual
before/after values after each completed native iteration. It stops when the
absolute change of **every** watched value is at most `tol`, or when `max_iter`
is reached. At the limit it returns the final values; it does not claim they
converged. There is no Python loop over nodes or repeated FFI execution.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph()
graph.add_nodes(3)
builder = AlgorithmBuilder("bounded decay")
values = builder.var("values", builder.init_nodes(8.0))
count = builder.var("count", builder.init_nodes(0))
with builder.iter.until_converged(values, tol=0.5, max_iter=20):
    values = builder.var("values", values * 0.5)
    count = builder.var("count", count + 1)
builder.attr.save("value", values)
builder.attr.save("iterations", count)
head = graph.current_state_id
graph.apply(builder.build(atomic=True), persist=True)
assert graph.get_node_attr(0, "value") == 0.5
assert graph.get_node_attr(0, "iterations") == 4
assert graph.current_state_id == head + 1
```

Rebind the watched native value with `builder.var` as shown. Python assignment
alone records a new expression; it does not update an existing native binding.
You can also watch the original initialization handle when ordinary loop alias
inference maps it to the logical name. Explicit named bindings are clearer.

## Numeric and identity rules

Supported watched values are finite integer/float scalars, node maps, ordered
node columns and edge maps. Scalars stay scalars. Node maps/columns may use
different physical row orders, but both sides must have exactly the same actual
node IDs. Edge IDs likewise must stay identical. Changing kind/membership,
duplicate column IDs, absent variables, null/bool/text/vector/nonfinite values
reject. Empty maps/columns converge after the first body execution.

Integer differences remain exact across the entire i64 range. Mixed integer/float
and floating tolerance boundaries use the shared exact-product accumulator where
rounding could hide a residual. Tolerance is absolute, finite and nonnegative;
there is no relative norm or implicit broadcasting. `max_iter` must be a positive
signed 64-bit integer. Initial and resulting watched values are checked even when
a later value would already establish that the loop has not converged.

The convergence check observes only the watched value. Other variables,
properties or graph topology can continue changing even when the watched value
stabilizes; choose a watch that represents the intended stopping condition.

## Execution and publication

Supported ordinary nested native bodies retain cancellation, selected scopes,
immutable bindings and the existing one-acceptance atomic boundary. Persistent
atomic memory/durable runs stage all writes until successful completion; errors
roll back the run. Transient execution returns explicit attachment outputs without
publishing. Ordinary non-atomic mutation keeps its existing publication behavior.

The public context records criterion controls on `iter.loop`. It uses the ordinary
native body and omits automatic optional register compilation for this loop
to keep its established ordinary-body lowering. Explicit supplied `batch_plan`
programs also support `watched` and `tolerance`: the native executor checks the
named outer value after each complete register-program iteration. The plan must
export updated watched values using `store_value`, `store_node_prop` or
`store_edge_prop`. Watching a value the program leaves unchanged can stop after
one iteration; the criterion observes only the named binding.

Register storage is initialized once per invocation. Simultaneous carried-slot
assignments happen only between continuing iterations, after the criterion check;
they are not applied after early stopping or the final hard-limit iteration.
Nested invocations reset their watched input independently. Explicit plans retain
their own instructions even when a different ordinary body is supplied. Malformed
plans reject before atomic work; no ordinary-body fallback occurs. Nested body and IR rebuilds
preserve `watched` and `tolerance`. Per-node message blocks reject this standalone
control. If recording the context body raises, its draft stages and logical
bindings are discarded before the exception propagates. Global strategy selection and the pass-through compilation decorator
retain their separate limitations.

## Explicit supplied register program

The named binding is the criterion input/output; registers remain private. This
program exports the halved value each iteration, so it stops at 0.5 rather than
executing all twenty iterations. Its property attachment publishes once.

```python
from groggy import Graph
from groggy.builder import step_pipeline

stages = [
    {"id": "core.init_nodes", "params": {"target": "values", "value": 8.0}},
    {"id": "iter.loop", "params": {
        "iterations": 20, "watched": "values", "tolerance": 0.5, "body": [],
        "batch_plan": {"slot_count": 2, "carried_slots": [], "instructions": [
            {"type": "load_value", "dst": 0, "var_name": "values"},
            {"type": "load_scalar", "dst": 1, "value": 0.5},
            {"type": "mul", "dst": 0, "lhs": 0, "rhs": 1},
            {"type": "store_value", "src": 0, "var_name": "values"},
        ]},
    }},
    {"id": "core.attach_node_attr", "params": {"source": "values", "attr": "value"}},
]
graph = Graph()
node = graph.add_node()
head = graph.current_state_id
graph.apply(step_pipeline("register decay", stages, atomic=True))
assert graph.get_node_attr(node, "value") == 0.5
assert graph.current_state_id == head + 1
```
