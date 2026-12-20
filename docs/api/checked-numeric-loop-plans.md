# Checked numeric and topology loop plans

The serialized `iter.loop.batch_plan` compatibility frontend can now lower a
fully supported numeric/topology program to the same checked kernels as ordinary native
steps. It works in persistent atomic memory execution and in `run_durable`.
This does not make every loop body, IR frontend, or custom step portable.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import step_pipeline

initial = GraphBatch(effective_at=0)
initial.add_node()
graph = Graph()
graph.writer().apply_batch(initial)
with TemporaryDirectory() as folder:
    path = Path(folder) / "numeric.journal"
    store = DurableGraph.create_from_graph(path, graph)
    retained = store.read_view()
    head = store.current_state_id
    steps = [
        {"id": "core.init_nodes", "params": {"target": "x", "value": 1e-20}},
        {"id": "core.attach_node_attr", "params": {
            "source": "x", "attr": "x", "effective_at": 10}},
        {"id": "iter.loop", "params": {
            "iterations": 2, "body": [], "batch_plan": {
                "slot_count": 2, "carried_slots": [], "instructions": [
                    {"type": "load_node_attr", "dst": 0, "attr_name": "x", "default": 0.0},
                    {"type": "load_scalar", "dst": 1, "value": 1e-20},
                    {"type": "div", "dst": 0, "lhs": 0, "rhs": 1},
                    {"type": "store_node_prop", "src": 0, "var_name": "answer"},
                ]}}},
        {"id": "core.attach_node_attr", "params": {
            "source": "answer", "attr": "answer", "effective_at": 20}},
    ]
    pipeline = Pipeline([step_pipeline("checked numeric loop", steps, atomic=True)])
    result = pipeline.run_durable(store)
    assert result.write_state_id == head + 1
    assert result.node_attr(0, "answer") == 1.0
    assert retained.node_attr(0, "x") is None
    store.close()
    recovered = DurableGraph.open(path)
    assert recovered.read_view_at(15).node_attr(0, "answer") is None
    assert recovered.read_view_at(20).node_attr(0, "answer") == 1.0
    recovered.close()
```

## Supported instruction inventory

- `load_value`, `store_value`, `load_node_prop`, `store_node_prop`, `load_scalar`, `init_nodes`,
  `load_node_attr`, `load_edge_attr`, `load_edge_prop`, `store_edge_prop`,
  `graph_node_count`, `graph_edge_count`, `broadcast_scalar`.
- `add`, `sub`, `mul`, `div`, `min`, `max`, `pow`.
- `abs`, `sqrt`, `exp`, `log`, `clip`, `recip`.
- `compare`, `where`, `reduce_scalar`, `mode_list`.
- `normalize` with `sum`, `mean`, `min` or `max`.
- `node_degree`, `collect_neighbor_values`, `neighbor_aggregate`, `neighbor_mode`.
- `update_in_place`, `neighbor_mode_update`.
- `fused_neighbor_mul_agg`, `fused_madd`, `fused_axpy` (the historical serialized
  spellings `fused_m_a_d_d` and `fused_a_x_p_y` remain accepted).


These 40 instruction forms use native operand contracts. For example,
`add/sub/mul/div` require a map operand; a scalar broadcast remains explicit.
`mode_list` requires list-valued node inputs. Supplying a supported opcode does
not make invalid input types valid. Legacy literal fields are already `f64`;
this API cannot recover integer bits lost when a frontend creates such a literal.
Loaded integer properties and variable values retain their types, including
integers above 2^53. `store_node_prop` writes a caller variable; an explicit
attribute attachment is what stages a graph property change.

Registers live in a private frame. A caller variable called `slot/0` cannot
collide with register zero. Destinations may alias their input registers.
Between iterations, all carried values are read before any carried destination
is assigned. Duplicate carried destinations reject. Registers initially contain
zero-valued node maps, preserving the legacy initialization convention.

Malformed supplied plans reject, including at zero iterations; they never
silently select a different body. Negative iterations, out-of-range slots,
nonfinite controls, negative epsilon and reversed clip bounds reject. A valid
zero-iteration plan executes no instructions. Tiny nonzero divisors remain
nonzero; true division by zero reports the native error. Numeric comparison uses
exact ordering, including mixed integer/float inputs; equality does not apply an
implicit tolerance. Streaming comparison uses that same comparator.

Normalization divides by the signed sum, arithmetic mean, minimum or maximum.
A divisor whose absolute value is at most epsilon rejects; checked execution
does not clamp a negative or tiny divisor to epsilon. All inputs, intermediates
and outputs must be finite. Empty sum normalization rejects; empty mean/min/max
return empty maps. Every declared serialized instruction now uses checked
lowering; there is no fallback arithmetic/graph interpreter.

## Immutable value bindings

`load_value` binds an existing caller value into a register; `store_value` binds
that register into the caller namespace. Both share the immutable native value,
matching ordinary `alias`: no numeric cast, scalar broadcast, membership
projection or graph attachment occurs. Node/edge maps, columns, scalars and
immutable graph/table/history values keep their domains. The consuming kernel
still enforces its own operand contract. Missing names reject; a valid zero-loop
executes no bindings.

Python loop aliases now execute in statement order. A saved value remains readable
when its source is redefined or the source register is reused. Aliases can be
read later in the same body; repeated aliases bind independently. External imports
retain their native domain, and the frontend recognizes only executed named stores
as compiled-loop exports. Its private temporary registers are not named exports.
Both legacy binary spellings and IR arithmetic use this checked lowering.
Loop IR construction captures its body, loop-variable pairs and supplied plan.
Inspection JSON and executable step exports retain independent copies of all
three, including an explicitly empty or invalid plan; export never silently
changes that plan into a fallback body. The builder-to-IR adapter preserves zero
iterations and invalid explicit controls too; it does not turn zero into one,
truncate a fractional count or discard an empty supplied plan. Native validation
remains responsible for rejecting malformed controls and plans.

```python
from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import AlgorithmBuilder
from pathlib import Path
from tempfile import TemporaryDirectory

batch = GraphBatch(effective_at=0)
batch.add_node()
batch.add_node()
batch.add_edge(0, 1, weight=2)
batch.add_edge(1, 1, weight=8)
graph = Graph(directed=True)
graph.writer().apply_batch(batch)
before = graph.read_view()
builder = AlgorithmBuilder("compiled edge values")
weights = builder.load_edge_attr("weight")
with builder.iterate(2):
    scaled = builder.var("scaled", builder.core.mul(weights, 3.0))
total = builder.core.reduce_scalar(scaled)
reference = builder.init_nodes(0)
builder.attach_as("total", builder.core.broadcast_scalar(total, reference))
with TemporaryDirectory() as folder:
    store = DurableGraph.create_from_graph(Path(folder) / "values.journal", graph)
    head = store.current_state_id
    result = Pipeline([builder.build(atomic=True)]).run_durable(store)
    assert result.write_state_id == head + 1
    assert result.node_attr(0, "total") == 30.0
    assert before.node_attr(0, "total") is None
    store.close()
```

The compatibility pointer facade can project numeric node columns onto its selected
node IDs. Edge and opaque values remain typed outputs, but cannot enter node-shaped
JIT pointers. The binding operations share references; they still perform name
lookups, and a compiled alias now adds an immediate register binding. No speed,
allocation/RSS or production latency guarantee follows from this change.

## Remaining boundary and cost

`load_edge_attr` now binds an edge register containing the selected edge IDs and
typed property values. It no longer creates an ambient variable named after the
attribute while leaving a default scalar in the destination register. Explicit
`load_edge_prop` imports a numeric edge-map variable; `store_edge_prop` exports an
edge map or broadcasts a scalar to selected edge IDs. Neither changes graph
properties: explicit `core.attach_edge_attr` remains the publication boundary.

Node and edge registers retain separate domains, including when IDs happen to
coincide. `load_node_prop`/`store_node_prop` never reinterpret an edge map as node
rows. Mixed-domain operations use the same native errors as ordinary steps.
Supported arithmetic, unary functions, comparison/where, reductions and normalization
operate on edge maps through those shared kernels; node-neighbor routines retain
their node-only contracts. `broadcast_scalar` remains node-shaped. A scalar can be
exported to edges explicitly with `store_edge_prop`. Initial legacy registers remain
zero-valued node maps; they are not implicitly edge maps before an edge assignment.

The native `BatchExecutor` retains typed outputs and the existing node-shaped f64
pointer facade. Edge registers cannot enter that facade: `get_slot_pointers()`
returns no pointers and `try_get_slot_pointers()` returns an explicit error while
an edge or opaque register remains. No edge-length allocation is handed to a node-count
consumer. JIT execution remains disabled. `BatchInstruction::LoadValue` and
`StoreValue` are new variants; downstream exhaustive Rust matches must add arms;
existing serialized instruction names and node result contracts remain.

Ordinary recursively prepared loop bodies also run on durable workers. Remaining
public facade/IR and alternate-plan metadata/lowering, streaming and custom effects
retain their existing guards. The Python IR compiler preserves typed external values and ordered aliases;
supported edge arithmetic now compiles through the same kernels. Node-only
operations still reject edge operands at execution.
There is no change to naming, cache or run-history policy.

The Python compiler keeps graph-default neighbor expressions on their ordinary
native expression path: that direction depends on graph kind and must not be
rewritten as unconditional incoming traversal. Unsupported expression operations
fall back as a whole; the compiler never omits them from a partial plan. Supported
arithmetic expressions now bind their allocated output register as well as their
named variable. Per-node constants remain node maps, including across iterations.


### Topology and update semantics

Explicit `in`, `out` and `undirected` directions operate on stored endpoints, on
either graph kind. Collection without a direction and asynchronous label updates
use outgoing neighbors for directed graphs and both directions for undirected
graphs. Neighbor rows are sorted by node ID. Parallel edges contribute separate
incidences; a self-loop contributes once. `node_degree` counts outgoing incidences
on directed graphs and both endpoints on undirected graphs, counting a self-loop
once. These are the existing native step conventions.

`neighbor_mode` is synchronous: it reads one input map. `neighbor_mode_update`
is asynchronous: earlier updates are visible to later nodes in stable ID order.
Both values of its legacy `ordered` flag currently use that deterministic order;
false does not promise random traversal. `include_self` adds the node's value
in addition to any stored self-loop. `first` chooses the first modal candidate in
that ordered list; `lowest` and `highest` compare integer labels exactly, including
adjacent integers above 2^53. Incomparable modal ties reject for those two policies.
Nonfinite numeric list entries reject rather than being dropped or made null.
Numerically equal labels with different representations use their JSON spelling
as a deterministic secondary key for lowest/highest ties.

Empty-neighborhood sum/mean return zero; min/max and list mode return `None`.
The native steps can explicitly attach that value as null. Numeric
`store_node_prop` still requires numeric rows, so storing a null, text or list
result through that numeric instruction rejects; it does not silently use zero.
Register stores update variables, while explicit attachments stage graph changes.

Fused kernels retain their native **f64** arithmetic. They do not promise exact
integer arithmetic or compensated accumulation. Invalid nonfinite inputs and
nonfinite results reject before installing a result. Sum uses the existing
specialized neighbor multiplication kernel; mean/min/max compose checked
multiplication and neighbor reduction. The latter are supported semantics, with
an intermediate allocation rather than a promised fused speedup.

Pending endpoint revisions and removals feed the same topology reads in memory
and durable runs. Successful mixed programs publish once; failed computations
and cancellation publish no prefix. Retained views and effective-time recovery
keep their existing meaning.

Execution uses native map intermediates and a shared pending-read cache.
Register bindings and frame clones share immutable values internally. Mutable
node-map or column access copies the value when it has another reader; mutation
of a uniquely held value stays in place. Exact-membership numeric loads/stores
and carried values share their backing value, while subsets still project
explicitly and column outputs retain their representation. Initial registers
share one zero map; a zero-slot plan allocates no unused zero map.

Copy on write can copy an entire large map or column on its first aliased
mutation. New arithmetic results still allocate their own maps, and membership/
numeric validation still scans input rows. See the
[measured binding follow-up](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/shared-numeric-bindings-2026-11-24.md)
for the benchmark and remaining costs. Selected topology construction is still
linear in selected nodes/edges; the checked neighbor path builds sorted adjacency
per invocation. Migrated collection therefore no longer uses its separate
unordered CSR cache. The integer list-mode kernel counts signed labels directly, and selected ID
indexing uses the same integer hasher as the immutable reader. The
[matched neighbor measurements](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/checked-topology-plans-2026-11-24.md)
show native workflow medians 5–9% below the prior baseline on the measured fixture,
while checked register execution remains 36–107% slower than the narrower legacy
float path. Topology cache sharing remains in the existing performance scope;
these measurements are not a general throughput or production budget guarantee. Acceptance retains the
[durable publication cost](durable-pipelines.md).

Evidence: [native parity tests](../../tests/checked_batch_lowering.rs),
[Python regressions](../../tests/test_checked_batch_lowering.py), and
[numeric completion record](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/checked-batch-lowering-2026-11-24.md), and
[topology completion record](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/checked-topology-plans-2026-11-24.md).

## Explicit edge-register output

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import step_pipeline

with TemporaryDirectory() as folder:
    graph = Graph()
    initial = GraphBatch(effective_at=0)
    initial.add_node()
    initial.add_node()
    initial.add_edge(0, 1, weight=3)
    graph.writer().apply_batch(initial)
    store = DurableGraph.create_from_graph(Path(folder) / "edges.journal", graph)
    edge_plan = {"slot_count": 2, "carried_slots": [], "instructions": [
        {"type": "load_edge_attr", "dst": 0, "attr_name": "weight", "default": 0.0},
        {"type": "load_scalar", "dst": 1, "value": 2.0},
        {"type": "mul", "dst": 0, "lhs": 0, "rhs": 1},
        {"type": "store_edge_prop", "src": 0, "var_name": "scaled"},
    ]}
    program = step_pipeline("explicit edge registers", [
        {"id": "iter.loop", "params": {
            "body": [], "iterations": 1, "batch_plan": edge_plan}},
        {"id": "core.attach_edge_attr", "params": {
            "source": "scaled", "attr": "scaled", "effective_at": 10}},
    ], atomic=True)
    result = Pipeline([program]).run_durable(store)
    assert result.edge_attr(0, "scaled") == 6.0
    assert result.node_attr(0, "scaled") is None
    store.close()
```

## Literal and default fidelity in automatic compilation

Some register fields (`LoadScalar`, node initialization and missing-attribute
fallbacks) encode f64 values. The automatic Python loop compiler uses those
fields only for finite Python floats. Integer, boolean, null and text values
keep the ordinary native body instead of being coerced with `float(...)`.
This applies to constants in declarative map expressions too. Even a small
integer must retain its integer type; an integer outside f64's exact range must
retain its value.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph()
graph.add_nodes(2)
builder = AlgorithmBuilder("exact loop literal", use_ir=False)
answer = builder.var("answer", builder.init_nodes(0))
with builder.iterate(2):
    answer = builder.var("answer", builder.init_nodes(9007199254740993))
builder.attr.save("answer", answer)
graph.apply(builder.build(atomic=True))
assert graph.get_node_attr(0, "answer") == 9007199254740993
assert isinstance(graph.get_node_attr(0, "answer"), int)
```

Integer values imported through typed `LoadValue` bindings remain supported by
native register kernels; this is not a restriction on integer graph properties
or integer computation. Finite f64 literal paths remain compilable. Compilation
is optional: `compile_loop_to_batch_plan` returns `None` when it cannot preserve
the program, and the builder executes the ordinary native body. Some programs
may therefore run slower than the prior lossy compiled route. No speed guarantee
is established by this correction. The ordinary arithmetic type/promotion rules
remain authoritative; this change does not redefine overflow behavior.

Ordinary loops retain the named values actually written by an executed body;
compiled loops expose only explicit register stores. A zero-iteration loop
exposes initialized loop-carried bindings, but does not execute body stores.
Frontend validation observes those distinctions, including nested loops. Falling
back to ordinary execution must not make a valid returned alias appear undefined.
