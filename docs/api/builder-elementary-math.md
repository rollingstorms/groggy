# Checked elementary builder math

`builder.core.abs`, `sqrt`, `exp`, `log`, `min` and `max` now execute through
registered native steps. Unary operations share the existing checked expression
evaluator. Element-wise extrema share the exact numeric comparator and retain
the selected input value/type. Python performs lowering and variable resolution.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph()
graph.add_node()
builder = AlgorithmBuilder("elementary math")
builder.attach_as("absolute", builder.core.abs(builder.init_nodes(default=-9007199254740993)))
builder.attach_as("root", builder.core.sqrt(builder.init_nodes(default=9)))
builder.attach_as("exponential", builder.core.exp(builder.init_nodes(default=0)))
builder.attach_as("logarithm", builder.core.log(builder.init_nodes(default=16), base=4))
graph.view().apply(builder.build(atomic=True), persist=True)
assert graph.get_node_attr(0, "absolute") == 9007199254740993
assert graph.get_node_attr(0, "root") == 3.0
assert graph.get_node_attr(0, "exponential") == 1.0
assert graph.get_node_attr(0, "logarithm") == 2.0
```

Unary operations preserve scalar/node-map/edge-map kind. Integer absolute values
remain exact checked i64; abs(i64::MIN) rejects. Square root, exponential and
logarithm return checked finite f64. Invalid real domains, nonnumeric or nonfinite
values/results reject. Exponential underflow to finite zero is allowed. Logarithm
is natural by default; an explicit base must be numeric, finite, positive and
different from one. Base validation occurs before execution, even on empty maps.

Extrema accept matching maps or a scalar on either side; scalar pairs stay scalar.
They compare i64/f64 values exactly, reject nonnumeric/nonfinite inputs, and choose
the left operand on numerical ties, retaining its type. They are element-wise
operations; use explicit reductions to find a column's minimum or maximum.

```python
builder = AlgorithmBuilder("exact extrema")
values = builder.init_nodes(default=9007199254740993)
builder.attach_as("minimum", builder.core.min(values, 9007199254740992.0))
builder.attach_as("maximum", builder.core.max(values, 9007199254740992.0))
graph.view().apply(builder.build(), persist=True)
assert graph.get_node_attr(0, "maximum") == 9007199254740993
assert isinstance(graph.get_node_attr(0, "maximum"), int)
assert isinstance(graph.get_node_attr(0, "minimum"), float)
```

Map scope/key behavior follows the existing registered arithmetic steps. Empty
maps yield empty maps. Complete checked outputs replace prior step variables only
on success; unary kernels check cancellation before/during computation and before
publishing their output. Explicit property-atomic runs discard earlier staged
attachments on failure. Ordinary runs retain their separate-publication policy.

```python
head = graph.current_state_id
builder = AlgorithmBuilder("invalid square root")
builder.attach_as("prefix", builder.init_nodes(default=9))
builder.attach_as("invalid", builder.core.sqrt(builder.init_nodes(default=-1)))
try:
    graph.view().apply(builder.build(atomic=True), persist=True)
except RuntimeError:
    pass
else:
    raise AssertionError("Real square root must reject a negative input")
assert graph.current_state_id == head
assert graph.get_node_attr(0, "prefix") is None
```

Legacy/IR and optimized/unoptimized registered step pipelines are covered. This
completion does not certify alternate batch executors, all mathematical facades,
all numeric fusion/folding domains or the broader typed-effects contract in
AR7.8/30.1. See also [checked power](builder-power.md).


## Tiny divisors

Registered builder division rejects exact positive or negative zero. A finite
nonzero divisor remains valid even below machine epsilon, including subnormals.
For example, equal tiny values divide to one:

```python
builder = AlgorithmBuilder("tiny division")
values = builder.init_nodes(default=1e-300)
builder.attach_as("ratio", values / 1e-300)
graph.view().apply(builder.build(atomic=True), persist=True)
assert graph.get_node_attr(0, "ratio") == 1.0
```

## Scalar arithmetic and optimization

Binary `core.add`, `sub`, `mul` and `div` now also accept two scalar operands,
using the same Rust kernels as mapped arithmetic. A scalar result stays scalar;
broadcast it explicitly when a node or edge column is needed. Ordinary steps,
register plans and memory/durable builder execution share that boundary.

```python
builder = AlgorithmBuilder("scalar arithmetic")
scalar = builder.core.add(builder.constant(9007199254740993), builder.constant(2))
column = builder.core.broadcast_scalar(scalar, builder.init_nodes(0))
builder.attach_as("scalar_answer", column)
graph.view().apply(builder.build(optimize=False), persist=True)
assert graph.get_node_attr(0, "scalar_answer") == 9007199254740995
assert isinstance(graph.get_node_attr(0, "scalar_answer"), int)
```

Optimization settings no longer decide whether scalar arithmetic is executable.
The `constant_fold` pass name remains accepted but leaves evaluation to Rust;
Python operators cannot preserve all native type, overflow and error rules.
This removes host arithmetic from this pass rather than adding another evaluator.
A future folding implementation must share the native kernels.

The existing mapped arithmetic policy is preserved: i64 add/sub/mul remain exact
while representable and promote overflowing integer results to f64; division
returns f64 and rejects zero divisors. Text plus text concatenates; booleans,
nulls and incompatible logical values do not become Python numeric operands.
These operators retain their existing floating-point policy; the finite-domain
checks of sqrt/exp/log/extrema above are separate. Failed evaluation leaves the
prior step output intact; atomic outer runs publish no earlier staged changes.
Tests cover optimizer settings, IR/legacy builders, scalar result types, register
plans, immutable prior views, durable recovery and unchanged journals on rejection.

## Stage identity and optional labels

IR builders allocate stage IDs independently of the stage's position. A surviving
stage keeps its ID when the plan is rebuilt or lowered; removing another stage
or appending a new one does not reuse its ID. IDs are local to the plan, not
content hashes or identities shared by independently constructed plans.

Readable labels are optional. `label_stage(value, name)` labels the producing
IR stage and returns the same handle. Labels may repeat and do not rename a
variable, property or named runtime output. Pure-operation reuse ignores labels;
optimization can remove stages, while surviving stages retain their IDs. A
compiled loop body uses the same stage identity on each iteration: this is not
an invocation/event identifier.

```python
from groggy import Graph
from groggy.builder import AlgorithmBuilder

graph = Graph()
graph.add_node()
builder = AlgorithmBuilder("labelled values")
values = builder.init_nodes(default=7)
result = builder.label_stage(values + 3, "distances")
stage_id = builder.ir_graph.get_defining_node(result.name).id
builder.attach_as("answer", result)
algorithm = builder.build()
assert builder.ir_graph.get_node(stage_id).metadata["stage_label"] == "distances"
graph.view().apply(algorithm, persist=True)
assert graph.get_node_attr(0, "answer") == 10
```

`ir_graph.to_json()` reports stage IDs and metadata. Lowered IR rows carry
`stage_id` and optional `stage_label` for inspection. Existing native kernels
continue to own runtime value types and execution. Legacy-only builders
(`use_ir=False`) do not expose IR labels. Opaque/custom frontend operations,
expanded instruction-level provenance and persistent cache policy remain separate
work; these IDs introduce no cache or automatic history records.

Identity allocation retains a set of issued IDs for the plan's lifetime, using
space proportional to allocated stages. Cloning the IR copies node payloads and
allocator history, so editing a cloned node does not mutate the original plan.

## Numeric mask union

`left | right` delegates to the registered native element-wise maximum, completing
union for numeric 0/1 masks produced by comparisons. `&` remains multiplication,
and `~` compares with zero. Use parentheses around comparisons:

```python
builder = AlgorithmBuilder("mask union")
ids = builder.init_nodes(unique=True)
mask = (ids == 0) | (ids == 2)
builder.attach_as("selected", mask)
graph.view().apply(builder.build(atomic=True), persist=True)
assert graph.get_node_attr(0, "selected") == 1
```

Both operands must be handles owned by the same builder. This is numeric mask
algebra: it does not implement integer bitwise OR or convert arbitrary values to
booleans. Non-binary numeric operands retain maximum's documented behavior;
nonnumeric/nonfinite values and incompatible node/edge maps retain its native
errors. Scalar handles retain scalar identity; broadcast explicitly for columns.
Selected node/edge maps retain their actual entity IDs and scope. Execution,
publication and recovery use the existing native kernels.

Numeric mask union currently rejects inside message-pass blocks before recording
a stage; compute it outside the block.
