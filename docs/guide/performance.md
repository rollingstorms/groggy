# Measuring and improving performance

Start with the cost your application actually pays. A query can involve capture,
computation, result materialization and publication. A durable write also pays
journal and synchronization costs. Time these separately before choosing an
optimization.

## Benchmarking

Measure a repeatable operation with a known result. This example separates
fresh capture and projection from repeated projection on one capture. A timed
call checks the same row count either way.

```python
from statistics import median
from timeit import repeat
from groggy import Graph

g = Graph()
g.add_nodes([{"score": float(i)} for i in range(1_000)])
held = g.read_view()

def fresh_table():
    return g.read_view().table()

def held_table():
    return held.table()

assert fresh_table().nodes.nrows() == held_table().nodes.nrows() == 1_000

for name, operation in (("fresh", fresh_table), ("held", held_table)):
    samples = repeat(operation, repeat=5, number=20)
    print(name, median(samples) / 20, "seconds per call")
```

The difference is only for this workload and capture mode. It is not a release
performance requirement. Record runtime version, hardware, graph density and
property payload, history depth, output size, and whether writes, validation or
disk sync were included. For memory, distinguish Python allocations, native
allocation peaks and whole-process RSS; `tracemalloc` alone does not describe
Rust allocations or process memory.

## Optimization Patterns

### Batch work at the right boundary

Prefer supported bulk writes over a loop of scalar writes when the logical
update can be accepted as one batch. That reduces repeated calls and
publication work, but also changes acceptance granularity. Keep separate writes
when they represent separate events. See [checked publishing writes](../api/publishing-writes.md)
and the [Builder DSL](builder.md) for supported native loop plans. Native register
plans are not machine-code JIT.

### Capture once and reuse

Capture once when several queries should see the same state. Keeping a
selection alive can keep its source state alive, including data outside the
visible rows. Do not retain a capture indefinitely unless later reads need it.
See [current read sharing](../api/current-read-sharing.md) and
[table export costs](../api/legacy-table-exports.md#costs).

### Delay conversion until the result is small

Filter or project before exporting wide tables or sending data to pandas or
NumPy. Materialize an independent graph when you need a separate owner, not as
a generic speed trick. An export can allocate owned buffers even if its source
state is shared.

### Choose sparse or dense deliberately

Use a sparse adjacency export when downstream operations can keep it sparse.
Some operations still materialize dense results or reject unsupported sparse
domains. Inspect the [sparse operation contract](../api/matrix-sparse-operations.md)
before making assumptions about memory.

## Scaling Strategies

There is no node-count threshold that predicts whether a workload fits. Edges,
payloads, retained state, intermediate buffers and output format matter.
For example, a small retained selection may still keep a large capture alive;
a sparse graph can still produce a dense matrix. Start with representative
data, increase one dimension at a time, and report where measurements stop.
Parallelism is operation-specific, not a guarantee for all graphs or kernels.

## See Also

- [Maintained benchmarks](../benchmarks/index.md) for workloads, correctness checks and measurement boundaries.
- [Persistence](../api/topics/storage.md) for the separate archive and journal paths.
- [Interoperability](integration.md) for conversion boundaries.
