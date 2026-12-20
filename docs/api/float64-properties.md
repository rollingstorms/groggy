# f64 property representation

Native properties have distinct `AttrValue::Float64(f64)` and `Float64Vec(Vec<f64>)` variants. The
existing `Float(f32)`, `FloatVec(Vec<f32>)` and compressed f32 variants retain
their types. New variants are appended to the public enum, retaining old variant
indices. Width changes remain visible as typed property changes.

```python
import groggy as gr

precise = 1 + 2**-40
graph = gr.Graph()
node = graph.add_node(
    scalar=gr.AttrValue.float64(precise),
    embedding=gr.AttrValue.float64_vec([precise, 1e300]),
)
assert graph.get_node_attr(node, "scalar") == precise
assert graph.get_node_attr(node, "embedding") == [precise, 1e300]
```

The explicit Python constructors retain the original f64 values. Historical
snapshots report `float64`/`float64_vec` type names. The legacy `float_vec`
constructor continues to request f32 explicitly. Ordinary Python floats and
numeric float collections now infer f64; explicitly typed NumPy float32 inputs
retain f32. See [default migration](float64-defaults.md) for compatibility rules.

## Lossless value lifecycle

Tagged export and checked journal codecs store f64 scalar/vector bit patterns as
u64 payloads, preserving precision, finite range, signed zero, infinities and NaN
payloads through the tested round trips. Existing f32 tags/payloads and legacy
unversioned decoding are unchanged; previously lost precision cannot be restored.
The versioned export/journal envelopes remain unchanged; old readers that do not
know the new value tags reject them. No silent downgrade is provided.

Property identity groups signed zeros and NaN encodings within each floating
width, matching existing f32 identity rules. f32/f64 tags remain distinct;
f64 vectors are not compressed by the f32-only optimization path. Explicit
Float64-to-Float32 numeric conversion rejects finite range overflow; requesting
the narrower type can still round precision. Existing typed f32 getters remain
f32-only. `as_f64` widens either scalar floating width; `as_float64_vec` borrows
an explicitly stored f64 vector.

Schema families `float`/`float_vec` accept both widths. Explicit `float32`,
`float64`, `float32_vec`, `float64_vec` constraints select storage width. Shared
numeric input inference, checked graph-matrix conversion, native query numeric
comparison, captured weights/heuristics and PageRank personalization recognize
f64. Algorithm parameters preserve their f64 values when converted to properties.

## Default migration completed

Supported numeric consumers, checked outputs, schemas, history and codecs now
accept f64. The Python default migration and compatibility evidence complete
07.3a; native temporal types and other roadmap parents remain separate work.

The scalar payload is 8 bytes versus 4 for f32; raw f64 vector payload is twice
as wide. This does not imply the whole graph's memory doubles. No universal
throughput/memory SLA is claimed; capture timings are in the benchmark receipt.

## Native integer conversion bounds

`AttrValue::to_numeric_type(Int32/Int64)` rounds floating input halfway away from
zero, then rejects nonfinite values and rounded values outside the target signed
range. Both f32 and f64 input use the same checked range rule. A finite f32 can
exceed the i64 range; finiteness alone is not sufficient. The positive 2^31/2^63
endpoints reject, while the negative lower endpoints remain valid. Overflow does
not silently saturate to the nearest integer endpoint.

## 0.6.0 numeric property scope

The accepted numeric property types are signed i64 integers (with compact i32
storage where applicable) and f32/f64 floating scalars and supported vectors.
Ordinary Python floating inputs default to f64; explicit f32 remains supported.
Additional unsigned/other numeric property widths are deferred to a future release.
This property contract does not redefine numerical matrix dtype or broadcasting
support. See the [property-type exit](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/property-types-exit-2026-12-08.md).
