# Trait-Backed Delegation Architecture

## Overview

Groggy exposes named operations such as `connected_components()` on Python
graph objects. Related types can offer methods with the same name while using
the same Rust implementation. The job of the adapter is to pass the correct
graph or selection to that implementation, then wrap its result.

## Architecture Principles

### 1. Explicit Over Magic

Topology, analysis and conversion operations have named Python entry points.
Data-driven lookup is different: the user chooses a property name when writing
`graph.nodes["age"]`. That lookup does not need a named method for every
possible column.

### 2. Shared Rust Traits

Rust traits organize operations across graph types. For example,
`SubgraphOperations` describes capabilities including connected components;
the `Graph` binding uses a full-graph scope, while a selection restricts the
input. Shared implementation does not make the inputs interchangeable: the
scope still determines the topology and property values an operation sees.

### 3. Lightweight Adapters

For a concrete path through the code, search for `connected_components` in
`python-groggy/src/ffi/api/graph.rs` and
`src/traits/subgraph_operations.rs`. The binding chooses a full view, calls
native code, translates an error if needed, and wraps the component collection
with its captured read source. Other adapters may prepare inputs or release the
GIL for supported detached work. Do not assume that every method uses one
adapter or that every callback releases the GIL.

## Performance Impact

Delegation is a way to reuse behavior while retaining explicit entry points.
It is not a speed guarantee. The cost of preparing a scope, crossing the FFI
boundary or building a result varies by operation. See the
[benchmark index](../benchmarks/index.md) for measured cases.

## Developer Guidance

### Adding New Methods

1. Identify the native operation and the allowed source states before adding a
   Python entry point.
2. Keep checks that define graph behavior in Rust; use the binding to translate
   arguments, errors, lifetimes and outputs.
3. Verify affected Python entry points and check the naming and type information
   readers discover in the shipped stubs. Follow the
   [documentation maintenance guide](../contributing/documentation.md) when
   updating the generated reference.

## Related Documentation

- [Architecture Deep Dive](architecture.md)
- [Object relationships and transformations](connected-views.md)
- [Views and ownership](views-and-ownership.md)
