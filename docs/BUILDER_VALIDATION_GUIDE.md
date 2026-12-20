# Pipeline Builder Validation Guide

Use this guide if you're composing native Rust steps or maintaining their
schemas. To build and run a plan from Python, start with the
[Builder Quick Start](builder/QUICKSTART.md).

## Quick Start

Validation answers a narrow question: does this step list match the schemas
you supplied? Execution still checks the actual graph, values, and allowed
effects. A valid schema report does not make a plan safe to run against an old
capture or permit an unsupported durable operation.

## Basic Validation

### Validate a Pipeline

Register the schema, then pass a list of `StepSpec` values to a
`PipelineValidator`. This example deliberately omits a required parameter:

```rust
use groggy::algorithms::steps::{
    ParameterSchemaBuilder, ParameterType, PipelineValidator, SchemaRegistry,
    StepSchemaBuilder, StepSpec,
};
use groggy::algorithms::AlgorithmParams;

fn main() {
    let mut registry = SchemaRegistry::new();
    registry.register(
        StepSchemaBuilder::new("test.step")
            .param(
                ParameterSchemaBuilder::new("value", ParameterType::Int)
                    .required()
                    .build(),
            )
            .build(),
    );

    let step = StepSpec {
        id: "test.step".to_string(),
        params: AlgorithmParams::new(),
        inputs: vec![],
        outputs: vec![],
    };
    let report = PipelineValidator::new(&registry).validate(&[step]);

    assert!(!report.is_valid());
    let message = report.format();
    assert!(message.contains("test.step"));
    assert!(message.contains("value"));
}
```

### Understanding Validation Reports

Print `report.format()` for diagnostics, or inspect `report.errors` for
structured categories. An unknown step, a missing parameter, an undefined
input variable, and a value outside a registered constraint call for different
fixes. Start with the earliest error before changing later steps.

## Defining Step Schemas

Declare the accepted parameters separately from input and output variables.
For instance, a parameter can select the normalization method; an input
variable refers to the data being normalized. Express requirements and known
constraints in the schema instead of relying on a comment to explain them.

## Using the Step Composer

`StepComposer` helps build a list of native step specifications. Here each
output name becomes the next operation's input name.

```rust
use groggy::algorithms::steps::StepComposer;
use groggy::algorithms::AlgorithmParamValue;

fn main() {
    let mut composer = StepComposer::new();
    composer.init_nodes("values", AlgorithmParamValue::Float(1.0));
    composer.node_degree("degrees");
    composer.add("values", "degrees", "result");
    composer.normalize("result", "normalized", "sum");
    composer.attach_node_attr("normalized", "output");

    let steps = composer.build();
    assert_eq!(steps.len(), 5);
    assert_eq!(steps[3].id, "core.normalize_values");
    assert_eq!(steps[4].id, "core.attach_node_attr");
}
```

Building the list does not execute it. The identifiers and methods here are
from the native composer; don't assume a Python helper of the same name lowers
to the same step.

## Using Templates

A template provides a reusable step pattern, not a blanket compatibility
guarantee. Validate the instantiated list against the schemas you intend to
use and choose an execution route that supports its concrete operations.

## Common Validation Errors

| What the report points to | First thing to check |
| --- | --- |
| Unknown step | Is the intended step ID registered in this registry? |
| Missing required parameter | Did the composer use the parameter name from the schema? |
| Undefined variable | Did an earlier step produce the named input in this scope? |
| Type or constraint mismatch | Does the actual parameter value match its declared domain? |

## Best Practices

- Use meaningful variable names at step boundaries so diagnostics are useful.
- Treat the validation report and execution result as separate checks.
- For plans that must not partially write, use the documented
  [atomic route](api/atomic-pipelines.md) and test a failure case.
- Confirm the [durable subset](api/durable-pipelines.md) separately when
  results need to survive reopening a store.

## Next Steps

The Rust examples follow the repository's
[integration tests](https://github.com/rollingstorms/groggy/blob/4663d6eee5697efc9c635bb523f4fa37bf5717b6/tests/builder_validation_integration.rs).
From a Rust checkout, run `cargo test --test builder_validation_integration`.
For plan execution details, see the [execution reference](api/topics/execution.md).
