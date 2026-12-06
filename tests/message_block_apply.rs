//! Explicit block results preserve imported values and legacy raw-body compatibility.
use groggy::{
    algorithms::{
        steps::{BlockOptions, ExecutionBlockStep, ExecutionMode, Step, StepScope, StepVariables},
        AlgorithmParamValue as V, Context,
    },
    ownership::OwnerCell,
    subgraphs::Subgraph,
    Graph,
};
use serde_json::{json, Value};
use std::{collections::HashSet, sync::Arc};
fn selected() -> Subgraph {
    let mut graph = Graph::new();
    graph.add_nodes(2).unwrap();
    Subgraph::new(
        Arc::new(OwnerCell::new(graph)),
        HashSet::from([0, 1]),
        HashSet::new(),
        "apply".into(),
    )
}
fn apply(output: Option<&str>) -> Value {
    json!({"id":"apply","domain":"core","op_type":"apply","inputs":["import"],"output":output})
}
#[test]
fn apply_imports_typed_values_and_retains_explicit_result_before_later_computation() {
    let selection = selected();
    for output in [None, Some("chosen")] {
        for value in [
            V::Int(9_007_199_254_740_993),
            V::Float(1.0000000000000002),
            V::Bool(true),
            V::None,
            V::Text("value".into()),
        ] {
            let mut vars = StepVariables::default();
            vars.set_node_map("target", [(0, V::Int(0)), (1, V::Int(0))].into());
            vars.set_node_map("import", [(0, value.clone()), (1, value.clone())].into());
            let block = ExecutionBlockStep::new(
                ExecutionMode::MessagePass,
                "target".into(),
                BlockOptions::default(),
                json!({"nodes":[apply(output),{"id":"extra","domain":"core","op_type":"constant","inputs":[],"output":"import","metadata":{"value":99}}]}),
            );
            assert!(block.supports_atomic_properties());
            block
                .apply(
                    &mut Context::new(),
                    &mut StepScope::new(&selection, &mut vars),
                )
                .unwrap();
            assert_eq!(
                vars.node_map("target").unwrap(),
                &[(0, value.clone()), (1, value)].into()
            );
        }
    }
}
#[test]
fn invalid_apply_arity_rejects_before_changing_prior_target() {
    let selection = selected();
    for inputs in [vec![], vec!["import", "extra"]] {
        let mut vars = StepVariables::default();
        vars.set_node_map("target", [(0, V::Int(7))].into());
        let block = ExecutionBlockStep::new(
            ExecutionMode::MessagePass,
            "target".into(),
            BlockOptions::default(),
            json!({"nodes":[{"id":"bad","domain":"core","op_type":"apply","inputs":inputs}]}),
        );
        assert!(!block.supports_atomic_properties());
        assert!(block
            .apply(
                &mut Context::new(),
                &mut StepScope::new(&selection, &mut vars)
            )
            .is_err());
        assert_eq!(vars.node_map("target").unwrap(), &[(0, V::Int(7))].into());
    }
}
