//! Scalar and mapped arithmetic use the same native kernels in steps/registers.
use groggy::{
    algorithms::{
        execution::{BatchExecutor, BatchPlan},
        steps::{
            ensure_core_steps_registered, global_step_registry, StepScope, StepSpec, StepVariables,
        },
        AlgorithmParamValue as V, AlgorithmParams, Context,
    },
    subgraphs::Subgraph,
    Graph,
};
use serde_json::json;

fn evaluate(operation: &str, left: V, right: V, batch: bool) -> anyhow::Result<V> {
    let mut graph = Graph::new();
    graph.add_node().unwrap();
    let owner = graph.into_shared();
    let view = owner.borrow().read_view().unwrap();
    let selected = Subgraph::from_frozen_view(owner, view, "scalar".into());
    let mut variables = StepVariables::default();
    variables.set_scalar("a", left);
    variables.set_scalar("b", right);
    variables.set_scalar("out", V::Int(42));
    let result = if batch {
        let plan: BatchPlan = serde_json::from_value(json!({
            "slot_count":3, "carried_slots":[], "instructions":[
                {"type":"load_value", "dst":0, "var_name":"a"},
                {"type":"load_value", "dst":1, "var_name":"b"},
                {"type":operation, "dst":2, "lhs":0, "rhs":1},
                {"type":"store_value", "src":2, "var_name":"out"}
            ]
        }))
        .unwrap();
        BatchExecutor::new(1).execute(&plan, 1, &mut StepScope::new(&selected, &mut variables))
    } else {
        ensure_core_steps_registered();
        let mut params = AlgorithmParams::new();
        params.set_text("left", "a");
        params.set_text("right", "b");
        params.set_text("target", "out");
        let step = global_step_registry()
            .instantiate(&StepSpec {
                id: format!("core.{operation}"),
                params,
                inputs: vec![],
                outputs: vec![],
            })
            .unwrap();
        step.apply(
            &mut Context::new(),
            &mut StepScope::new(&selected, &mut variables),
        )
    };
    if let Err(error) = result {
        assert_eq!(variables.scalar("out").unwrap(), &V::Int(42));
        return Err(error);
    }
    Ok(variables.scalar("out").unwrap().clone())
}

#[test]
fn scalar_steps_and_registers_preserve_native_values_and_overflow_policy() {
    for batch in [false, true] {
        for (op, left, right, expected) in [
            (
                "add",
                V::Int(9_007_199_254_740_993),
                V::Int(2),
                V::Int(9_007_199_254_740_995),
            ),
            (
                "sub",
                V::Int(9_007_199_254_740_993),
                V::Int(2),
                V::Int(9_007_199_254_740_991),
            ),
            (
                "mul",
                V::Int(9_007_199_254_740_993),
                V::Int(2),
                V::Int(18_014_398_509_481_986),
            ),
            ("div", V::Int(7), V::Int(2), V::Float(3.5)),
            (
                "add",
                V::Int(i64::MAX),
                V::Int(1),
                V::Float(9_223_372_036_854_775_808.),
            ),
            ("mul", V::Float(0.5), V::Int(3), V::Float(1.5)),
            (
                "add",
                V::Text("first".into()),
                V::Text("second".into()),
                V::Text("firstsecond".into()),
            ),
        ] {
            assert_eq!(evaluate(op, left, right, batch).unwrap(), expected);
        }
    }
}

#[test]
fn scalar_errors_preserve_existing_outputs_in_steps_and_registers() {
    for batch in [false, true] {
        for (op, left, right) in [
            ("div", V::Int(1), V::Int(0)),
            ("add", V::Bool(true), V::Bool(true)),
            ("mul", V::Text("a".into()), V::Int(2)),
            ("sub", V::Json(json!(null)), V::Int(1)),
        ] {
            assert!(evaluate(op, left, right, batch).is_err());
        }
    }
}
