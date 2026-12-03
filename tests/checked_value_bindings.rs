//! Generic register bindings preserve the same immutable values as ordinary aliases.
use groggy::{
    algorithms::{
        execution::{BatchExecutor, BatchPlan},
        steps::{NodeColumn, StepScope, StepValue, StepVariables},
        AlgorithmParamValue as V,
    },
    subgraphs::Subgraph,
    Graph,
};
use serde_json::json;

fn plan(name: &str) -> BatchPlan {
    serde_json::from_value(json!({
        "slot_count": 1, "carried_slots": [], "instructions": [
            {"type":"load_value", "dst":0, "var_name":name},
            {"type":"store_value", "src":0, "var_name":"copy"}
        ]
    }))
    .unwrap()
}

#[test]
fn bindings_preserve_scalar_column_edge_and_opaque_domains_without_coercion() {
    let mut graph = Graph::new();
    graph.add_node().unwrap();
    graph.add_node().unwrap();
    let owner = graph.into_shared();
    let view = owner.borrow().read_view().unwrap();
    let selected = Subgraph::from_frozen_view(owner, view.clone(), "direct".into());
    let big = 9_007_199_254_740_993;
    for (value, projectable) in [
        (StepValue::Scalar(V::Int(big)), true),
        (
            StepValue::NodeColumn(NodeColumn::new(
                vec![0, 1],
                vec![V::Int(big), V::Int(big + 2)],
            )),
            true,
        ),
        (StepValue::EdgeMap([(7, V::Int(big))].into()), false),
        (StepValue::GraphView(view.clone()), false),
    ] {
        let mut variables = StepVariables::default();
        variables.set_value("input", value);
        let mut executor = BatchExecutor::new(2);
        executor
            .execute(
                &plan("input"),
                1,
                &mut StepScope::new(&selected, &mut variables),
            )
            .unwrap();
        match variables.value("copy").unwrap() {
            StepValue::Scalar(value) => assert_eq!(value, &V::Int(big)),
            StepValue::NodeColumn(column) => assert_eq!(column.get(1), Some(&V::Int(big + 2))),
            StepValue::EdgeMap(map) => assert_eq!(map[&7], V::Int(big)),
            StepValue::GraphView(copy) => assert_eq!(copy.node_count(), 2),
            _ => panic!("binding changed the value's domain"),
        }
        if projectable {
            assert_eq!(executor.try_get_slot_pointers().unwrap().len(), 1);
        } else {
            assert!(executor.try_get_slot_pointers().is_err());
            assert!(executor.get_slot_pointers().is_empty());
        }
        // Rebinding the input never changes the exported immutable value.
        variables.set_scalar("input", V::Float(0.));
        assert!(!matches!(
            variables.value("copy"),
            Some(StepValue::Scalar(V::Float(0.)))
        ));
    }
}

#[test]
fn binding_slots_validate_before_execution_and_zero_iterations_do_not_bind() {
    for instruction in [
        json!({"type":"load_value", "dst":1, "var_name":"input"}),
        json!({"type":"store_value", "src":1, "var_name":"copy"}),
    ] {
        let invalid: BatchPlan = serde_json::from_value(json!({
            "slot_count":1, "carried_slots":[], "instructions":[instruction]
        }))
        .unwrap();
        assert!(invalid.validate().is_err());
    }
    let mut graph = Graph::new();
    graph.add_node().unwrap();
    let owner = graph.into_shared();
    let view = owner.borrow().read_view().unwrap();
    let selected = Subgraph::from_frozen_view(owner, view, "zero".into());
    let mut variables = StepVariables::default();
    let mut executor = BatchExecutor::new(1);
    executor
        .execute(
            &plan("missing"),
            0,
            &mut StepScope::new(&selected, &mut variables),
        )
        .unwrap();
    assert!(!variables.contains("copy"));
    assert!(executor
        .execute(
            &plan("missing"),
            1,
            &mut StepScope::new(&selected, &mut variables)
        )
        .is_err());
    assert!(!variables.contains("copy"));
}
