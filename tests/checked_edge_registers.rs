//! Edge registers retain their own sparse IDs and never become node-shaped buffers.
use groggy::{
    algorithms::{
        execution::{BatchExecutor, BatchPlan},
        global_registry,
        steps::{StepScope, StepVariables},
        Context, Pipeline, PipelineBuilder,
    },
    subgraphs::Subgraph,
    AttrValue as V, BatchEdgeRef as E, BatchNodeRef as N, DurableGraph, Graph, GraphBatch,
};
use serde_json::{json, Value};
use std::fs;
fn pipeline(steps: Value) -> Pipeline {
    PipelineBuilder::new()
        .with_algorithm("builder.step_pipeline", |p| {
            p.set_text("steps", json!({"atomic":true,"steps":steps}).to_string())
        })
        .build(global_registry())
        .unwrap()
}
fn register_loop(instructions: Value, iterations: usize) -> Value {
    json!({"id":"iter.loop","params":{"body":[],"iterations":iterations,"batch_plan":{"instructions":instructions,"slot_count":4,"carried_slots":[]}}})
}
fn fixture(directed: bool) -> Graph {
    let mut graph = if directed {
        Graph::new_directed()
    } else {
        Graph::new()
    };
    graph
        .apply_batch(
            GraphBatch {
                add_nodes: 6,
                add_edges: vec![
                    (N::Added(0), N::Added(2)),
                    (N::Added(0), N::Added(2)),
                    (N::Added(2), N::Added(2)),
                    (N::Added(2), N::Added(4)),
                ],
                edge_attrs: [(
                    "weight".into(),
                    vec![
                        (E::Added(0), V::Int(2)),
                        (E::Added(1), V::Int(99)),
                        (E::Added(2), V::Int(4)),
                        (E::Added(3), V::Int(8)),
                    ],
                )]
                .into(),
                effective_at: Some(0),
                ..Default::default()
            },
            0,
            "fixture".into(),
            "test".into(),
        )
        .unwrap();
    graph
        .apply_batch(
            GraphBatch {
                remove_edges: vec![E::Existing(1)],
                remove_nodes: vec![N::Existing(1)],
                effective_at: Some(0),
                ..Default::default()
            },
            graph.current_state_id(),
            "sparse".into(),
            "test".into(),
        )
        .unwrap();
    graph
}
#[test]
fn edge_loads_and_exports_keep_pending_sparse_ids_on_workers_memory_and_reopen() {
    for directed in [false, true] {
        for from_variable in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("edges.journal");
            let graph = fixture(directed);
            let mut store = DurableGraph::create_from_graph(&path, &graph, None).unwrap();
            let selected = store
                .read_view()
                .unwrap()
                .select_nodes(&[0, 2, 4, 5])
                .unwrap();
            let p = pipeline(json!([
                {"id":"graph.add_nodes","params":{"count":1,"output":"new","effective_at":10}},
                {"id":"graph.add_edges","params":{"edges":[[4,{"added":0}]],"attributes":{"weight":16},"output":"new_edges","effective_at":10}},
                {"id":"graph.set_edge_endpoints","params":{"revisions":[[0,4,2]],"effective_at":10}},
                {"id":"core.load_edge_attr","params":{"attr":"weight","default":0,"target":"source"}},
                register_loop(json!([
                    if from_variable {json!({"type":"load_edge_prop","dst":0,"var_name":"source"})} else {json!({"type":"load_edge_attr","dst":0,"attr_name":"weight","default":0.})},
                    {"type":"load_scalar","dst":1,"value":3.},
                    {"type":"mul","dst":0,"lhs":0,"rhs":1},
                    {"type":"store_edge_prop","src":0,"var_name":"answer"},
                    {"type":"reduce_scalar","dst":2,"src":0,"operation":"sum"},
                    {"type":"store_node_prop","src":2,"var_name":"total"}
                ]),2),
                {"id":"core.attach_edge_attr","params":{"source":"answer","attr":"scaled","effective_at":20}},
                {"id":"core.attach_node_attr","params":{"source":"total","attr":"total","effective_at":20}}
            ]));
            let mut ctx = Context::new();
            let plan = p.prepare_durable(&store, &selected).unwrap();
            let prepared =
                std::thread::scope(|s| s.spawn(|| plan.execute(&mut ctx)).join().unwrap().unwrap());
            let accepted = prepared.accept(&mut store).unwrap();
            assert_eq!(accepted.node_ids(), vec![0, 2, 4, 5, 6]);
            assert_eq!(accepted.edge_ids(), vec![0, 2, 3, 4]);
            for (edge, value) in [(0, 6.), (2, 12.), (3, 24.), (4, 48.)] {
                assert_eq!(
                    accepted.edge_attr(edge, &"scaled".into()).unwrap(),
                    Some(V::Float64(value))
                );
            }
            for node in accepted.node_ids() {
                assert_eq!(
                    accepted.node_attr(node, &"total".into()).unwrap(),
                    Some(V::Float64(90.))
                );
            }
            assert_eq!(accepted.edge_endpoints(0).unwrap(), (4, 2));
            let owner = graph.into_shared();
            let view = owner
                .borrow()
                .read_view()
                .unwrap()
                .select_nodes(&[0, 2, 4, 5])
                .unwrap();
            p.run(
                &mut Context::new(),
                Subgraph::from_frozen_view(owner.clone(), view, "memory".into()),
            )
            .unwrap();
            for edge in accepted.edge_ids() {
                assert_eq!(
                    owner
                        .borrow()
                        .get_edge_attr(edge, &"scaled".into())
                        .unwrap(),
                    accepted.edge_attr(edge, &"scaled".into()).unwrap()
                );
            }
            drop(store);
            let reopened = DurableGraph::open(&path).unwrap();
            assert_eq!(
                reopened
                    .read_view_at(19, None)
                    .unwrap()
                    .edge_attr(4, &"scaled".into())
                    .unwrap(),
                None
            );
            assert_eq!(
                reopened
                    .read_view_at(20, None)
                    .unwrap()
                    .edge_attr(4, &"scaled".into())
                    .unwrap(),
                Some(V::Float64(48.))
            );
        }
    }
}
#[test]
fn direct_executor_retains_edge_outputs_and_refuses_node_shaped_pointer_projection() {
    let graph = fixture(false);
    let owner = graph.into_shared();
    let view = owner.borrow().read_view().unwrap();
    let selected = Subgraph::from_frozen_view(owner, view, "direct".into());
    let plan: BatchPlan =
        serde_json::from_value(json!({"slot_count":2,"carried_slots":[],"instructions":[
            {"type":"load_edge_attr","dst":0,"attr_name":"weight","default":0.},
            {"type":"store_edge_prop","src":0,"var_name":"copy"},
            {"type":"load_scalar","dst":1,"value":11.},
            {"type":"store_edge_prop","src":1,"var_name":"constant"}
        ]}))
        .unwrap();
    let mut executor = BatchExecutor::new(5);
    let mut variables = StepVariables::default();
    executor
        .execute(&plan, 1, &mut StepScope::new(&selected, &mut variables))
        .unwrap();
    assert_eq!(
        variables.edge_map("copy").unwrap()[&3],
        groggy::algorithms::AlgorithmParamValue::Int(8)
    );
    assert_eq!(variables.edge_map("constant").unwrap().len(), 3);
    assert!(executor
        .try_get_slot_pointers()
        .unwrap_err()
        .to_string()
        .contains("Edge registers"));
    assert!(executor.get_slot_pointers().is_empty());
    assert!(executor.try_get_slot_pointers().is_err());
    assert!(!variables.contains("weight")); // No historical ambient-variable side effect.
    executor.allocate_slots_for_jit(2).unwrap();
    assert_eq!(executor.try_get_slot_pointers().unwrap().len(), 2);
}
#[test]
fn node_edge_domain_confusion_and_late_errors_preserve_journal_ids_and_outputs() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rejected.journal");
    let mut store = DurableGraph::create_from_graph(&path, &fixture(true), None).unwrap();
    let selected = store.read_view().unwrap();
    for instructions in [
        json!([{"type":"load_edge_attr","dst":0,"attr_name":"weight","default":0.},{"type":"store_node_prop","src":0,"var_name":"wrong"}]),
        json!([{"type":"init_nodes","dst":0,"value":1.},{"type":"store_edge_prop","src":0,"var_name":"wrong"}]),
        json!([{"type":"load_node_prop","dst":0,"var_name":"edges"}]),
        json!([{"type":"load_edge_prop","dst":0,"var_name":"nodes"}]),
        json!([{"type":"load_edge_attr","dst":0,"attr_name":"weight","default":0.},{"type":"load_scalar","dst":1,"value":0.},{"type":"div","dst":2,"lhs":0,"rhs":1}]),
    ] {
        let p = pipeline(json!([
            {"id":"graph.add_nodes","params":{"count":1,"output":"new"}},
            {"id":"core.init_nodes","params":{"target":"nodes","value":1}},
            {"id":"core.load_edge_attr","params":{"target":"edges","attr":"weight","default":0}},
            register_loop(instructions,1)
        ]));
        let bytes = fs::read(&path).unwrap();
        assert!(p
            .run_durable(&mut Context::new(), &mut store, &selected)
            .is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(store.graph().unwrap().pool().statistics().node_count, 6);
    }
}

#[test]
fn node_pointer_compatibility_retains_values_and_explicit_projection_rejects_booleans() {
    let mut graph = fixture(false);
    graph
        .set_node_attr(0, "flag".into(), V::Bool(true))
        .unwrap();
    let owner = graph.into_shared();
    let view = owner.borrow().read_view().unwrap();
    let selected = Subgraph::from_frozen_view(owner, view, "pointers".into());
    let mut executor = BatchExecutor::new(5);
    let mut variables = StepVariables::default();
    let plan: BatchPlan =
        serde_json::from_value(json!({"slot_count":3,"carried_slots":[],"instructions":[
            {"type":"init_nodes","dst":0,"value":1.25},
            {"type":"load_scalar","dst":1,"value":0.5},
            {"type":"add","dst":2,"lhs":0,"rhs":1}
        ]}))
        .unwrap();
    executor
        .execute(&plan, 1, &mut StepScope::new(&selected, &mut variables))
        .unwrap();
    let pointers = executor.try_get_slot_pointers().unwrap();
    assert_eq!(pointers.len(), 3);
    for (pointer, expected) in pointers.into_iter().zip([1.25, 0.5, 1.75]) {
        // The documented API grants five node rows while this owner/allocation lives.
        let values = unsafe { std::slice::from_raw_parts(pointer, 5) };
        assert_eq!(values, &[expected; 5]);
    }
    let plan: BatchPlan =
        serde_json::from_value(json!({"slot_count":2,"carried_slots":[],"instructions":[
            {"type":"load_node_attr","dst":0,"attr_name":"flag","default":0.}
        ]}))
        .unwrap();
    executor
        .execute(&plan, 1, &mut StepScope::new(&selected, &mut variables))
        .unwrap();
    assert!(executor
        .try_get_slot_pointers()
        .unwrap_err()
        .to_string()
        .contains("numeric"));
    assert_eq!(executor.get_slot_pointers().len(), 2); // Preserve historical zero fallback.
}
