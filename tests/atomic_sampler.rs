//! Standalone samplers share builder staging and validate outputs before acceptance.
use groggy::{
    algorithms::{
        builder::StepSamplePipeline, AlgorithmOutput, AlgorithmParams, AlgorithmSpec, Context,
    },
    subgraphs::Subgraph,
    traits::SubgraphOperations,
    AttrValue as V, BatchNodeRef as N, Graph, GraphBatch,
};
use serde_json::{json, Value};
use std::sync::{atomic::AtomicBool, Arc};
fn sampler(steps: Value, atomic: bool) -> anyhow::Result<StepSamplePipeline> {
    let mut params = AlgorithmParams::new();
    params.set_text("steps", json!({"atomic":atomic,"steps":steps}).to_string());
    StepSamplePipeline::try_from_spec(&AlgorithmSpec {
        id: "builder.sample_pipeline".into(),
        params,
    })
}
fn fixture() -> Subgraph {
    let mut graph = Graph::new();
    graph
        .apply_batch(
            GraphBatch {
                add_nodes: 3,
                add_edges: vec![(N::Added(0), N::Added(1)), (N::Added(1), N::Added(2))],
                effective_at: Some(0),
                ..Default::default()
            },
            0,
            "fixture".into(),
            "test".into(),
        )
        .unwrap();
    let owner = graph.into_shared();
    let view = owner.borrow().read_view().unwrap();
    Subgraph::from_frozen_view(owner, view, "sampler".into())
}
#[test]
fn atomic_sampler_creates_updates_selects_and_pins_once() {
    let source = fixture();
    let owner = source.graph();
    let head = owner.borrow().current_state_id();
    let p=sampler(json!([
        {"id":"graph.add_nodes","params":{"count":1,"output":"new","effective_at":10}},
        {"id":"graph.add_edges","params":{"edges":[[2,{"added":0}]],"output":"new_edge","effective_at":10}},
        {"id":"core.init_nodes","params":{"target":"values","value":7}},
        {"id":"core.attach_node_attr","params":{"source":"values","attr":"value","effective_at":20}},
        {"id":"sample.iterate_nodes","params":{"target":"seeds"}},
        {"id":"sample.emit_subgraphs","params":{"source":"seeds","target":"__sample_output__","mode":"per_item","induced":true}}
    ]),true).unwrap();
    let samples = p.run(&mut Context::new(), source).unwrap();
    assert_eq!(owner.borrow().current_state_id(), head + 1);
    assert_eq!(samples.len(), 4);
    for (id, sample) in samples.iter().enumerate() {
        assert_eq!(sample.nodes().len(), 1);
        assert!(sample.nodes().contains(&id));
        assert_eq!(
            sample.get_node_attribute(id, &"value".into()).unwrap(),
            Some(V::Int(7))
        );
        assert!(sample.frozen_view().is_some());
    }
    owner
        .borrow_mut()
        .set_node_attr(0, "value".into(), V::Int(99))
        .unwrap();
    assert_eq!(
        samples[0].get_node_attribute(0, &"value".into()).unwrap(),
        Some(V::Int(7))
    );
}
#[test]
fn missing_output_late_failure_and_cancellation_preserve_graph_ids_and_outputs() {
    for suffix in [
        json!([]),
        json!([{"id":"core.init_nodes","params":{"target":"__sample_output__","value":1}}]),
        json!([{"id":"sample.neighbors","params":{"source":"missing","target":"bad","hops":1}}]),
    ] {
        let source = fixture();
        let owner = source.graph();
        let head = owner.borrow().current_state_id();
        let prior = owner.borrow().read_view().unwrap();
        let mut steps = vec![
            json!({"id":"graph.add_nodes","params":{"count":1,"output":"new"}}),
            json!({"id":"graph.capture_staged","params":{"output":"prefix"}}),
            json!({"id":"graph.emit","params":{"source":"prefix","name":"discard"}}),
        ];
        steps.extend(suffix.as_array().unwrap().iter().cloned());
        let p = sampler(Value::Array(steps), true).unwrap();
        let mut ctx = Context::new();
        ctx.add_output("prior", AlgorithmOutput::GraphView(prior));
        assert!(p.run(&mut ctx, source).is_err());
        assert_eq!(owner.borrow().current_state_id(), head);
        assert_eq!(owner.borrow().node_count(), 3);
        assert_eq!(ctx.take_outputs().keys().collect::<Vec<_>>(), vec!["prior"]);
        assert_eq!(owner.borrow_mut().add_node().unwrap(), 3);
    }
    let source = fixture();
    let owner = source.graph();
    let head = owner.borrow().current_state_id();
    let p = sampler(
        json!([{"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}]),
        true,
    )
    .unwrap();
    let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
    assert!(p.run(&mut ctx, source).is_err());
    assert_eq!(owner.borrow().current_state_id(), head);
}
#[test]
fn readonly_atomic_sampler_emits_no_version_and_stale_inputs_reject() {
    let source = fixture();
    let owner = source.graph();
    let head = owner.borrow().current_state_id();
    let p = sampler(
        json!([{"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}]),
        true,
    )
    .unwrap();
    assert_eq!(p.run(&mut Context::new(), source.clone()).unwrap().len(), 3);
    assert_eq!(owner.borrow().current_state_id(), head);
    owner.borrow_mut().add_node().unwrap();
    let latest = owner.borrow().current_state_id();
    assert!(p.run(&mut Context::new(), source).is_err());
    assert_eq!(owner.borrow().current_state_id(), latest);
    assert!(sampler(
        json!([{"id":"graph.add_nodes","params":{"count":1,"output":"new"}}]),
        false
    )
    .is_err());
}
