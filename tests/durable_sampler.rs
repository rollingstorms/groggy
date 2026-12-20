//! Standalone sampler proposals use the shared detached executor and acceptance.
use groggy::{
    algorithms::{
        builder::StepSamplePipeline, AlgorithmOutput, AlgorithmParams, AlgorithmSpec, Context,
    },
    AttrValue as V, BatchNodeRef as N, DurableGraph, Graph, GraphBatch,
};
use serde_json::{json, Value};
use std::{
    fs,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

fn sampler(steps: Value, atomic: bool) -> StepSamplePipeline {
    let mut params = AlgorithmParams::new();
    params.set_text("steps", json!({"atomic":atomic,"steps":steps}).to_string());
    StepSamplePipeline::try_from_spec(&AlgorithmSpec {
        id: "builder.sample_pipeline".into(),
        params,
    })
    .unwrap()
}
fn fixture() -> Graph {
    let mut graph = Graph::new_directed();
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
    graph
}
fn creation() -> Value {
    json!([
        {"id":"graph.add_nodes","params":{"count":1,"output":"new","effective_at":10}},
        {"id":"graph.add_edges","params":{"edges":[[2,{"added":0}]],"output":"new_edge","effective_at":10}},
        {"id":"core.init_nodes","params":{"target":"values","value":7}},
        {"id":"core.attach_node_attr","params":{"source":"values","attr":"value","effective_at":20}},
        {"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}
    ])
}
#[test]
fn durable_sampler_publishes_once_and_retains_samples_across_recovery() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("sampler.journal");
    let mut store = DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
    let source = store.read_view().unwrap();
    let head = store.graph().unwrap().current_state_id();
    let p = sampler(creation(), true);
    let samples = p
        .run_durable(&mut Context::new(), &mut store, &source)
        .unwrap();
    assert_eq!(store.graph().unwrap().current_state_id(), head + 1);
    assert_eq!(samples.len(), 4);
    for (id, view) in samples.iter().enumerate() {
        assert_eq!(view.node_ids(), vec![id]);
        assert_eq!(
            view.node_attr(id, &"value".into()).unwrap(),
            Some(V::Int(7))
        );
        assert_eq!(view.write_state_id(), None);
    }
    assert_eq!(source.node_attr(0, &"value".into()).unwrap(), None);
    let backup = temp.path().join("backup");
    store.backup(&backup).unwrap();
    drop(store);
    for path in [&path, &backup] {
        let reopened = DurableGraph::open(path).unwrap();
        assert_eq!(reopened.graph().unwrap().current_state_id(), head + 1);
        assert_eq!(
            reopened.read_view_at(9, None).unwrap().node_ids(),
            vec![0, 1, 2]
        );
        assert_eq!(
            reopened.read_view_at(10, None).unwrap().node_ids(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            reopened
                .read_view_at(19, None)
                .unwrap()
                .node_attr(3, &"value".into())
                .unwrap(),
            None
        );
        assert_eq!(
            reopened
                .read_view_at(20, None)
                .unwrap()
                .node_attr(3, &"value".into())
                .unwrap(),
            Some(V::Int(7))
        );
    }
    assert_eq!(
        samples[3].node_attr(3, &"value".into()).unwrap(),
        Some(V::Int(7))
    );
}
#[test]
fn sampler_output_errors_restore_context_and_leave_journal_and_ids_unchanged() {
    for suffix in [
        json!([]),
        json!([{"id":"core.init_nodes","params":{"target":"__sample_output__","value":1}}]),
        json!([{"id":"sample.neighbors","params":{"source":"missing","target":"bad","hops":1}}]),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("graph");
        let mut store = DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
        let source = store.read_view().unwrap();
        let bytes = fs::read(&path).unwrap();
        let head = store.graph().unwrap().current_state_id();
        let mut steps = creation().as_array().unwrap().clone();
        steps.pop();
        steps.extend(suffix.as_array().unwrap().iter().cloned());
        let mut ctx = Context::new();
        ctx.add_output("prior", AlgorithmOutput::GraphView(source.clone()));
        assert!(sampler(json!(steps), true)
            .run_durable(&mut ctx, &mut store, &source)
            .is_err());
        assert_eq!(ctx.take_outputs().keys().collect::<Vec<_>>(), vec!["prior"]);
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(store.graph().unwrap().current_state_id(), head);
        assert_eq!(store.graph().unwrap().pool().statistics().node_count, 3);
        assert_eq!(
            sampler(creation(), true)
                .run_durable(&mut ctx, &mut store, &source)
                .unwrap()[3]
                .node_ids(),
            vec![3]
        );
    }
}
#[test]
fn detached_proposals_drop_cancel_and_recheck_source_and_schema_before_acceptance() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("graph");
    let mut store = DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
    let source = store.read_view().unwrap();
    let bytes = fs::read(&path).unwrap();
    let p = sampler(creation(), true);
    let plan = p.prepare_durable(&store, &source).unwrap();
    let prepared = std::thread::scope(|threads| {
        threads
            .spawn(move || plan.execute(&mut Context::new()).unwrap())
            .join()
            .unwrap()
    });
    assert_eq!(fs::read(&path).unwrap(), bytes);
    drop(prepared);
    let token = Arc::new(AtomicBool::new(false));
    let mut ctx = Context::with_cancel_token(token.clone());
    let prepared = p
        .prepare_durable(&store, &source)
        .unwrap()
        .execute(&mut ctx)
        .unwrap();
    token.store(true, Ordering::Relaxed);
    assert!(prepared
        .accept(&mut store)
        .unwrap_err()
        .to_string()
        .contains("cancelled"));
    assert_eq!(fs::read(&path).unwrap(), bytes);
    let schema = groggy::GraphSchema::from_json(
        r#"{"node_labels":{"Entity":{"value":{"type":"text","required":false}}}}"#,
    )
    .unwrap();
    let labeled = sampler(
        json!([
            {"id":"graph.add_nodes","params":{"count":1,"output":"new","attributes":{"labels":["Entity"],"value":7}}},
            {"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}
        ]),
        true,
    );
    assert!(labeled
        .prepare_durable(&store, &source)
        .unwrap()
        .execute(&mut Context::new())
        .unwrap()
        .accept_with_schema(&mut store, &schema)
        .is_err());
    assert_eq!(fs::read(&path).unwrap(), bytes);
    let mut schema_ctx = Context::new();
    schema_ctx.add_output("prior", AlgorithmOutput::GraphView(source.clone()));
    assert!(labeled
        .run_durable_with_schema(&mut schema_ctx, &mut store, &source, &schema)
        .is_err());
    assert_eq!(
        schema_ctx.take_outputs().keys().collect::<Vec<_>>(),
        vec!["prior"]
    );
    assert_eq!(fs::read(&path).unwrap(), bytes);
    let prepared = p
        .prepare_durable(&store, &source)
        .unwrap()
        .execute(&mut Context::new())
        .unwrap();
    p.run_durable(&mut Context::new(), &mut store, &source)
        .unwrap();
    let accepted_bytes = fs::read(&path).unwrap();
    assert!(prepared.accept(&mut store).is_err());
    assert_eq!(fs::read(&path).unwrap(), accepted_bytes);
    assert!(p.prepare_durable(&store, &source).is_err());
    assert!(p
        .prepare_durable(&store, &Graph::new().read_view().unwrap())
        .is_err());
}
#[test]
fn readonly_empty_and_nonatomic_samplers_have_explicit_publication_policy() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("graph");
    let mut store = DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
    let source = store.read_view().unwrap();
    let bytes = fs::read(&path).unwrap();
    for source in [source.clone(), source.select_nodes(&[]).unwrap()] {
        let p = sampler(
            json!([{"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}]),
            true,
        );
        assert_eq!(
            p.run_durable(&mut Context::new(), &mut store, &source)
                .unwrap()
                .len(),
            source.node_ids().len()
        );
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }
    let p = sampler(
        json!([{"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}]),
        false,
    );
    assert!(p
        .prepare_durable(&store, &source)
        .err()
        .unwrap()
        .to_string()
        .contains("atomic=True"));
}

#[test]
fn durable_sampler_rejects_unsealed_custom_steps_before_any_prefix_runs() {
    use groggy::algorithms::{steps::AtomicStepEffect, Step, StepMetadata, StepScope};
    struct Custom;
    impl Step for Custom {
        fn id(&self) -> &'static str {
            "test.sampler_unsealed"
        }
        fn atomic_effect(&self) -> AtomicStepEffect {
            AtomicStepEffect::PendingProperties
        }
        fn apply(&self, _: &mut Context, _: &mut StepScope<'_>) -> anyhow::Result<()> {
            panic!("durable execution must never call an unsealed extension")
        }
    }
    groggy::algorithms::ensure_algorithms_registered();
    groggy::algorithms::global_step_registry()
        .register(
            "test.sampler_unsealed",
            StepMetadata {
                id: "test.sampler_unsealed".into(),
                description: "unsealed extension".into(),
                cost_hint: groggy::algorithms::CostHint::Unknown,
            },
            |_| Ok(Box::new(Custom)),
        )
        .unwrap();
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("graph");
    let mut store = DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
    let source = store.read_view().unwrap();
    let before = fs::read(&path).unwrap();
    let p = sampler(
        json!([
            {"id":"graph.add_nodes","params":{"count":1,"output":"new"}},
            {"id":"test.sampler_unsealed","params":{}},
            {"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}
        ]),
        true,
    );
    let error = p
        .run_durable(&mut Context::new(), &mut store, &source)
        .unwrap_err();
    assert!(error.to_string().contains("no detached native kernel"));
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(store.graph().unwrap().pool().statistics().node_count, 3);
}

fn child_creation() -> Value {
    json!([
        {"id":"sample.iterate_nodes","params":{"target":"seeds"}},
        {"id":"sample.for_each","params":{"source":"seeds","target":"__sample_output__","body":[
            {"id":"graph.add_nodes","params":{"count":1,"output":"new","effective_at":10,"attributes":{"labels":["Created"],"score":7}}},
            {"id":"sample.iterate_nodes","params":{"target":"fresh"}},
            {"id":"sample.emit_subgraphs","params":{"source":"fresh","target":"__sample_output__","mode":"unified","induced":true}}
        ]}}
    ])
}

#[test]
fn scoped_child_proposals_run_on_workers_and_recheck_cancel_schema_and_staleness() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("children");
    let mut store = DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
    let source = store.read_view().unwrap();
    let bytes = fs::read(&path).unwrap();
    let pipeline = sampler(child_creation(), true);
    let plan = pipeline.prepare_durable(&store, &source).unwrap();
    let proposal = std::thread::scope(|threads| {
        threads
            .spawn(move || plan.execute(&mut Context::new()).unwrap())
            .join()
            .unwrap()
    });
    assert_eq!(fs::read(&path).unwrap(), bytes);
    drop(proposal);
    assert_eq!(store.graph().unwrap().pool().statistics().node_count, 3);
    let token = Arc::new(AtomicBool::new(false));
    let mut context = Context::with_cancel_token(token.clone());
    context.add_output("prior", AlgorithmOutput::Histogram(vec![7]));
    let proposal = pipeline
        .prepare_durable(&store, &source)
        .unwrap()
        .execute(&mut context)
        .unwrap();
    token.store(true, Ordering::Relaxed);
    assert!(proposal.accept(&mut store).is_err());
    assert_eq!(fs::read(&path).unwrap(), bytes);
    assert!(
        matches!(&context.take_outputs()["prior"], AlgorithmOutput::Histogram(values) if values == &vec![7])
    );
    let schema = groggy::GraphSchema::from_json(
        r#"{"node_labels":{"Created":{"score":{"type":"text","required":false}}}}"#,
    )
    .unwrap();
    let mut context = Context::new();
    context.add_output("prior", AlgorithmOutput::Histogram(vec![7]));
    assert!(pipeline
        .run_durable_with_schema(&mut context, &mut store, &source, &schema)
        .is_err());
    assert_eq!(fs::read(&path).unwrap(), bytes);
    assert!(
        matches!(&context.take_outputs()["prior"], AlgorithmOutput::Histogram(values) if values == &vec![7])
    );
    let stale = pipeline
        .prepare_durable(&store, &source)
        .unwrap()
        .execute(&mut Context::new())
        .unwrap();
    let samples = pipeline
        .run_durable(&mut Context::new(), &mut store, &source)
        .unwrap();
    assert_eq!(
        samples
            .iter()
            .map(|view| view.node_ids())
            .collect::<Vec<_>>(),
        vec![vec![0, 3], vec![1, 4], vec![2, 5]]
    );
    let accepted = fs::read(&path).unwrap();
    assert!(stale.accept(&mut store).is_err());
    assert_eq!(fs::read(&path).unwrap(), accepted);
    assert_eq!(store.graph().unwrap().pool().statistics().node_count, 6);
    drop(store);
    let reopened = DurableGraph::open(&path).unwrap();
    assert_eq!(
        reopened.read_view_at(9, None).unwrap().node_ids(),
        vec![0, 1, 2]
    );
    assert_eq!(
        reopened.read_view_at(10, None).unwrap().node_ids(),
        vec![0, 1, 2, 3, 4, 5]
    );
    assert_eq!(samples[0].node_ids(), vec![0, 3]);
}
