//! Accepted history is immutable worker input, separate from pending graph frames.
use groggy::{
    algorithms::{
        global_registry, temporal::TemporalScope, AlgorithmOutput, Context, Pipeline,
        PipelineBuilder,
    },
    subgraphs::Subgraph,
    AttrValue as V, BatchEdgeRef as E, BatchNodeRef as N, DurableGraph, Graph, GraphBatch,
};
use serde_json::{json, Value};
use std::{
    fs,
    sync::{atomic::AtomicBool, Arc},
};

fn pipeline(steps: Value) -> Pipeline {
    PipelineBuilder::new()
        .with_algorithm("builder.step_pipeline", |p| {
            p.set_text("steps", json!({"atomic":true,"steps":steps}).to_string());
        })
        .build(global_registry())
        .unwrap()
}
fn fixture() -> Graph {
    let mut g = Graph::new_directed();
    let batches = [
        GraphBatch {
            add_nodes: 4,
            add_edges: vec![
                (N::Added(0), N::Added(1)),
                (N::Added(2), N::Added(3)),
                (N::Added(0), N::Added(0)),
            ],
            node_attrs: [(
                "score".into(),
                vec![(N::Added(0), V::Int(1)), (N::Added(2), V::Int(3))],
            )]
            .into(),
            ..Default::default()
        },
        GraphBatch {
            node_attrs: [("score".into(), vec![(N::Existing(0), V::Int(5))])].into(),
            edge_attrs: [("weight".into(), vec![(E::Existing(2), V::Float64(2.5))])].into(),
            edge_endpoints: vec![(1, N::Existing(2), N::Existing(0))],
            ..Default::default()
        },
        GraphBatch {
            remove_nodes: vec![N::Existing(1)],
            ..Default::default()
        },
        GraphBatch {
            add_nodes: 1,
            add_edges: vec![(N::Existing(0), N::Added(0))],
            ..Default::default()
        },
    ];
    for (i, mut batch) in batches.into_iter().enumerate() {
        batch.effective_at = Some(i as i64);
        g.apply_batch(batch, g.current_state_id(), "fixture".into(), "test".into())
            .unwrap();
    }
    g
}
fn queries() -> Value {
    json!([
        {"id":"temporal.snapshot_at","params":{"state_id":1,"output":"before"}},
        {"id":"temporal.snapshot_at","params":{"state_id":4,"output":"after"}},
        {"id":"temporal.diff_nodes","params":{"before":"before","after":"after","output_prefix":"diff"}},
        {"id":"temporal.diff_edges","params":{"before":"before","after":"after","output_prefix":"diff"}},
        {"id":"core.attach_node_attr","params":{"source":"diff_nodes_modified","attr":"modified","effective_at":20}},
        {"id":"core.attach_edge_attr","params":{"source":"diff_edges_modified","attr":"modified","effective_at":20}},
        {"id":"temporal.window_aggregate","params":{"attr":"score","function":"sum","start":0,"end":4,"output":"history"}},
        {"id":"core.attach_node_attr","params":{"source":"history","attr":"history","effective_at":20}},
        {"id":"temporal.filter","params":{"predicate":"existed_at","commit":1,"output":"exists"}},
        {"id":"core.attach_node_attr","params":{"source":"exists","attr":"exists","effective_at":20}},
        {"id":"temporal.mark_changed_nodes","params":{"start":2,"end":4,"change_type":"modified","output":"changed"}},
        {"id":"core.attach_node_attr","params":{"source":"changed","attr":"changed","effective_at":20}},
        {"id":"temporal.window","params":{"start":1,"end":1,"output":"window"}},
        {"id":"core.attach_node_attr","params":{"source":"window","attr":"window","effective_at":20}},
        {"id":"graph.from_snapshot","params":{"source":"after","output":"saved"}},
        {"id":"graph.emit","params":{"source":"saved","name":"saved"}}
    ])
}
#[test]
fn seven_history_steps_share_workers_memory_nested_frames_and_exact_recovery() {
    for nested in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("history.journal");
        let graph = fixture();
        let mut store = DurableGraph::create_from_graph(&path, &graph, None).unwrap();
        let selected = store.read_view().unwrap().select_nodes(&[0, 2, 4]).unwrap();
        let mut body = queries();
        if nested {
            body = json!([{"id":"iter.loop","params":{"iterations":2,"body":body}}]);
        }
        let mut steps = vec![
            json!({"id":"graph.remove_nodes","params":{"ids":[4],"effective_at":10}}),
            json!({"id":"core.init_nodes","params":{"target":"pending","value":99}}),
            json!({"id":"core.attach_node_attr","params":{"source":"pending","attr":"score","effective_at":10}}),
        ];
        steps.extend(body.as_array().unwrap().iter().cloned());
        let p = pipeline(Value::Array(steps));
        let plan = p.prepare_durable(&store, &selected).unwrap();
        let mut ctx = Context::new();
        let prepared =
            std::thread::scope(|s| s.spawn(|| plan.execute(&mut ctx)).join().unwrap().unwrap());
        // Neither worker computation nor output reconstruction publishes a state.
        assert_eq!(store.graph().unwrap().current_state_id(), 4);
        let accepted = prepared.accept(&mut store).unwrap();
        assert_eq!(accepted.node_ids(), vec![0, 2]);
        for (id, sum, modified) in [(0, 6.0, Some(V::Int(1))), (2, 3.0, None)] {
            assert_eq!(
                accepted.node_attr(id, &"history".into()).unwrap(),
                Some(V::Float64(sum))
            );
            assert_eq!(
                accepted.node_attr(id, &"modified".into()).unwrap(),
                modified
            );
            for attr in ["exists", "window"] {
                assert_eq!(
                    accepted.node_attr(id, &attr.into()).unwrap(),
                    Some(V::Int(1))
                );
            }
            assert_eq!(
                accepted.node_attr(id, &"changed".into()).unwrap(),
                Some(V::Int(if id == 0 { 1 } else { 0 }))
            );
        }
        for e in [1, 2] {
            assert_eq!(
                accepted.edge_attr(e, &"modified".into()).unwrap(),
                Some(V::Int(1))
            );
        }
        let AlgorithmOutput::GraphView(saved) = ctx.take_outputs().remove("saved").unwrap() else {
            panic!("saved")
        };
        assert!(saved.nodes().contains(&4));
        assert_eq!(
            saved.node_attr(0, &"score".into()).unwrap(),
            Some(V::Int(5))
        );
        let owner = graph.into_shared();
        let memory_view = owner
            .borrow()
            .read_view()
            .unwrap()
            .select_nodes(&[0, 2, 4])
            .unwrap();
        let memory_selection =
            Subgraph::from_frozen_view(owner.clone(), memory_view, "memory".into());
        p.run(&mut Context::new(), memory_selection).unwrap();
        for id in [0, 2] {
            for name in [
                "score", "history", "modified", "changed", "window", "exists",
            ] {
                assert_eq!(
                    owner.borrow().get_node_attr(id, &name.into()).unwrap(),
                    accepted.node_attr(id, &name.into()).unwrap()
                );
            }
        }
        drop(store);
        let recovered = DurableGraph::open(&path).unwrap();
        assert_eq!(recovered.graph().unwrap().current_state_id(), 5);
        assert_eq!(
            recovered
                .read_view_at(19, None)
                .unwrap()
                .node_attr(0, &"history".into())
                .unwrap(),
            None
        );
        assert_eq!(
            recovered
                .read_view_at(20, None)
                .unwrap()
                .node_attr(0, &"history".into())
                .unwrap(),
            Some(V::Float64(6.))
        );
        assert!(saved.nodes().contains(&4));
    }
}

#[test]
fn captured_history_survives_owner_drop_and_context_selects_its_explicit_head() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("detached.journal");
    let g = fixture();
    let store = DurableGraph::create_from_graph(&path, &g, None).unwrap();
    let selected = store.read_view().unwrap().select_nodes(&[0, 2]).unwrap();
    let p = pipeline(json!([
        {"id":"temporal.window_aggregate","params":{"attr":"score","function":"sum","output":"history"}},
        {"id":"core.attach_node_attr","params":{"source":"history","attr":"early"}},
        {"id":"temporal.diff_nodes","params":{"output_prefix":"diff"}},
        {"id":"core.attach_node_attr","params":{"source":"diff_nodes_modified","attr":"modified"}}
    ]));
    let plan = p.prepare_durable(&store, &selected).unwrap();
    drop(store);
    let mut ctx = Context::new();
    ctx.set_temporal_scope(TemporalScope::with_window(2, 1, 2));
    let effects =
        std::thread::scope(|s| s.spawn(|| plan.execute(&mut ctx)).join().unwrap().unwrap());
    let mut reopened = DurableGraph::open(&path).unwrap();
    // A reopened owner has fresh write provenance; the old proposal cannot accept.
    let bytes = fs::read(&path).unwrap();
    assert!(effects.accept(&mut reopened).is_err());
    assert_eq!(fs::read(&path).unwrap(), bytes);
    let p = pipeline(json!([
        {"id":"temporal.window_aggregate","params":{"attr":"score","function":"sum","output":"history"}},
        {"id":"core.attach_node_attr","params":{"source":"history","attr":"early"}}
    ]));
    ctx.set_temporal_scope(TemporalScope::with_window(1, 1, 1));
    let selected = reopened.read_view().unwrap().select_nodes(&[0, 2]).unwrap();
    let accepted = p.run_durable(&mut ctx, &mut reopened, &selected).unwrap();
    assert_eq!(
        accepted.node_attr(0, &"early".into()).unwrap(),
        Some(V::Float64(1.))
    );
}

#[test]
fn temporal_failures_restore_outputs_and_leave_no_journal_or_allocation_effects() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("rejected.journal");
    let mut store = DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
    let selected = store.read_view().unwrap();
    for suffix in [
        json!({"id":"temporal.window","params":{"start":0,"end":999,"output":"bad"}}),
        json!({"id":"temporal.snapshot_at","params":{"state_id":0,"output":"bad"}}),
        json!({"id":"temporal.diff_edges","params":{"before":"absent","after":"absent"}}),
        json!({"id":"temporal.filter","params":{"predicate":"existed_at","commit":4,"output":"bad"}}),
    ] {
        let p = pipeline(json!([
            {"id":"graph.add_nodes","params":{"count":1,"output":"new"}},
            {"id":"graph.capture_staged","params":{"output":"prefix"}},
            {"id":"graph.emit","params":{"source":"prefix","name":"new"}}, suffix
        ]));
        let bytes = fs::read(&path).unwrap();
        let mut ctx = Context::new();
        ctx.add_output("previous", AlgorithmOutput::GraphView(selected.clone()));
        assert!(p.run_durable(&mut ctx, &mut store, &selected).is_err());
        assert_eq!(
            ctx.take_outputs().keys().collect::<Vec<_>>(),
            vec!["previous"]
        );
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(store.graph().unwrap().pool().statistics().node_count, 5);
    }
    let token = Arc::new(AtomicBool::new(true));
    let p = pipeline(queries());
    let mut ctx = Context::with_cancel_token(token);
    let bytes = fs::read(&path).unwrap();
    assert!(p.run_durable(&mut ctx, &mut store, &selected).is_err());
    assert_eq!(fs::read(&path).unwrap(), bytes);
}
