//! Multi-source distances retain exact selected domains and checked native failures.
use groggy::{
    algorithms::{
        steps::{
            ensure_core_steps_registered, global_step_registry, NodeColumn, StepScope, StepSpec,
            StepVariables,
        },
        AlgorithmParamValue as V, AlgorithmParams, Context,
    },
    ownership::OwnerCell,
    subgraphs::Subgraph,
    Graph,
};
use std::{
    collections::HashSet,
    sync::{atomic::AtomicBool, Arc},
};
fn fixture(directed: bool) -> Subgraph {
    let mut graph = if directed {
        Graph::new_directed()
    } else {
        Graph::new()
    };
    graph.add_nodes(9).unwrap();
    graph
        .add_edges(&[(0, 2), (0, 2), (2, 4), (6, 4), (4, 4), (4, 8)])
        .unwrap();
    Subgraph::new(
        Arc::new(OwnerCell::new(graph)),
        HashSet::from([0, 2, 4, 6]),
        HashSet::from([0, 1, 2, 3, 4]),
        "paths".into(),
    )
}
fn spec(weighted: bool) -> StepSpec {
    let mut params = AlgorithmParams::new();
    params.set_text("sources", "sources");
    params.set_text("target", "out");
    if weighted {
        params.set_text("weights", "weights");
    }
    StepSpec {
        id: "graph.mask_shortest_paths".into(),
        params,
        inputs: vec![],
        outputs: vec![],
    }
}
fn run(
    vars: &mut StepVariables,
    selected: &Subgraph,
    ctx: &mut Context,
    weighted: bool,
) -> anyhow::Result<()> {
    ensure_core_steps_registered();
    global_step_registry()
        .instantiate(&spec(weighted))?
        .apply(ctx, &mut StepScope::new(selected, vars))
}
#[test]
fn multiple_sources_share_bfs_and_dijkstra_and_use_actual_selected_edge_weights() {
    for directed in [false, true] {
        let selected = fixture(directed);
        let mut vars = StepVariables::default();
        // Column values select source IDs 0 and 6, not positional row indices.
        vars.set_node_column(
            "sources",
            NodeColumn::new(vec![6, 0, 4], vec![V::Float(1.0), V::Int(1), V::Int(0)]),
        );
        run(&mut vars, &selected, &mut Context::new(), false).unwrap();
        assert_eq!(
            vars.node_map("out").unwrap(),
            &[
                (0, V::Int(0)),
                (2, V::Int(1)),
                (4, V::Int(1)),
                (6, V::Int(0))
            ]
            .into()
        );
        vars.set_edge_map(
            "weights",
            [
                (0, V::Float(8.0)),
                (1, V::Float(0.5)),
                (2, V::Float(2.0)),
                (3, V::Int(9)),
                (4, V::Int(0)),
            ]
            .into(),
        );
        run(&mut vars, &selected, &mut Context::new(), true).unwrap();
        assert_eq!(
            vars.node_map("out").unwrap(),
            &[
                (0, V::Float(0.0)),
                (2, V::Float(0.5)),
                (4, V::Float(2.5)),
                (6, V::Float(0.0))
            ]
            .into()
        );
        vars.set_edge_map("weights", Default::default()); // Same default-one policy as weight attributes.
        run(&mut vars, &selected, &mut Context::new(), true).unwrap();
        assert_eq!(vars.node_map("out").unwrap()[&4], V::Float(1.0));
    }
}
#[test]
fn absent_sources_and_unreachable_nodes_remain_absent_without_infinities() {
    let selected = fixture(true);
    let mut vars = StepVariables::default();
    vars.set_node_map("sources", [(0, V::Int(0)), (6, V::Int(0))].into());
    run(&mut vars, &selected, &mut Context::new(), false).unwrap();
    assert!(vars.node_map("out").unwrap().is_empty());
    vars.set_node_map("sources", [(4, V::Int(1))].into());
    run(&mut vars, &selected, &mut Context::new(), false).unwrap();
    assert_eq!(vars.node_map("out").unwrap(), &[(4, V::Int(0))].into());
}
#[test]
fn invalid_masks_weights_and_cancellation_do_not_replace_prior_outputs() {
    let selected = fixture(true);
    for mask in [
        V::Int(2),
        V::Int(-1),
        V::Float(0.5),
        V::Float(f64::NAN),
        V::Bool(true),
        V::None,
    ] {
        let mut vars = StepVariables::default();
        vars.set_node_map("sources", [(0, mask)].into());
        vars.set_scalar("out", V::Int(99));
        assert!(run(&mut vars, &selected, &mut Context::new(), false).is_err());
        assert_eq!(vars.scalar("out").unwrap(), &V::Int(99));
    }
    for (edge, weight) in [
        (0, V::Int(-1)),
        (0, V::Bool(true)),
        (0, V::None),
        (0, V::Float(f64::INFINITY)),
        (0, V::Float(f64::NAN)),
        (5, V::Int(1)),
    ] {
        let mut vars = StepVariables::default();
        vars.set_node_map("sources", [(0, V::Int(1))].into());
        vars.set_edge_map("weights", [(edge, weight)].into());
        vars.set_scalar("out", V::Int(99));
        assert!(run(&mut vars, &selected, &mut Context::new(), true).is_err());
        assert_eq!(vars.scalar("out").unwrap(), &V::Int(99));
    }
    let mut vars = StepVariables::default();
    vars.set_node_map("sources", [(8, V::Int(0))].into());
    vars.set_scalar("out", V::Int(99));
    assert!(run(&mut vars, &selected, &mut Context::new(), false).is_err());
    vars.set_node_map("sources", [(0, V::Int(1))].into());
    assert!(run(
        &mut vars,
        &selected,
        &mut Context::with_cancel_token(Arc::new(AtomicBool::new(true))),
        false
    )
    .is_err());
    assert_eq!(vars.scalar("out").unwrap(), &V::Int(99));
}
