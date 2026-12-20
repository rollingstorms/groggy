//! Per-node component labels match existing immutable component views.
use groggy::{
    algorithms::{
        community::ComponentMode,
        steps::{
            ensure_core_steps_registered, global_step_registry, StepScope, StepSpec, StepVariables,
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

fn spec(mode: &str) -> StepSpec {
    let mut params = AlgorithmParams::new();
    params.set_text("mode", mode);
    params.set_text("target", "labels");
    StepSpec {
        id: "graph.component_labels".into(),
        params,
        inputs: vec![],
        outputs: vec![],
    }
}
#[test]
fn labels_match_canonical_component_views_for_sparse_selected_nodes_and_edges() {
    ensure_core_steps_registered();
    for directed in [false, true] {
        let mut graph = if directed {
            Graph::new_directed()
        } else {
            Graph::new()
        };
        graph.add_nodes(9).unwrap();
        graph
            .add_edges(&[(0, 2), (2, 0), (2, 4), (4, 4), (0, 2), (4, 6), (6, 8)])
            .unwrap();
        let owner = Arc::new(OwnerCell::new(graph));
        let selected = Subgraph::new(
            owner.clone(),
            HashSet::from([0, 2, 4, 6]),
            HashSet::from([0, 1, 2, 3, 4]),
            "labels".into(),
        );
        let frozen = owner
            .borrow()
            .read_view()
            .unwrap()
            .select_nodes(&[0, 2, 4, 6])
            .unwrap();
        // Select only the requested instances while preserving isolated nodes.
        let frozen = groggy::GraphView::from_membership(
            frozen.read_state().clone(),
            selected.nodes().clone(),
            selected.edges().clone(),
        )
        .unwrap();
        for (name, mode) in [
            ("undirected", ComponentMode::Undirected),
            ("weak", ComponentMode::Weak),
            ("strong", ComponentMode::Strong),
        ] {
            let expected = frozen
                .connected_components(mode)
                .unwrap()
                .iter()
                .enumerate()
                .flat_map(|(label, group)| {
                    group
                        .node_ids()
                        .into_iter()
                        .map(move |id| (id, V::Int(label as i64)))
                })
                .collect();
            let mut vars = StepVariables::default();
            let step = global_step_registry().instantiate(&spec(name)).unwrap();
            step.apply(
                &mut Context::new(),
                &mut StepScope::new(&selected, &mut vars),
            )
            .unwrap();
            assert_eq!(vars.node_map("labels").unwrap(), &expected);
        }
    }
}
#[test]
fn cancelled_labels_preserve_prior_output_and_invalid_mode_rejects() {
    ensure_core_steps_registered();
    let mut graph = Graph::new();
    graph.add_nodes(1).unwrap();
    let selected = Subgraph::new(
        Arc::new(OwnerCell::new(graph)),
        HashSet::from([0]),
        HashSet::new(),
        "one".into(),
    );
    let mut vars = StepVariables::default();
    vars.set_scalar("labels", V::Int(99));
    let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
    let step = global_step_registry().instantiate(&spec("strong")).unwrap();
    assert!(step
        .apply(&mut ctx, &mut StepScope::new(&selected, &mut vars))
        .is_err());
    assert_eq!(vars.scalar("labels").unwrap(), &V::Int(99));
    assert!(global_step_registry()
        .instantiate(&spec("sideways"))
        .is_err());
}
