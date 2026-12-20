//! Neighbor-list stages preserve canonical selection and checked output publication.
use groggy::{
    algorithms::{
        steps::{
            ensure_core_steps_registered, global_step_registry, NodeColumn, StepScope, StepSpec,
            StepValue, StepVariables,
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
    graph.add_nodes(7).unwrap();
    graph
        .add_edges(&[(0, 2), (0, 2), (2, 2), (4, 0), (2, 6)])
        .unwrap();
    Subgraph::new(
        Arc::new(OwnerCell::new(graph)),
        HashSet::from([0, 2, 4]),
        HashSet::from([0, 1, 2, 3]),
        "neighbors".into(),
    )
}
fn spec(direction: &str, unique: bool) -> StepSpec {
    let mut params = AlgorithmParams::new();
    params.set_text("source", "source");
    params.set_text("target", "out");
    params.set_text("direction", direction);
    params.set_bool("unique", unique);
    StepSpec {
        id: "graph.neighbor_ids".into(),
        params,
        inputs: vec![],
        outputs: vec![],
    }
}
fn run(
    vars: &mut StepVariables,
    selected: &Subgraph,
    ctx: &mut Context,
    spec: &StepSpec,
) -> anyhow::Result<()> {
    ensure_core_steps_registered();
    let step = global_step_registry().instantiate(spec)?;
    assert!(step.supports_atomic_properties());
    assert!(step.supports_child_topology());
    step.apply(ctx, &mut StepScope::new(selected, vars))
}
#[test]
fn lists_use_actual_ids_selected_edge_occurrences_and_explicit_directions() {
    for column in [false, true] {
        for directed in [false, true] {
            for direction in ["in", "out", "undirected"] {
                for unique in [false, true] {
                    let selected = fixture(directed);
                    let mut vars = StepVariables::default();
                    if column {
                        vars.set_node_column(
                            "source",
                            NodeColumn::new(vec![2, 0], vec![V::None, V::Bool(false)]),
                        );
                    } else {
                        vars.set_node_map(
                            "source",
                            [(2, V::None), (0, V::Text("ignored".into()))].into(),
                        );
                    }
                    run(
                        &mut vars,
                        &selected,
                        &mut Context::new(),
                        &spec(direction, unique),
                    )
                    .unwrap();
                    let (mut zero, mut two) = if !directed || direction == "undirected" {
                        (vec![2, 2, 4], vec![0, 0, 2])
                    } else if direction == "in" {
                        (vec![4], vec![0, 0, 2])
                    } else {
                        (vec![2, 2], vec![2])
                    };
                    if unique {
                        zero.dedup();
                        two.dedup();
                    }
                    assert_eq!(
                        vars.node_map("out").unwrap(),
                        &[(0, V::IntList(zero)), (2, V::IntList(two))].into()
                    );
                }
            }
        }
    }
}
#[test]
fn wrong_kind_foreign_selection_and_cancellation_preserve_prior_output() {
    let selected = fixture(true);
    for source in [
        StepValue::Scalar(V::Int(0)),
        StepValue::EdgeMap([(0, V::Int(0))].into()),
        StepValue::NodeMap([(6, V::Int(0))].into()),
    ] {
        let mut vars = StepVariables::default();
        vars.set_value("source", source);
        vars.set_scalar("out", V::Int(99));
        assert!(run(
            &mut vars,
            &selected,
            &mut Context::new(),
            &spec("out", false)
        )
        .is_err());
        assert_eq!(vars.scalar("out").unwrap(), &V::Int(99));
    }
    let mut vars = StepVariables::default();
    vars.set_node_map("source", [(0, V::Int(0))].into());
    vars.set_scalar("out", V::Int(99));
    let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
    assert!(run(&mut vars, &selected, &mut ctx, &spec("out", false)).is_err());
    assert_eq!(vars.scalar("out").unwrap(), &V::Int(99));
}
#[test]
fn invalid_controls_reject_even_for_empty_input_and_empty_maps_remain_empty() {
    let selected = fixture(false);
    let mut vars = StepVariables::default();
    vars.set_node_map("source", Default::default());
    run(
        &mut vars,
        &selected,
        &mut Context::new(),
        &spec("out", false),
    )
    .unwrap();
    assert!(vars.node_map("out").unwrap().is_empty());
    for bad in [V::Int(1), V::Text("yes".into()), V::None] {
        let mut bad_spec = spec("out", false);
        bad_spec.params.insert("unique", bad);
        assert!(run(&mut vars, &selected, &mut Context::new(), &bad_spec).is_err());
    }
    assert!(run(
        &mut vars,
        &selected,
        &mut Context::new(),
        &spec("sideways", false)
    )
    .is_err());
    let mut bad_spec = spec("out", false);
    bad_spec.params.set_text("typo", "ignored?");
    assert!(run(&mut vars, &selected, &mut Context::new(), &bad_spec).is_err());
}
