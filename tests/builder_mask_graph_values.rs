//! Mask selection retains native immutable graph identity and failure boundaries.
use groggy::algorithms::{
    steps::{
        ensure_core_steps_registered, global_step_registry, NodeColumn, StepScope, StepSpec,
        StepValue, StepVariables,
    },
    AlgorithmParamValue as V, AlgorithmParams, Context,
};
use groggy::{ownership::OwnerCell, subgraphs::Subgraph, AttrValue, Graph};
use std::collections::HashMap;
use std::sync::{atomic::AtomicBool, Arc};

fn fixture() -> Subgraph {
    let mut graph = Graph::new_directed();
    graph.add_nodes(6).unwrap();
    graph.remove_nodes(&[1, 3]).unwrap();
    graph
        .add_edges(&[(0, 2), (0, 2), (2, 4), (4, 4), (4, 5)])
        .unwrap();
    graph
        .set_node_attr(0, "x".into(), AttrValue::Int(9_007_199_254_740_993))
        .unwrap();
    let owner = Arc::new(OwnerCell::new(graph));
    Subgraph::from_nodes(owner, [0, 2, 4, 5].into_iter().collect(), "selected".into()).unwrap()
}
fn select(ctx: &mut Context, selection: &Subgraph, vars: &mut StepVariables) -> anyhow::Result<()> {
    ensure_core_steps_registered();
    let mut params = AlgorithmParams::new();
    for (key, value) in [("source", "graph"), ("mask", "mask"), ("output", "target")] {
        params.set_text(key, value);
    }
    global_step_registry()
        .instantiate(&StepSpec {
            id: "graph.select_mask".into(),
            params,
            inputs: vec![],
            outputs: vec![],
        })?
        .apply(ctx, &mut StepScope::new(selection, vars))
}

#[test]
fn map_and_ordered_column_masks_induce_exact_pinned_edge_instances() {
    let selection = fixture();
    for column in [false, true] {
        let mut vars = StepVariables::default();
        vars.set_value("graph", StepValue::GraphView(selection.pin_view().unwrap()));
        let ids = vec![4, 0, 5, 2];
        let values = vec![V::Float(1.0), V::Int(1), V::Float(-0.0), V::Int(1)];
        let mask = if column {
            StepValue::NodeColumn(NodeColumn::new(ids, values))
        } else {
            StepValue::NodeMap(ids.into_iter().zip(values).collect())
        };
        vars.set_value("mask", mask);
        select(&mut Context::new(), &selection, &mut vars).unwrap();
        let view = vars.graph_view("target").unwrap().clone();
        assert_eq!(view.node_ids(), vec![0, 2, 4]);
        assert_eq!(view.edge_ids(), vec![0, 1, 2, 3]);
        selection
            .graph()
            .borrow_mut()
            .set_node_attr(0, "x".into(), AttrValue::Int(-1))
            .unwrap();
        assert_eq!(
            view.node_attr(0, &"x".into()).unwrap(),
            Some(AttrValue::Int(9_007_199_254_740_993))
        );
        selection
            .graph()
            .borrow_mut()
            .set_node_attr(0, "x".into(), AttrValue::Int(9_007_199_254_740_993))
            .unwrap();
    }
}

#[test]
fn invalid_mask_values_foreign_excluded_ids_and_duplicates_preserve_targets() {
    let selection = fixture();
    let mask =
        |pairs: Vec<(usize, V)>| StepValue::NodeMap(pairs.into_iter().collect::<HashMap<_, _>>());
    for bad in [
        mask(vec![(0, V::Bool(true))]),
        mask(vec![(0, V::Float(f64::NAN))]),
        mask(vec![(0, V::Int(2))]),
        mask(vec![(1, V::Int(0))]),
        mask(vec![(0, V::Text("1".into()))]),
        mask(vec![(0, V::Json(serde_json::Value::Null))]),
        StepValue::NodeColumn(NodeColumn::new(vec![0, 0], vec![V::Int(0), V::Int(1)])),
        StepValue::Scalar(V::Int(1)),
    ] {
        let mut vars = StepVariables::default();
        vars.set_value("graph", StepValue::GraphView(selection.pin_view().unwrap()));
        vars.set_value("mask", bad);
        vars.set_scalar("target", V::Int(42));
        assert!(select(&mut Context::new(), &selection, &mut vars).is_err());
        assert_eq!(vars.scalar("target").unwrap(), &V::Int(42));
    }
}

#[test]
fn empty_masks_and_cancellation_leave_explicit_result_domains() {
    let selection = fixture();
    let mut vars = StepVariables::default();
    vars.set_value("graph", StepValue::GraphView(selection.pin_view().unwrap()));
    vars.set_value("mask", StepValue::NodeMap(HashMap::new()));
    select(&mut Context::new(), &selection, &mut vars).unwrap();
    assert!(vars.graph_view("target").unwrap().nodes().is_empty());
    assert!(vars.graph_view("target").unwrap().edges().is_empty());
    vars.set_scalar("target", V::Int(42));
    let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
    assert!(select(&mut ctx, &selection, &mut vars).is_err());
    assert_eq!(vars.scalar("target").unwrap(), &V::Int(42));
}
