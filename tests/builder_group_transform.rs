//! Group transforms share table semantics and retain explicit sparse node identity.
use groggy::algorithms::{
    steps::{
        ensure_core_steps_registered, global_step_registry, NodeColumn, StepScope, StepSpec,
        StepValue, StepVariables,
    },
    AlgorithmParamValue as V, AlgorithmParams, Context,
};
use groggy::{ownership::OwnerCell, subgraphs::Subgraph, Graph};
use std::{
    collections::HashMap,
    sync::{atomic::AtomicBool, Arc},
};

fn fixture() -> Subgraph {
    let mut graph = Graph::new();
    graph.add_nodes(8).unwrap();
    Subgraph::from_nodes(
        Arc::new(OwnerCell::new(graph)),
        [0, 2, 7].into_iter().collect(),
        "groups".into(),
    )
    .unwrap()
}
fn transform(
    selection: &Subgraph,
    vars: &mut StepVariables,
    operation: &str,
    ctx: &mut Context,
) -> anyhow::Result<()> {
    ensure_core_steps_registered();
    let mut params = AlgorithmParams::new();
    for (key, value) in [
        ("labels", "labels"),
        ("values", "values"),
        ("output", "output"),
        ("operation", operation),
    ] {
        params.set_text(key, value);
    }
    global_step_registry()
        .instantiate(&StepSpec {
            id: "attr.group_transform".into(),
            params,
            inputs: vec![],
            outputs: vec![],
        })?
        .apply(ctx, &mut StepScope::new(selection, vars))
}
fn column(pairs: Vec<(usize, V)>) -> StepValue {
    let (ids, values) = pairs.into_iter().unzip();
    StepValue::NodeColumn(NodeColumn::new(ids, values))
}
#[test]
fn groups_align_actual_ids_and_share_numeric_null_rules() {
    let selection = fixture();
    for ordered in [false, true] {
        for (operation, expected) in [
            ("sum", vec![V::Int(6), V::None, V::Int(6)]),
            ("mean", vec![V::Float(3.), V::None, V::Float(3.)]),
            ("min", vec![V::Int(2), V::None, V::Int(2)]),
            ("max", vec![V::Int(4), V::None, V::Int(4)]),
            ("count", vec![V::Int(2), V::Int(1), V::Int(2)]),
        ] {
            let mut vars = StepVariables::default();
            let keys = vec![
                (0, V::Text("a".into())),
                (2, V::None),
                (7, V::Text("a".into())),
            ];
            vars.set_value(
                "labels",
                if ordered {
                    column(keys)
                } else {
                    StepValue::NodeMap(keys.into_iter().collect())
                },
            );
            vars.set_value(
                "values",
                column(vec![
                    (7, V::Int(4)),
                    (2, V::Text("skip".into())),
                    (0, V::Int(2)),
                ]),
            );
            transform(&selection, &mut vars, operation, &mut Context::new()).unwrap();
            let result = vars.node_map("output").unwrap();
            assert_eq!(
                [7, 2, 0]
                    .iter()
                    .map(|id| result[id].clone())
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
}
#[test]
fn typed_keys_do_not_stringify_or_narrow_large_integers() {
    let selection = fixture();
    let mut vars = StepVariables::default();
    vars.set_value(
        "labels",
        column(vec![
            (0, V::Int(9_007_199_254_740_993)),
            (2, V::Float(9_007_199_254_740_992.)),
            (7, V::Text("9007199254740993".into())),
        ]),
    );
    vars.set_value(
        "values",
        column(vec![
            (0, V::Int(9_007_199_254_740_993)),
            (2, V::Int(2)),
            (7, V::Int(3)),
        ]),
    );
    transform(&selection, &mut vars, "sum", &mut Context::new()).unwrap();
    assert_eq!(
        vars.node_map("output").unwrap().get(&0),
        Some(&V::Int(9_007_199_254_740_993))
    );
    assert_eq!(vars.node_map("output").unwrap().get(&2), Some(&V::Int(2)));
}
#[test]
fn invalid_domains_duplicates_nonfinite_overflow_and_cancellation_preserve_target() {
    let selection = fixture();
    let good = || column(vec![(0, V::Int(1)), (2, V::Int(1))]);
    for (labels, values) in [
        (good(), column(vec![(0, V::Int(1))])),
        (good(), column(vec![(0, V::Int(1)), (7, V::Int(2))])),
        (column(vec![(0, V::Int(1)), (0, V::Int(2))]), good()),
        (good(), column(vec![(0, V::Int(1)), (0, V::Int(2))])),
        (column(vec![(1, V::Int(1))]), column(vec![(1, V::Int(1))])),
        (
            column(vec![(0, V::Float(f64::NAN))]),
            column(vec![(0, V::Int(1))]),
        ),
        (
            column(vec![(0, V::IntList(vec![1]))]),
            column(vec![(0, V::Int(1))]),
        ),
        (
            good(),
            column(vec![(0, V::Float(f64::INFINITY)), (2, V::Int(1))]),
        ),
        (good(), column(vec![(0, V::Int(i64::MAX)), (2, V::Int(1))])),
        (StepValue::Scalar(V::Int(1)), good()),
    ] {
        let mut vars = StepVariables::default();
        vars.set_value("labels", labels);
        vars.set_value("values", values);
        vars.set_scalar("output", V::Int(42));
        assert!(transform(&selection, &mut vars, "sum", &mut Context::new()).is_err());
        assert_eq!(vars.scalar("output").unwrap(), &V::Int(42));
    }
    let mut vars = StepVariables::default();
    vars.set_value("labels", StepValue::NodeMap(HashMap::new()));
    vars.set_value("values", StepValue::NodeMap(HashMap::new()));
    transform(&selection, &mut vars, "count", &mut Context::new()).unwrap();
    assert!(vars.node_map("output").unwrap().is_empty());
    vars.set_scalar("output", V::Int(42));
    let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
    assert!(transform(&selection, &mut vars, "count", &mut ctx).is_err());
    assert_eq!(vars.scalar("output").unwrap(), &V::Int(42));
}
