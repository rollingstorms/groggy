//! Re-aggregation is one ordinary bulk update against a retained source revision.
use groggy::{
    ownership::OwnerCell,
    subgraphs::{composer::MetaNodePlan, hierarchical::AggregationFunction, MetaNode, Subgraph},
    AttrValue as V, Graph,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

fn fixture(manual: bool) -> (Arc<OwnerCell<Graph>>, MetaNode) {
    let mut graph = if manual {
        Graph::new_manual()
    } else {
        Graph::new()
    };
    graph
        .add_nodes_with_attrs(vec![
            HashMap::from([("x".into(), V::Int(2)), ("y".into(), V::Int(4))]),
            HashMap::from([("x".into(), V::Int(3)), ("y".into(), V::Int(6))]),
        ])
        .unwrap();
    graph.commit("source".into(), "test".into()).unwrap();
    let owner = Arc::new(OwnerCell::new(graph));
    let nodes = HashSet::from([0, 1]);
    let source = Subgraph::new(owner.clone(), nodes.clone(), HashSet::new(), "test".into())
        .freeze()
        .unwrap();
    let meta = MetaNodePlan::new(nodes, HashSet::new())
        .add_to_graph(&source)
        .unwrap();
    owner
        .borrow_mut()
        .commit("meta".into(), "test".into())
        .unwrap();
    let meta = MetaNode::new(meta.id(), owner.clone()).unwrap();
    (owner, meta)
}

#[test]
fn reaggregation_publishes_all_outputs_once_and_retains_prior_reads() {
    for manual in [false, true] {
        let (owner, meta) = fixture(manual);
        // Re-aggregation reads the retained source, not later edits to the subnodes.
        owner
            .borrow_mut()
            .set_node_attr(0, "x".into(), V::Int(100))
            .unwrap();
        owner
            .borrow_mut()
            .commit("edit".into(), "test".into())
            .unwrap();
        let prior = owner.borrow().read_view().unwrap();
        let before = owner.borrow().current_state_id();
        meta.re_aggregate(HashMap::from([
            ("x".into(), AggregationFunction::Sum),
            ("y".into(), AggregationFunction::Count),
        ]))
        .unwrap();
        assert_eq!(
            owner.borrow().current_state_id(),
            before + u64::from(!manual)
        );
        assert_eq!(owner.borrow().has_uncommitted_changes(), manual);
        assert_eq!(
            owner
                .borrow()
                .get_node_attr(meta.node_id(), &"x".into())
                .unwrap(),
            Some(V::Int(5))
        );
        assert_eq!(
            owner
                .borrow()
                .get_node_attr(meta.node_id(), &"y".into())
                .unwrap(),
            Some(V::Int(2))
        );
        assert_eq!(prior.node_attr(meta.node_id(), &"x".into()).unwrap(), None);
        assert_eq!(prior.node_attr(meta.node_id(), &"y".into()).unwrap(), None);
        if manual {
            owner
                .borrow_mut()
                .commit("aggregate".into(), "test".into())
                .unwrap();
        }
        assert_eq!(owner.borrow().current_state_id(), before + 1);
    }
}

#[test]
fn invalid_destination_rejects_every_output_and_preserves_pending_work() {
    for manual in [false, true] {
        let (owner, meta) = fixture(manual);
        if manual {
            owner
                .borrow_mut()
                .set_node_attr(0, "keep".into(), V::Int(8))
                .unwrap();
        }
        let before = owner.borrow().current_state_id();
        assert!(meta
            .re_aggregate(HashMap::from([
                ("x".into(), AggregationFunction::Sum),
                // System identity is present on retained source nodes but cannot be overwritten.
                ("entity_type".into(), AggregationFunction::Count),
            ]))
            .is_err());
        let graph = owner.borrow();
        assert_eq!(graph.current_state_id(), before);
        assert_eq!(graph.has_uncommitted_changes(), manual);
        assert_eq!(
            graph.get_node_attr(meta.node_id(), &"x".into()).unwrap(),
            None
        );
        assert_eq!(
            graph
                .get_node_attr(meta.node_id(), &"entity_type".into())
                .unwrap(),
            Some(V::Text("meta".into()))
        );
        if manual {
            assert_eq!(
                graph.get_node_attr(0, &"keep".into()).unwrap(),
                Some(V::Int(8))
            );
        }
    }
}

#[test]
fn empty_or_absent_aggregation_outputs_do_not_publish() {
    for manual in [false, true] {
        let (owner, meta) = fixture(manual);
        let before = owner.borrow().current_state_id();
        meta.re_aggregate(HashMap::new()).unwrap();
        meta.re_aggregate(HashMap::from([(
            "absent".into(),
            AggregationFunction::Count,
        )]))
        .unwrap();
        assert_eq!(owner.borrow().current_state_id(), before);
        assert!(!owner.borrow().has_uncommitted_changes());
    }
}

#[test]
fn value_count_uses_non_null_observations_in_both_array_adapters_and_tables() {
    use groggy::storage::{
        array::{base::BaseArray as ColumnArray, BaseArray},
        table::{BaseTable, Table, TableArray},
    };
    for values in [
        vec![],
        vec![V::Null, V::Null],
        vec![V::Null, V::Int(3)],
        vec![
            V::Bool(false),
            V::Text(String::new()),
            V::IntVec(vec![]),
            V::SmallInt(0),
            V::Float64(f64::NAN),
            V::Float(f32::INFINITY),
            V::Null,
        ],
    ] {
        let expected = values.iter().filter(|v| !matches!(v, V::Null)).count();
        assert_eq!(BaseArray::new(values.clone()).count(), expected);
        assert_eq!(
            ColumnArray::from_attr_values(values.clone()).count(),
            expected
        );
        assert_eq!(
            AggregationFunction::Count.aggregate(&values).unwrap(),
            V::Int(expected as i64)
        );
        let table = BaseTable::with_column_order(
            HashMap::from([("x".into(), BaseArray::new(values))]),
            vec!["x".into()],
        )
        .unwrap();
        let counts = TableArray::from_tables(vec![table]).count().unwrap();
        assert_eq!(
            counts.column("x").unwrap().data(),
            &vec![V::Int(expected as i64)]
        );
    }
    // The empty identity correction is specific to Count.
    assert_eq!(AggregationFunction::First.aggregate(&[]).unwrap(), V::Null);
    assert_eq!(AggregationFunction::Sum.aggregate(&[]).unwrap(), V::Null);
}

fn nullable_fixture(manual: bool) -> (Arc<OwnerCell<Graph>>, usize) {
    let mut graph = if manual {
        Graph::new_manual()
    } else {
        Graph::new()
    };
    graph
        .add_nodes_with_attrs(vec![
            HashMap::from([("value".into(), V::Null), ("all_null".into(), V::Null)]),
            HashMap::from([("value".into(), V::Int(3)), ("all_null".into(), V::Null)]),
            HashMap::new(),
        ])
        .unwrap();
    graph
        .commit("nullable source".into(), "test".into())
        .unwrap();
    let owner = Arc::new(OwnerCell::new(graph));
    let nodes = HashSet::from([0, 1, 2]);
    let source = Subgraph::new(
        owner.clone(),
        nodes.clone(),
        HashSet::new(),
        "nullable".into(),
    )
    .freeze()
    .unwrap();
    let meta = MetaNodePlan::new(nodes, HashSet::new())
        .add_to_graph(&source)
        .unwrap()
        .id();
    owner
        .borrow_mut()
        .commit("meta".into(), "test".into())
        .unwrap();
    (owner, meta)
}

#[test]
fn nullable_reaggregation_preserves_retained_source_and_atomic_publication_on_both_wrappers() {
    use groggy::traits::MetaNodeOperations;
    for manual in [false, true] {
        for typed in [false, true] {
            let (owner, id) = nullable_fixture(manual);
            owner
                .borrow_mut()
                .set_node_attr(0, "value".into(), V::Int(100))
                .unwrap();
            owner
                .borrow_mut()
                .commit("later source edit".into(), "test".into())
                .unwrap();
            let before = owner.borrow().current_state_id();
            let prior = owner.borrow().read_view().unwrap();
            if typed {
                MetaNode::new(id, owner.clone())
                    .unwrap()
                    .re_aggregate(HashMap::from([
                        ("value".into(), AggregationFunction::Count),
                        ("all_null".into(), AggregationFunction::Count),
                        ("absent".into(), AggregationFunction::Count),
                    ]))
                    .unwrap();
            } else {
                groggy::entities::MetaNode::new(id, owner.clone())
                    .unwrap()
                    .re_aggregate(HashMap::from([
                        ("value".into(), "count".into()),
                        ("all_null".into(), "count".into()),
                        ("absent".into(), "count".into()),
                    ]))
                    .unwrap();
            }
            assert_eq!(
                owner.borrow().current_state_id(),
                before + u64::from(!manual)
            );
            assert_eq!(owner.borrow().has_uncommitted_changes(), manual);
            for (name, expected) in [
                ("value", Some(V::Int(1))),
                ("all_null", Some(V::Int(0))),
                ("absent", None),
            ] {
                assert_eq!(
                    owner.borrow().get_node_attr(id, &name.into()).unwrap(),
                    expected
                );
                assert_eq!(prior.node_attr(id, &name.into()).unwrap(), None);
            }
            if manual {
                owner
                    .borrow_mut()
                    .commit("count".into(), "test".into())
                    .unwrap();
            }
            assert_eq!(owner.borrow().current_state_id(), before + 1);
            let restored = owner.borrow().prepare_archive().unwrap().restore().unwrap();
            assert_eq!(
                restored.get_node_attr(id, &"value".into()).unwrap(),
                Some(V::Int(1))
            );
            assert_eq!(
                restored.get_node_attr(id, &"all_null".into()).unwrap(),
                Some(V::Int(0))
            );
        }
    }
}

#[test]
fn composition_counts_selected_nodes_and_edge_row_count_retains_its_separate_contract() {
    use groggy::traits::{subgraph_operations::EdgeAggregationFunction, SubgraphOperations};
    let (owner, _) = nullable_fixture(false);
    let nodes = HashSet::from([0, 1, 2]);
    let source = Subgraph::new(owner.clone(), nodes.clone(), HashSet::new(), "rows".into())
        .freeze()
        .unwrap();
    assert_eq!(
        source
            .aggregate_attribute_with_defaults("value", "count", &HashMap::new())
            .unwrap(),
        V::Int(3)
    );
    let meta = MetaNodePlan::new(nodes, HashSet::new())
        .with_node_agg("size".into(), "count".into(), None)
        .add_to_graph(&source)
        .unwrap();
    assert_eq!(
        owner
            .borrow()
            .get_node_attr(meta.id(), &"size".into())
            .unwrap(),
        Some(V::Int(3))
    );
    assert_eq!(
        EdgeAggregationFunction::Count
            .aggregate(&[V::Null, V::Int(3)])
            .unwrap(),
        V::Int(2)
    );
}

#[test]
fn corrected_count_results_survive_journal_reopen_and_backup() {
    let (owner, id) = nullable_fixture(false);
    MetaNode::new(id, owner.clone())
        .unwrap()
        .re_aggregate(HashMap::from([
            ("value".into(), AggregationFunction::Count),
            ("all_null".into(), AggregationFunction::Count),
        ]))
        .unwrap();
    let head = owner.borrow().current_state_id();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("counts.ggj");
    let backup = folder.path().join("counts-backup.ggj");
    let mut store = groggy::DurableGraph::create_from_graph(&path, &owner.borrow(), None).unwrap();
    store.backup(&backup).unwrap();
    drop(store);
    for file in [&path, &backup] {
        let reopened = groggy::DurableGraph::open(file).unwrap();
        assert_eq!(reopened.graph().unwrap().current_state_id(), head);
        assert_eq!(
            reopened
                .graph()
                .unwrap()
                .get_node_attr(id, &"value".into())
                .unwrap(),
            Some(V::Int(1))
        );
        assert_eq!(
            reopened
                .graph()
                .unwrap()
                .get_node_attr(id, &"all_null".into())
                .unwrap(),
            Some(V::Int(0))
        );
    }
}
