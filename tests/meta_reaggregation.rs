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
