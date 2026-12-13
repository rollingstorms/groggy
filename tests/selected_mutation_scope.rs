//! Every selection write boundary constrains targets, including live native scopes.
use groggy::{
    ownership::OwnerCell,
    subgraphs::{ComponentSubgraph, FilteredSubgraph, NeighborhoodSubgraph, Subgraph},
    traits::{filter_operations::FilterCriteria, SubgraphOperations},
    AttrValue, Graph,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

fn fixture(manual: bool) -> Arc<OwnerCell<Graph>> {
    let mut graph = if manual {
        Graph::new_manual()
    } else {
        Graph::new()
    };
    graph.add_nodes(4).unwrap();
    graph.add_edges(&[(0, 1), (0, 1), (2, 3)]).unwrap();
    graph.commit("fixture".into(), "test".into()).unwrap();
    Arc::new(OwnerCell::new(graph))
}

fn selection(
    owner: &Arc<OwnerCell<Graph>>,
    kind: usize,
    frozen: bool,
) -> Box<dyn SubgraphOperations> {
    let nodes = HashSet::from([0, 1]);
    let edges = HashSet::from([0]);
    match kind {
        0 => {
            let scope = Subgraph::new(owner.clone(), nodes, edges, "test".into());
            Box::new(if frozen {
                scope.freeze().unwrap()
            } else {
                scope
            })
        }
        1 => {
            let scope = FilteredSubgraph::new(
                owner.clone(),
                nodes,
                edges,
                FilterCriteria::And(vec![]),
                4,
                3,
            );
            Box::new(if frozen {
                scope.freeze().unwrap()
            } else {
                scope
            })
        }
        2 => {
            let scope = ComponentSubgraph::new(owner.clone(), nodes, edges, 0, true, 1);
            Box::new(if frozen {
                scope.freeze().unwrap()
            } else {
                scope
            })
        }
        _ => {
            let scope = NeighborhoodSubgraph::new(owner.clone(), vec![0], 1, nodes, edges);
            Box::new(if frozen {
                scope.freeze().unwrap()
            } else {
                scope
            })
        }
    }
}

#[test]
fn mixed_outside_targets_reject_before_any_selected_or_owner_write() {
    for manual in [false, true] {
        for frozen in [false, true] {
            for kind in 0..4 {
                let owner = fixture(manual);
                let scope = selection(&owner, kind, frozen);
                let before = owner.borrow().current_state_id();
                let writes = vec![(0, AttrValue::Int(7)), (2, AttrValue::Int(9))];
                assert!(
                    scope
                        .set_node_attrs(HashMap::from([("x".into(), writes.clone())]))
                        .is_err(),
                    "node map escaped kind={kind}, manual={manual}, frozen={frozen}"
                );
                assert!(
                    scope.set_node_attr_column("x".into(), writes).is_err(),
                    "node column escaped kind={kind}, manual={manual}, frozen={frozen}"
                );
                // Edge 1 is a parallel edge with both endpoints inside the node set,
                // but it is not part of this selection's edge identity domain.
                assert!(
                    scope
                        .set_edge_attrs(HashMap::from([(
                            "x".into(),
                            vec![(0, AttrValue::Int(3)), (1, AttrValue::Int(5))]
                        )]))
                        .is_err(),
                    "edge map escaped kind={kind}, manual={manual}, frozen={frozen}"
                );
                let graph = owner.borrow();
                assert_eq!(graph.current_state_id(), before);
                assert!(!graph.has_uncommitted_changes());
                for id in 0..4 {
                    assert_eq!(graph.get_node_attr(id, &"x".into()).unwrap(), None);
                }
                for id in 0..3 {
                    assert_eq!(graph.get_edge_attr(id, &"x".into()).unwrap(), None);
                }
            }
        }
    }
}

#[test]
fn selected_bulk_writes_accept_once_or_remain_explicit_manual_work() {
    for manual in [false, true] {
        for frozen in [false, true] {
            for kind in 0..4 {
                for route in 0..3 {
                    let owner = fixture(manual);
                    let scope = selection(&owner, kind, frozen);
                    let retained = owner.borrow().read_view().unwrap();
                    let before = owner.borrow().current_state_id();
                    let values = vec![(0, AttrValue::Int(7)), (1, AttrValue::Int(9))];
                    match route {
                        0 => scope
                            .set_node_attrs(HashMap::from([("x".into(), values)]))
                            .unwrap(),
                        1 => scope.set_node_attr_column("x".into(), values).unwrap(),
                        _ => scope
                            .set_edge_attrs(HashMap::from([(
                                "x".into(),
                                vec![(0, AttrValue::Int(3))],
                            )]))
                            .unwrap(),
                    }
                    assert_eq!(
                        owner.borrow().current_state_id(),
                        before + u64::from(!manual)
                    );
                    assert_eq!(owner.borrow().has_uncommitted_changes(), manual);
                    assert_eq!(retained.node_attr(0, &"x".into()).unwrap(), None);
                    assert_eq!(retained.edge_attr(0, &"x".into()).unwrap(), None);
                    if frozen {
                        assert_eq!(scope.get_node_attribute(0, &"x".into()).unwrap(), None);
                        assert_eq!(scope.get_edge_attribute(0, &"x".into()).unwrap(), None);
                    }
                    if manual {
                        owner
                            .borrow_mut()
                            .commit("update".into(), "test".into())
                            .unwrap();
                        assert_eq!(owner.borrow().current_state_id(), before + 1);
                    }
                    let graph = owner.borrow();
                    assert_eq!(graph.get_node_attr(2, &"x".into()).unwrap(), None);
                    assert_eq!(graph.get_edge_attr(1, &"x".into()).unwrap(), None);
                    if route == 2 {
                        assert_eq!(
                            graph.get_edge_attr(0, &"x".into()).unwrap(),
                            Some(AttrValue::Int(3))
                        );
                    } else {
                        assert_eq!(
                            graph.get_node_attr(1, &"x".into()).unwrap(),
                            Some(AttrValue::Int(9))
                        );
                    }
                }
            }
        }
    }
}
