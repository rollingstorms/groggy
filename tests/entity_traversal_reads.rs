use groggy::{
    entities::{EntityNode, Node},
    ownership::OwnerCell,
    query::{traversal::TraversalEngine, PathFindingOptions},
    traits::{GraphEntity, NodeOperations},
    AttrValue, Graph,
};
use std::{collections::HashSet, sync::Arc};

fn owner(directed: bool) -> (Arc<OwnerCell<Graph>>, [usize; 4], Vec<usize>) {
    let mut g = if directed {
        Graph::new_directed_manual()
    } else {
        Graph::new_manual()
    };
    let a = g.add_node().unwrap();
    let b = g.add_node().unwrap();
    let c = g.add_node().unwrap();
    let isolated = g.add_node().unwrap();
    let ab = g.add_edge(a, b).unwrap();
    let parallel = g.add_edge(a, b).unwrap();
    let bc = g.add_edge(b, c).unwrap();
    let back = g.add_edge(c, a).unwrap();
    let loop_b = g.add_edge(b, b).unwrap();
    g.set_node_attr(b, "version".into(), AttrValue::Int(1))
        .unwrap();
    g.set_edge_attr(ab, "weight".into(), AttrValue::Float64(1.5))
        .unwrap();
    g.commit("base".into(), "test".into()).unwrap();
    (
        Arc::new(OwnerCell::new(g)),
        [a, b, c, isolated],
        vec![ab, parallel, bc, back, loop_b],
    )
}
fn handles(owner: &Arc<OwnerCell<Graph>>, id: usize) -> Vec<Box<dyn NodeOperations>> {
    vec![
        Box::new(Node::new(id, owner.clone()).unwrap()),
        Box::new(EntityNode::new(id, owner.clone())),
    ]
}
#[test]
fn entity_neighborhoods_are_pinned_induced_selections_with_legacy_metadata() {
    for directed in [false, true] {
        let (owner, [a, b, c, _], edges) = owner(directed);
        let nodes = handles(&owner, a);
        let expected_nodes: HashSet<_> = if directed {
            [a, b].into_iter().collect()
        } else {
            [a, b, c].into_iter().collect()
        };
        let expected_edges: HashSet<_> = if directed {
            [edges[0], edges[1], edges[4]].into_iter().collect()
        } else {
            edges.iter().copied().collect()
        };
        let results: Vec<_> = nodes.iter().map(|n| n.neighborhood(1).unwrap()).collect();
        for result in &results {
            assert_eq!(result.node_set(), &expected_nodes);
            assert_eq!(result.edge_set(), &expected_edges);
            assert_eq!(result.entity_type(), "neighborhood");
            assert_eq!(result.entity_id(), groggy::types::EntityId::Neighborhood(3));
            assert!(result.frozen_view().is_some());
        }
        owner
            .borrow_mut()
            .set_node_attr(b, "version".into(), AttrValue::Int(2))
            .unwrap();
        owner.borrow_mut().remove_node(b).unwrap();
        for result in &results {
            assert_eq!(
                result.get_node_attribute(b, &"version".into()).unwrap(),
                Some(AttrValue::Int(1))
            );
            assert_eq!(
                result
                    .get_edge_attribute(edges[0], &"weight".into())
                    .unwrap(),
                Some(AttrValue::Float64(1.5))
            );
        }
    }
}
#[test]
fn entity_paths_preserve_search_ties_target_order_duplicates_and_retained_values() {
    for directed in [false, true] {
        let (owner, [a, b, c, isolated], _) = owner(directed);
        let nodes = handles(&owner, a);
        let targets = [c, b, c, isolated, a];
        owner
            .borrow_mut()
            .create_branch("read-base".into())
            .unwrap();
        let expected = {
            let g = owner.borrow();
            let mut engine = TraversalEngine::new();
            targets
                .iter()
                .filter_map(|&t| {
                    engine
                        .shortest_path(&g.pool(), g.space(), a, t, PathFindingOptions::default())
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let results: Vec<_> = nodes
            .iter()
            .map(|n| n.shortest_paths(&targets).unwrap())
            .collect();
        for paths in &results {
            assert_eq!(paths.len(), expected.len());
            assert!(std::ptr::eq(
                paths[0].frozen_view().unwrap().read_state().snapshot(),
                paths
                    .last()
                    .unwrap()
                    .frozen_view()
                    .unwrap()
                    .read_state()
                    .snapshot(),
            ));
            for (path, raw) in paths.iter().zip(&expected) {
                assert_eq!(path.node_set(), &raw.nodes.iter().copied().collect());
                assert_eq!(path.edge_set(), &raw.edges.iter().copied().collect());
                assert!(path.frozen_view().is_some());
                let reference = groggy::subgraphs::Subgraph::new(
                    owner.clone(),
                    path.node_set().clone(),
                    path.edge_set().clone(),
                    format!("path_{a}_{}", *raw.nodes.last().unwrap()),
                );
                assert_eq!(path.entity_id(), reference.entity_id());
            }
        }
        owner
            .borrow_mut()
            .set_node_attr(b, "version".into(), AttrValue::Int(9))
            .unwrap();
        owner.borrow_mut().remove_node(b).unwrap();
        for paths in &results {
            let path = &paths[1];
            assert_eq!(
                path.get_node_attribute(b, &"version".into()).unwrap(),
                Some(AttrValue::Int(1))
            );
        }
        for node in &nodes {
            assert!(node.shortest_paths(&[b]).is_err());
        }
        owner
            .borrow_mut()
            .commit("changed".into(), "test".into())
            .unwrap();
        owner
            .borrow_mut()
            .checkout_branch("read-base".into())
            .unwrap();
        for node in &nodes {
            let refreshed = node.shortest_paths(&[b]).unwrap();
            assert_eq!(
                refreshed[0]
                    .get_node_attribute(b, &"version".into())
                    .unwrap(),
                Some(AttrValue::Int(1))
            );
        }
    }
}
#[test]
fn entity_traversals_work_under_shared_owner_reads_without_publishing() {
    let (owner, [a, b, _, _], _) = owner(true);
    let nodes = handles(&owner, a);
    let before = owner.borrow().view_revision();
    let shared = owner.borrow();
    for node in &nodes {
        assert_eq!(
            node.neighborhood(0).unwrap().node_set(),
            &HashSet::from([a])
        );
        assert_eq!(node.shortest_paths(&[b]).unwrap().len(), 1);
        assert!(node.shortest_paths(&[]).unwrap().is_empty());
    }
    assert!(shared.view_revision_is_current(&before));
}
#[test]
fn entity_traversal_preflight_rejects_inactive_and_missing_ids_even_for_empty_requests() {
    let (owner, [a, b, _, _], _) = owner(false);
    let nodes = handles(&owner, a);
    for node in &nodes {
        assert!(node.shortest_paths(&[b, usize::MAX]).is_err());
    }
    let ghost = EntityNode::new(usize::MAX, owner.clone());
    assert!(ghost.neighborhood(0).is_err());
    assert!(ghost.shortest_paths(&[]).is_err());
    owner.borrow_mut().remove_node(a).unwrap();
    for node in &nodes {
        assert!(node.neighborhood(0).is_err());
        assert!(node.shortest_paths(&[]).is_err());
    }
}
