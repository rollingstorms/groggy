//! Native entity conversions retain selected sources rather than rebuilding live IDs.
use groggy::{
    entities::{Edge, EntityEdge, EntityNode, MetaEdge, Node},
    ownership::OwnerCell,
    traits::{EdgeOperations, NodeOperations},
    types::EntityId,
    AttrValue as V, Graph,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

fn edges(owner: &Arc<OwnerCell<Graph>>, id: usize) -> Vec<Box<dyn EdgeOperations>> {
    vec![
        Box::new(Edge::new(id, owner.clone()).unwrap()),
        Box::new(MetaEdge::new(id, owner.clone()).unwrap()),
        Box::new(EntityEdge::new(id, owner.clone())),
    ]
}
fn nodes(owner: &Arc<OwnerCell<Graph>>, id: usize) -> Vec<Box<dyn NodeOperations>> {
    vec![
        Box::new(Node::new(id, owner.clone()).unwrap()),
        Box::new(EntityNode::new(id, owner.clone())),
    ]
}

#[test]
fn edge_subgraphs_keep_exact_captured_endpoints_values_and_checked_writes() {
    for directed in [false, true] {
        let mut graph = if directed {
            Graph::new_directed()
        } else {
            Graph::new()
        };
        graph.add_nodes(3).unwrap();
        let edge = graph.add_edge(0, 1).unwrap();
        graph.add_edge(0, 1).unwrap();
        graph
            .set_edge_attr(edge, "weight".into(), V::Float64(2.5))
            .unwrap();
        let owner = graph.into_shared();
        let head = owner.borrow().current_state_id();
        let handles = edges(&owner, edge);
        let captures: Vec<_> = handles
            .iter()
            .map(|edge| edge.as_subgraph().unwrap())
            .collect();
        assert_eq!(owner.borrow().current_state_id(), head);
        for view in &captures {
            assert_eq!(view.node_set(), &HashSet::from([0, 1]));
            assert_eq!(view.edge_set(), &HashSet::from([edge]));
            assert!(view.captured_view().is_some());
            assert_eq!(
                view.get_edge_attribute(edge, &"weight".into()).unwrap(),
                Some(V::Float64(2.5))
            );
        }
        captures[0]
            .set_edge_attrs(HashMap::from([(
                "weight".into(),
                vec![(edge, V::Float64(3.5))],
            )]))
            .unwrap();
        assert_eq!(owner.borrow().current_state_id(), head + 1);
        assert_eq!(
            captures[0]
                .get_edge_attribute(edge, &"weight".into())
                .unwrap(),
            Some(V::Float64(2.5))
        );
        assert!(captures[0]
            .set_edge_attrs(HashMap::from([(
                "weight".into(),
                vec![(edge, V::Float64(4.5))]
            )]))
            .is_err());
        owner.borrow_mut().set_edge_endpoints(edge, 2, 1).unwrap();
        owner.borrow_mut().remove_node(0).unwrap();
        let guard = owner.borrow_mut();
        for view in &captures {
            assert_eq!(
                view.captured_view().unwrap().edge_endpoints(edge).unwrap(),
                (0, 1)
            );
            assert_eq!(
                view.get_edge_attribute(edge, &"weight".into()).unwrap(),
                Some(V::Float64(2.5))
            );
        }
        drop(guard);
    }
}

#[test]
fn edge_conversion_handles_loops_and_rejects_unchecked_inactive_ids() {
    let mut graph = Graph::new();
    graph.add_node().unwrap();
    let edge = graph.add_edge(0, 0).unwrap();
    let owner = graph.into_shared();
    for handle in edges(&owner, edge) {
        let view = handle.as_subgraph().unwrap();
        assert_eq!(view.node_set(), &HashSet::from([0]));
        assert_eq!(view.edge_set(), &HashSet::from([edge]));
        assert!(view.captured_view().is_some());
    }
    let handles = edges(&owner, edge);
    owner.borrow_mut().remove_edge(edge).unwrap();
    let head = owner.borrow().current_state_id();
    for handle in handles {
        assert!(handle.as_subgraph().is_err());
    }
    assert!(EntityEdge::new(999, owner.clone()).as_subgraph().is_err());
    assert_eq!(owner.borrow().current_state_id(), head);
}

#[test]
fn parallel_edges_respect_direction_instances_revisions_and_loop_identity() {
    for directed in [false, true] {
        let mut graph = if directed {
            Graph::new_directed()
        } else {
            Graph::new()
        };
        graph.add_nodes(2).unwrap();
        let first = graph.add_edge(0, 1).unwrap();
        let same = graph.add_edge(0, 1).unwrap();
        let reverse = graph.add_edge(1, 0).unwrap();
        let loop_one = graph.add_edge(0, 0).unwrap();
        let loop_two = graph.add_edge(0, 0).unwrap();
        let owner = graph.into_shared();
        for handle in edges(&owner, first) {
            assert_eq!(
                handle.parallel_edges().unwrap(),
                if directed {
                    vec![same]
                } else {
                    vec![same, reverse]
                }
            );
            // connects is explicitly endpoint membership in either direction.
            assert!(handle.connects(1, 0).unwrap());
        }
        for handle in edges(&owner, loop_one) {
            assert_eq!(handle.parallel_edges().unwrap(), vec![loop_two]);
        }
        owner
            .borrow_mut()
            .set_edge_endpoints(reverse, 0, 1)
            .unwrap();
        for handle in edges(&owner, first) {
            assert_eq!(handle.parallel_edges().unwrap(), vec![same, reverse]);
        }
        owner.borrow_mut().remove_edge(same).unwrap();
        for handle in edges(&owner, first) {
            assert_eq!(handle.parallel_edges().unwrap(), vec![reverse]);
        }
    }
}

#[test]
fn ordinary_node_handles_expand_canonical_meta_references_from_the_pinned_revision() {
    let mut graph = Graph::new();
    graph.add_nodes(2).unwrap();
    graph.set_node_attr(0, "score".into(), V::Int(7)).unwrap();
    let group = graph
        .retain_group(&graph.view().unwrap(), "source".into())
        .unwrap();
    let meta = graph.create_meta_node(group).unwrap();
    let owner = graph.into_shared();
    let handles = nodes(&owner, meta);
    for handle in &handles {
        assert!(handle.is_meta_node());
        assert_eq!(handle.contained_entities().unwrap().len(), 2);
    }
    owner
        .borrow_mut()
        .set_node_attr(0, "score".into(), V::Int(70))
        .unwrap();
    owner.borrow_mut().remove_node(0).unwrap();
    for handle in &handles {
        let view = handle.expand_to_subgraph().unwrap().unwrap();
        assert!(view.captured_view().is_some());
        assert_eq!(
            view.get_node_attribute(0, &"score".into()).unwrap(),
            Some(V::Int(7))
        );
        let related = view.related_entities().unwrap();
        assert_eq!(related[0].entity_id(), EntityId::Node(0));
        let guard = owner.borrow_mut();
        assert_eq!(
            related[0].get_attribute(&"score".into()).unwrap(),
            Some(V::Int(7))
        );
        drop(guard);
    }
}

#[test]
fn legacy_alias_expansion_keeps_foreign_neighborhood_metadata_and_source() {
    let mut source = Graph::new_directed();
    source.add_nodes(2).unwrap();
    source.add_edge(0, 1).unwrap();
    source.set_node_attr(0, "score".into(), V::Int(7)).unwrap();
    let source_id = source.source_id();
    let mut graph = Graph::new();
    graph.add_node().unwrap();
    let group = graph
        .retain_group(&source.view().unwrap(), "neighborhood".into())
        .unwrap();
    graph
        .set_node_attr(0, "contained_subgraph".into(), V::SubgraphRef(group))
        .unwrap();
    graph
        .set_node_attr(0, "central_nodes".into(), V::NodeArray(vec![0, 0]))
        .unwrap();
    graph
        .set_node_attr(0, "expansion_hops".into(), V::SmallInt(2))
        .unwrap();
    let owner = graph.into_shared();
    drop(source);
    let canonical = Node::new(0, owner.clone())
        .unwrap()
        .expand_to_subgraph()
        .unwrap()
        .unwrap();
    assert_eq!(canonical.entity_type(), "subgraph");
    let compatibility = EntityNode::new(0, owner.clone())
        .expand_to_subgraph()
        .unwrap()
        .unwrap();
    assert_eq!(compatibility.entity_type(), "neighborhood");
    assert!(compatibility.summary().contains("hops=2"));
    for view in [&canonical, &compatibility] {
        assert_eq!(view.node_set(), &HashSet::from([0, 1]));
        assert_eq!(view.captured_view().unwrap().source_id(), source_id);
        assert!(view.captured_view().unwrap().is_directed());
        assert_eq!(
            view.get_node_attribute(0, &"score".into()).unwrap(),
            Some(V::Int(7))
        );
        assert!(view
            .set_node_attrs(HashMap::from([("score".into(), vec![(0, V::Int(99))])]))
            .is_err());
    }
    assert_eq!(compatibility.related_entities().unwrap().len(), 2); // duplicate centers
    assert_eq!(
        owner.borrow().get_node_attr(0, &"score".into()).unwrap(),
        None
    );
}

#[test]
fn expansion_preserves_absence_and_null_but_rejects_compact_missing_references() {
    let mut graph = Graph::new();
    graph.add_node().unwrap();
    let owner = graph.into_shared();
    let handles = nodes(&owner, 0);
    for handle in &handles {
        assert!(!handle.is_meta_node());
        assert!(handle.expand_to_subgraph().unwrap().is_none());
    }
    owner
        .borrow_mut()
        .set_node_attr(0, "contains_subgraph".into(), V::Null)
        .unwrap();
    for handle in &handles {
        assert!(handle.expand_to_subgraph().unwrap().is_none());
    }
    owner
        .borrow_mut()
        .set_node_attr(0, "contains_subgraph".into(), V::SmallInt(999))
        .unwrap();
    for handle in &handles {
        assert!(handle.is_meta_node());
        assert!(handle.expand_to_subgraph().is_err());
        assert!(handle.contained_entities().is_err());
    }
    owner.borrow_mut().remove_node(0).unwrap();
    for handle in &handles {
        assert!(handle.expand_to_subgraph().is_err());
    }
}

#[test]
fn canonical_reference_precedes_legacy_alias_and_null_does_not_mean_absent() {
    let mut source = Graph::new();
    source.add_node().unwrap();
    source.set_node_attr(0, "score".into(), V::Int(7)).unwrap();
    let primary = source.view().unwrap();
    source.set_node_attr(0, "score".into(), V::Int(9)).unwrap();
    let legacy = source.view().unwrap();
    let mut graph = Graph::new();
    graph.add_node().unwrap();
    let primary = graph.retain_group(&primary, "primary".into()).unwrap();
    let legacy = graph.retain_group(&legacy, "legacy".into()).unwrap();
    graph
        .set_node_attr(0, "contained_subgraph".into(), V::SubgraphRef(legacy))
        .unwrap();
    graph
        .set_node_attr(0, "contains_subgraph".into(), V::SubgraphRef(primary))
        .unwrap();
    let owner = graph.into_shared();
    let handles = nodes(&owner, 0);
    for handle in &handles {
        assert_eq!(
            handle
                .expand_to_subgraph()
                .unwrap()
                .unwrap()
                .get_node_attribute(0, &"score".into())
                .unwrap(),
            Some(V::Int(7))
        );
    }
    owner
        .borrow_mut()
        .set_node_attr(0, "contains_subgraph".into(), V::Null)
        .unwrap();
    for handle in &handles {
        assert!(!handle.is_meta_node());
        assert!(handle.expand_to_subgraph().unwrap().is_none());
    }
    owner
        .borrow_mut()
        .unset_node_attr(0, "contains_subgraph".into())
        .unwrap();
    for handle in &handles {
        assert!(handle.is_meta_node());
        assert_eq!(
            handle
                .expand_to_subgraph()
                .unwrap()
                .unwrap()
                .get_node_attribute(0, &"score".into())
                .unwrap(),
            Some(V::Int(9))
        );
    }
}
