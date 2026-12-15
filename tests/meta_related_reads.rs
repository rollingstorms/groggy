//! Composite entity readers preserve retained contents and propagate failed expansion.
use groggy::{
    entities::MetaNode,
    ownership::OwnerCell,
    subgraphs::MetaNode as HierarchicalMetaNode,
    traits::{GraphEntity, MetaNodeOperations},
    types::EntityId,
    AttrValue, Graph, NodeId,
};
use std::sync::Arc;

fn fixture() -> (Arc<OwnerCell<Graph>>, NodeId) {
    let mut graph = Graph::new();
    graph.add_nodes(2).unwrap();
    graph
        .set_node_attr(0, "score".into(), AttrValue::Int(7))
        .unwrap();
    let view = graph.view().unwrap().select_nodes(&[0]).unwrap();
    let group = graph.retain_group(&view, "source".into()).unwrap();
    let meta = graph.create_meta_node(group).unwrap();
    graph.add_edge(meta, 1).unwrap();
    (graph.into_shared(), meta)
}

#[test]
fn failed_expansion_rejects_related_result_instead_of_returning_neighbor_prefix() {
    let (owner, id) = fixture();
    owner
        .borrow_mut()
        .set_node_attr(id, "contains_subgraph".into(), AttrValue::Int(i64::MAX))
        .unwrap();
    let meta = MetaNode::new(id, owner.clone()).unwrap();
    assert!(meta.subgraph().is_err());
    assert!(
        meta.related_entities().is_err(),
        "A neighbor-only prefix is not the complete related result"
    );
    let hierarchical = HierarchicalMetaNode::new(id, owner).unwrap();
    assert!(hierarchical.related_entities().is_err());
}

#[test]
fn contained_related_nodes_keep_pinned_values_while_external_neighbors_remain_live() {
    let (owner, id) = fixture();
    let meta = MetaNode::new(id, owner.clone()).unwrap();
    owner
        .borrow_mut()
        .set_node_attr(0, "score".into(), AttrValue::Int(70))
        .unwrap();
    owner.borrow_mut().remove_node(0).unwrap();
    let related = meta.related_entities().unwrap();
    assert_eq!(related.len(), 2);
    assert_eq!(related[0].entity_id(), EntityId::Node(1));
    assert!(related[0].captured_view().is_none());
    assert_eq!(related[1].entity_id(), EntityId::Node(0));
    assert!(related[1].captured_view().is_some());
    assert_eq!(
        related[1].get_attribute(&"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    let guard = owner.borrow_mut();
    assert!(related[1].is_active());
    assert_eq!(
        related[1].get_attribute(&"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    drop(guard);
    let hierarchical = HierarchicalMetaNode::new(id, owner).unwrap();
    let retained = hierarchical.related_entities().unwrap();
    assert_eq!(retained.len(), 1);
    assert_eq!(retained[0].entity_id(), EntityId::Node(0));
    assert_eq!(
        retained[0].get_attribute(&"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
}

#[test]
fn absent_group_preserves_live_neighbor_fallback_and_parallel_occurrences() {
    let mut graph = Graph::new();
    graph.add_nodes(2).unwrap();
    graph.add_edge(0, 1).unwrap();
    graph.add_edge(0, 1).unwrap();
    let owner = graph.into_shared();
    let meta = MetaNode::new(0, owner.clone()).unwrap();
    assert!(meta.subgraph().unwrap().is_none());
    let related = meta.related_entities().unwrap();
    assert_eq!(related.len(), 2);
    for item in &related {
        assert_eq!(item.entity_id(), EntityId::Node(1));
    }
    let hierarchical = HierarchicalMetaNode::new(0, owner.clone()).unwrap();
    let related = hierarchical.related_entities().unwrap();
    assert_eq!(related.len(), 2);
    owner
        .borrow_mut()
        .set_node_attr(1, "score".into(), AttrValue::Int(8))
        .unwrap();
    for item in &related {
        assert!(item.captured_view().is_none());
        assert_eq!(
            item.get_attribute(&"score".into()).unwrap(),
            Some(AttrValue::Int(8))
        );
    }
    owner.borrow_mut().remove_node(1).unwrap();
    assert!(hierarchical.related_entities().unwrap().is_empty());
    owner.borrow_mut().remove_node(0).unwrap();
    assert!(hierarchical.related_entities().is_err());
    assert!(meta.related_entities().is_err());
}

#[test]
fn legacy_large_integer_group_references_retain_their_source() {
    let (owner, id) = fixture();
    let original = MetaNode::new(id, owner.clone()).unwrap();
    let group = original.contained_subgraph_id().unwrap();
    owner
        .borrow_mut()
        .set_node_attr(id, "contains_subgraph".into(), AttrValue::Int(group as i64))
        .unwrap();

    assert_eq!(original.contained_subgraph_id(), Some(group));
    let contents = original
        .subgraph()
        .unwrap()
        .expect("Valid legacy integer source must not disappear");
    assert_eq!(contents.related_entities().unwrap().len(), 1);
    let hierarchical = HierarchicalMetaNode::new(id, owner).unwrap();
    assert_eq!(hierarchical.contained_subgraph_id(), Some(group));
    assert_eq!(hierarchical.related_entities().unwrap().len(), 1);
}

#[test]
fn compact_integer_missing_group_is_an_error_instead_of_absent() {
    let (owner, id) = fixture();
    assert_ne!(
        MetaNode::new(id, owner.clone())
            .unwrap()
            .contained_subgraph_id(),
        Some(999)
    );
    owner
        .borrow_mut()
        .set_node_attr(id, "contains_subgraph".into(), AttrValue::SmallInt(999))
        .unwrap();
    let meta = MetaNode::new(id, owner.clone()).unwrap();
    assert_eq!(meta.contained_subgraph_id(), Some(999));
    assert!(meta.subgraph().is_err());
    assert!(meta.related_entities().is_err());
    let hierarchical = HierarchicalMetaNode::new(id, owner).unwrap();
    assert_eq!(hierarchical.contained_subgraph_id(), Some(999));
    assert!(hierarchical.related_entities().is_err());
}

#[test]
fn foreign_retained_contents_keep_identity_without_gaining_owner_write_authority() {
    let mut source = Graph::new();
    source.add_node().unwrap();
    source
        .set_node_attr(0, "score".into(), AttrValue::Int(7))
        .unwrap();
    let source_id = source.source_id();
    let mut graph = Graph::new();
    let group = graph
        .retain_group(&source.view().unwrap(), "foreign".into())
        .unwrap();
    let id = graph.create_meta_node(group).unwrap();
    graph
        .set_node_attr(id, "score".into(), AttrValue::Int(90))
        .unwrap();
    let owner = graph.into_shared();
    drop(source);
    let meta = MetaNode::new(id, owner.clone()).unwrap();
    let contents = meta.related_entities().unwrap();
    assert_eq!(contents.len(), 1);
    let node = &contents[0];
    assert_eq!(node.entity_id(), EntityId::Node(0));
    assert_eq!(node.captured_view().unwrap().source_id(), source_id);
    assert_eq!(
        node.get_attribute(&"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    let owner_view = groggy::subgraphs::Subgraph::full_view(owner.clone()).unwrap();
    assert!(!owner_view.contains_entity(node.as_ref()));
    let before = owner.borrow().current_state_id();
    assert!(node
        .set_attribute("score".into(), AttrValue::Int(99))
        .is_err());
    assert_eq!(owner.borrow().current_state_id(), before);
    assert_eq!(
        owner.borrow().get_node_attr(id, &"score".into()).unwrap(),
        Some(AttrValue::Int(90))
    );
}

#[test]
fn edge_related_adapters_share_current_ordered_endpoints_and_reject_inactive_edges() {
    for directed in [false, true] {
        let mut graph = if directed {
            Graph::new_directed()
        } else {
            Graph::new()
        };
        graph.add_nodes(3).unwrap();
        let edge = graph.add_edge(0, 1).unwrap();
        let owner = graph.into_shared();
        let handles: Vec<Box<dyn GraphEntity>> = vec![
            Box::new(groggy::entities::Edge::new(edge, owner.clone()).unwrap()),
            Box::new(groggy::entities::MetaEdge::new(edge, owner.clone()).unwrap()),
            Box::new(groggy::entities::EntityEdge::new(edge, owner.clone())),
        ];
        for endpoints in [[0, 1], [2, 2], [2, 1]] {
            owner
                .borrow_mut()
                .set_edge_endpoints(edge, endpoints[0], endpoints[1])
                .unwrap();
            for handle in &handles {
                let related = handle.related_entities().unwrap();
                assert_eq!(
                    related
                        .iter()
                        .map(|node| node.entity_id())
                        .collect::<Vec<_>>(),
                    endpoints.map(EntityId::Node)
                );
                assert!(related.iter().all(|node| node.captured_view().is_none()));
            }
        }
        owner.borrow_mut().remove_edge(edge).unwrap();
        for handle in &handles {
            assert!(handle.related_entities().is_err());
        }
    }
}
