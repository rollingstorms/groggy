use groggy::{
    subgraphs::{ComponentSubgraph, FilteredSubgraph, NeighborhoodSubgraph, Subgraph},
    traits::{FilterCriteria, GraphEntity},
    AttrValue, Graph,
};
use std::collections::HashSet;

fn fixture() -> std::sync::Arc<groggy::ownership::OwnerCell<Graph>> {
    let mut graph = Graph::new_directed_manual();
    graph.add_nodes(4).unwrap();
    graph
        .add_edges(&[(0, 1), (0, 1), (0, 0), (0, 2), (1, 3)])
        .unwrap();
    graph
        .set_node_attr(0, "score".into(), AttrValue::Int(7))
        .unwrap();
    graph
        .set_node_attr(1, "score".into(), AttrValue::Null)
        .unwrap();
    graph.commit("base".into(), "test".into()).unwrap();
    graph.into_shared()
}

fn selections(
    owner: &std::sync::Arc<groggy::ownership::OwnerCell<Graph>>,
    frozen: bool,
) -> Vec<Box<dyn GraphEntity>> {
    let nodes = HashSet::from([0, 1]);
    let edges = HashSet::from([0, 1, 2]);
    let basic = Subgraph::new(
        owner.clone(),
        nodes.clone(),
        edges.clone(),
        "selected".into(),
    );
    let component = ComponentSubgraph::new(owner.clone(), nodes.clone(), edges.clone(), 0, true, 1);
    let filtered = FilteredSubgraph::new(
        owner.clone(),
        nodes,
        edges,
        FilterCriteria::NodeDegreeRange {
            min: 0,
            max: usize::MAX,
        },
        4,
        5,
    );
    if frozen {
        vec![
            Box::new(basic.freeze().unwrap()),
            Box::new(component.freeze().unwrap()),
            Box::new(filtered.freeze().unwrap()),
        ]
    } else {
        vec![Box::new(basic), Box::new(component), Box::new(filtered)]
    }
}
fn ids(entities: &[Box<dyn GraphEntity>]) -> Vec<usize> {
    entities
        .iter()
        .map(|e| match e.entity_id() {
            groggy::types::EntityId::Node(id) => id,
            _ => panic!("expected node"),
        })
        .collect()
}

#[test]
fn selected_related_entities_are_complete_ordered_and_keep_null_absence() {
    let owner = fixture();
    for frozen in [false, true] {
        for selection in selections(&owner, frozen) {
            let related = selection.related_entities().unwrap();
            assert_eq!(ids(&related), vec![0, 1]);
            assert_eq!(selection.relation_count(), 2);
            assert_eq!(
                related[0].get_attribute(&"score".into()).unwrap(),
                Some(AttrValue::Int(7))
            );
            assert_eq!(
                related[1].get_attribute(&"score".into()).unwrap(),
                Some(AttrValue::Null)
            );
            assert_eq!(related[0].get_attribute(&"absent".into()).unwrap(), None);
        }
    }
}

#[test]
fn frozen_related_handles_and_recursive_neighbors_keep_selected_source() {
    let owner = fixture();
    let parents = selections(&owner, true);
    let handles: Vec<_> = parents
        .iter()
        .map(|p| p.related_entities().unwrap())
        .collect();
    owner
        .borrow_mut()
        .set_node_attr(0, "score".into(), AttrValue::Int(99))
        .unwrap();
    owner.borrow_mut().remove_node(1).unwrap();
    let _writer = owner.borrow_mut();
    for related in handles {
        assert_eq!(ids(&related), vec![0, 1]);
        assert_eq!(
            related[0].get_attribute(&"score".into()).unwrap(),
            Some(AttrValue::Int(7))
        );
        assert!(related[1].is_active());
        assert_eq!(ids(&related[0].related_entities().unwrap()), vec![0, 1, 1]);
        assert!(related[1].related_entities().unwrap().is_empty());
        assert!(!related[0].summary().is_empty());
    }
}

#[test]
fn neighborhood_related_entities_preserve_center_order_and_duplicates() {
    let owner = fixture();
    let neighborhood = NeighborhoodSubgraph::new(
        owner.clone(),
        vec![1, 0, 1],
        1,
        HashSet::from([0, 1]),
        HashSet::from([0, 1, 2]),
    )
    .freeze()
    .unwrap();
    let related = neighborhood.related_entities().unwrap();
    assert_eq!(ids(&related), vec![1, 0, 1]);
    owner
        .borrow_mut()
        .set_node_attr(0, "score".into(), AttrValue::Int(99))
        .unwrap();
    assert_eq!(
        related[1].get_attribute(&"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
}

#[test]
fn connected_related_handles_remain_live_but_stale_selections_reject() {
    let owner = fixture();
    for parent in selections(&owner, false) {
        let related = parent.related_entities().unwrap();
        assert_eq!(ids(&related), vec![0, 1]);
        owner
            .borrow_mut()
            .set_node_attr(0, "score".into(), AttrValue::Int(11))
            .unwrap();
        assert_eq!(
            related[0].get_attribute(&"score".into()).unwrap(),
            Some(AttrValue::Int(11))
        );
    }
    let parents = selections(&owner, false);
    owner.borrow_mut().remove_node(1).unwrap();
    for parent in parents {
        assert!(parent.related_entities().is_err());
    }
}

#[test]
fn captured_related_setter_checks_source_and_keeps_old_reads() {
    for index in 0..3 {
        let owner = fixture();
        let parents = selections(&owner, true);
        let related = parents[index].related_entities().unwrap();
        let before = owner.borrow().current_state_id();
        related[0]
            .set_attribute("score".into(), AttrValue::Int(11))
            .unwrap();
        assert_eq!(owner.borrow().current_state_id(), before + 1);
        assert_eq!(
            related[0].get_attribute(&"score".into()).unwrap(),
            Some(AttrValue::Int(7))
        );
        assert_eq!(
            owner.borrow().get_node_attr(0, &"score".into()).unwrap(),
            Some(AttrValue::Int(11))
        );
        assert!(related[0]
            .set_attribute("score".into(), AttrValue::Int(12))
            .is_err());
    }
}

#[test]
fn standalone_neighborhood_related_values_survive_without_a_write_owner() {
    let mut graph = Graph::new_manual();
    graph.add_node().unwrap();
    graph
        .set_node_attr(0, "score".into(), AttrValue::Int(7))
        .unwrap();
    let related = graph.neighborhood(0).unwrap().related_entities().unwrap();
    drop(graph);
    assert_eq!(
        related[0].get_attribute(&"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    assert!(related[0]
        .set_attribute("score".into(), AttrValue::Int(11))
        .is_err());
}

#[test]
fn invalid_centers_and_empty_selections_have_explicit_results() {
    let owner = fixture();
    let selection = Subgraph::new(
        owner.clone(),
        HashSet::new(),
        HashSet::new(),
        "empty".into(),
    )
    .freeze()
    .unwrap();
    assert!(selection.related_entities().unwrap().is_empty());
    let invalid =
        NeighborhoodSubgraph::new(owner, vec![0, 99], 0, HashSet::from([0]), HashSet::new())
            .freeze()
            .unwrap();
    assert!(invalid.related_entities().is_err());
}

#[test]
fn related_membership_requires_the_fact_namespace_not_only_the_integer_id() {
    let owner = fixture();
    let foreign = fixture();
    let included = groggy::entities::Node::new(0, owner.clone()).unwrap();
    let unrelated = groggy::entities::Node::new(0, foreign).unwrap();
    for frozen in [false, true] {
        for parent in selections(&owner, frozen) {
            assert!(parent.contains_entity(&included));
            assert!(!parent.contains_entity(&unrelated));
        }
    }
    let parents = selections(&owner, true);
    let child = parents[0].related_entities().unwrap().remove(0);
    let _writer = owner.borrow_mut();
    assert!(parents[0].contains_entity(child.as_ref()));
}

#[test]
fn anonymous_raw_snapshots_do_not_infer_identity_from_an_attached_owner() {
    let first = fixture();
    let second = fixture();
    let mut sampler = groggy::subgraphs::NeighborhoodSampler::new();
    sampler.set_graph_ref(&first);
    let one = sampler
        .single_neighborhood(&first.borrow().pool(), first.borrow().space(), 0)
        .unwrap();
    let two = sampler
        .single_neighborhood(&second.borrow().pool(), second.borrow().space(), 0)
        .unwrap();
    let unrelated = two.related_entities().unwrap().remove(0);
    assert!(!one.contains_entity(unrelated.as_ref()));
    let same = one.related_entities().unwrap().remove(0);
    assert!(one.contains_entity(same.as_ref()));
}

#[test]
fn captured_related_writes_reject_same_head_branch_switches() {
    let owner = fixture();
    let parents = selections(&owner, true);
    let related = parents[0].related_entities().unwrap();
    let head = owner.borrow().current_state_id();
    owner.borrow_mut().create_branch("sibling".into()).unwrap();
    owner
        .borrow_mut()
        .checkout_branch("sibling".into())
        .unwrap();
    assert_eq!(owner.borrow().current_state_id(), head);
    assert!(related[0]
        .set_attribute("score".into(), AttrValue::Int(11))
        .is_err());
    assert_eq!(owner.borrow().current_state_id(), head);
    assert_eq!(
        owner.borrow().get_node_attr(0, &"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    assert_eq!(
        related[0].get_attribute(&"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
}
