use groggy::{
    subgraphs::{NeighborhoodSampler, NeighborhoodSubgraph},
    traits::{GraphEntity, NeighborhoodOperations, SubgraphOperations},
    AttrValue, Graph,
};
use std::collections::HashSet;

fn fixture(directed: bool) -> Graph {
    let mut graph = if directed {
        Graph::new_directed_manual()
    } else {
        Graph::new_manual()
    };
    graph.add_nodes(4).unwrap();
    graph
        .add_edges(&[(0, 1), (0, 1), (1, 2), (2, 0), (0, 0)])
        .unwrap();
    graph
        .set_node_attr(0, "score".into(), AttrValue::Int(7))
        .unwrap();
    graph
        .set_edge_attr(0, "cost".into(), AttrValue::Float64(1.5))
        .unwrap();
    graph.commit("base".into(), "test".into()).unwrap();
    graph
}

fn calls(graph: &mut Graph) -> Vec<NeighborhoodSubgraph> {
    vec![
        graph.neighborhood(0).unwrap(),
        graph
            .multi_neighborhood(&[0, 0])
            .unwrap()
            .neighborhoods
            .remove(0),
        graph.k_hop_neighborhood(0, 2).unwrap(),
        graph.unified_neighborhood(&[0, 1], 1).unwrap(),
    ]
}

#[test]
fn standalone_sampler_results_retain_real_properties_after_graph_drop() {
    for directed in [false, true] {
        let mut graph = fixture(directed);
        let results = calls(&mut graph);
        drop(graph);
        for result in results {
            assert!(result.frozen_view().is_some());
            assert_eq!(
                result.get_node_attribute(0, &"score".into()).unwrap(),
                Some(AttrValue::Int(7))
            );
            assert_eq!(
                result.get_edge_attribute(0, &"cost".into()).unwrap(),
                Some(AttrValue::Float64(1.5))
            );
            assert!(result.as_subgraph().execution_scope(true).is_err());
        }
    }
}

#[test]
fn sampler_outputs_pin_the_receiver_without_reborrowing_its_mutable_guard() {
    let owner = fixture(true).into_shared();
    let results = calls(&mut owner.borrow_mut());
    owner
        .borrow_mut()
        .set_node_attr(0, "score".into(), AttrValue::Int(9))
        .unwrap();
    owner.borrow_mut().remove_node(1).unwrap();
    let _writer = owner.borrow_mut();
    for result in results {
        assert_eq!(
            result.get_node_attribute(0, &"score".into()).unwrap(),
            Some(AttrValue::Int(7))
        );
        assert_eq!(
            result.get_edge_attribute(0, &"cost".into()).unwrap(),
            Some(AttrValue::Float64(1.5))
        );
        assert!(result.frozen_view().unwrap().contains_node(1));
    }
}

#[test]
fn every_seed_is_checked_before_sampler_statistics_or_partial_results() {
    let mut graph = fixture(true);
    for id in [usize::MAX, 3] {
        if id == 3 {
            graph.remove_node(id).unwrap();
        }
        let before = graph.neighborhood_statistics().total_neighborhoods;
        assert!(graph.neighborhood(id).is_err());
        assert!(graph.k_hop_neighborhood(id, 0).is_err());
        assert!(graph.k_hop_neighborhood(id, 2).is_err());
        assert!(graph.multi_neighborhood(&[0, id]).is_err());
        assert!(graph.unified_neighborhood(&[0, id], 0).is_err());
        assert_eq!(graph.neighborhood_statistics().total_neighborhoods, before);
    }
}

#[test]
fn sampler_metadata_ids_order_empty_and_zero_hop_contracts_remain_explicit() {
    let mut graph = fixture(true);
    let one = graph.neighborhood(0).unwrap();
    assert_eq!(one.node_set(), &HashSet::from([0, 1]));
    assert_eq!(one.edge_set(), &HashSet::from([0, 1, 4]));
    assert_eq!(one.hops(), 1);
    assert_eq!(
        graph.k_hop_neighborhood(0, 1).unwrap().entity_id(),
        one.entity_id()
    );
    let zero = graph.k_hop_neighborhood(0, 0).unwrap();
    assert_eq!(zero.entity_id(), groggy::types::EntityId::Neighborhood(1));
    assert_eq!(zero.edge_count(), 0);
    assert_eq!(
        graph.k_hop_neighborhood(0, 2).unwrap().entity_id(),
        groggy::types::EntityId::Neighborhood(2)
    );
    let unified = graph.unified_neighborhood(&[0, 0], 0).unwrap();
    assert_eq!(
        unified.entity_id(),
        groggy::types::EntityId::Neighborhood(3)
    );
    assert_eq!(unified.central_nodes(), &[0, 0]);
    assert_eq!(unified.edge_set(), &HashSet::from([4]));
    let multi = graph.multi_neighborhood(&[1, 0, 1]).unwrap();
    assert_eq!(multi.total_neighborhoods, 3);
    assert_eq!(multi.largest_neighborhood_size, 2);
    assert_eq!(
        multi
            .neighborhoods
            .iter()
            .map(|n| n.central_nodes()[0])
            .collect::<Vec<_>>(),
        vec![1, 0, 1]
    );
    for result in &multi.neighborhoods[1..] {
        assert!(std::ptr::eq(
            multi.neighborhoods[0]
                .frozen_view()
                .unwrap()
                .read_state()
                .snapshot(),
            result.frozen_view().unwrap().read_state().snapshot()
        ));
    }
    assert_eq!(
        graph.multi_neighborhood(&[]).unwrap().total_neighborhoods,
        0
    );
    assert_eq!(graph.unified_neighborhood(&[], 0).unwrap().node_count(), 0);
}

#[test]
fn raw_sampler_uses_supplied_values_and_checks_unknown_and_inactive_seeds() {
    let graph = fixture(false);
    let mut sampler = NeighborhoodSampler::new();
    let pool = graph.pool();
    let result = sampler
        .single_neighborhood(&pool, graph.space(), 0)
        .unwrap();
    assert_eq!(
        result.get_node_attribute(0, &"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    assert!(result.frozen_view().is_some());
    assert!(sampler
        .multi_neighborhood(&pool, graph.space(), &[0, usize::MAX])
        .is_err());
    assert_eq!(sampler.stats().total_neighborhoods, 1);
}

#[test]
fn captured_shared_neighborhoods_keep_explicit_checked_writeback() {
    let owner = fixture(true).into_shared();
    let result = owner.borrow_mut().neighborhood(0).unwrap();
    assert!(result.as_subgraph().execution_scope(true).is_ok());
    result
        .as_subgraph()
        .set_node_attribute_bulk(&"score".into(), AttrValue::Int(11))
        .unwrap();
    assert_eq!(
        owner.borrow().get_node_attr(0, &"score".into()).unwrap(),
        Some(AttrValue::Int(11))
    );
    assert_eq!(
        result.get_node_attribute(0, &"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    assert!(result
        .as_subgraph()
        .set_node_attribute_bulk(&"score".into(), AttrValue::Int(12))
        .is_err());
}

#[test]
fn raw_sampler_cannot_infer_write_authority_from_an_unrelated_attached_owner() {
    let graph = fixture(true);
    let foreign = fixture(true).into_shared();
    foreign
        .borrow_mut()
        .set_node_attr(0, "score".into(), AttrValue::Int(99))
        .unwrap();
    foreign
        .borrow_mut()
        .commit("foreign".into(), "test".into())
        .unwrap();
    let mut sampler = NeighborhoodSampler::new();
    sampler.set_graph_ref(&foreign);
    let result = sampler
        .single_neighborhood(&graph.pool(), graph.space(), 0)
        .unwrap();
    assert_eq!(
        result.frozen_view().unwrap().read_state().write_state_id(),
        None
    );
    assert_eq!(
        result.get_node_attribute(0, &"score".into()).unwrap(),
        Some(AttrValue::Int(7))
    );
    assert!(result.as_subgraph().execution_scope(true).is_err());
    assert!(result
        .as_subgraph()
        .set_node_attribute_bulk(&"score".into(), AttrValue::Int(12))
        .is_err());
    assert_eq!(
        foreign.borrow().get_node_attr(0, &"score".into()).unwrap(),
        Some(AttrValue::Int(99))
    );
}
