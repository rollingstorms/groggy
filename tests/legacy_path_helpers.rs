use groggy::{
    algorithms::pathfinding::utils::{
        bfs_layers, collect_edge_weights, dijkstra, try_bfs_layers, try_collect_edge_weights,
        try_dijkstra,
    },
    subgraphs::Subgraph,
    types::GraphType,
    AttrValue as V, Graph,
};
use std::collections::HashSet;

#[test]
fn captured_weights_and_topology_survive_owner_changes_and_deletion() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        let mut graph = Graph::new_with_type(kind);
        let nodes = graph.add_nodes(3).unwrap();
        let edge = graph.add_edge(nodes[0], nodes[1]).unwrap();
        graph
            .set_edge_attr(edge, "w".into(), V::Float64(1.0000000001))
            .unwrap();
        let owner = graph.into_shared();
        let view = owner.borrow().read_view().unwrap();
        let selected = Subgraph::from_frozen_view(owner.clone(), view.clone(), "captured".into());
        owner
            .borrow_mut()
            .set_edge_attr(edge, "w".into(), V::Float64(99.))
            .unwrap();
        owner.borrow_mut().remove_node(nodes[1]).unwrap();
        assert_eq!(
            collect_edge_weights(&selected, &"w".into())[&(nodes[0], nodes[1])],
            1.0000000001
        );
        let weights = try_collect_edge_weights(&selected, &"w".into()).unwrap();
        assert_eq!(weights[&(nodes[0], nodes[1])], 1.0000000001);
        assert_eq!(
            weights.contains_key(&(nodes[1], nodes[0])),
            kind == GraphType::Undirected
        );
        assert_eq!(
            try_bfs_layers(&selected, nodes[0]).unwrap(),
            [(nodes[0], 0), (nodes[1], 1)].into()
        );
        assert_eq!(
            try_dijkstra(&selected, nodes[0], |u, v| weights[&(u, v)]).unwrap()[&nodes[1]],
            1.0000000001
        );
        assert_eq!(
            view.edge_attr(edge, &"w".into()).unwrap(),
            Some(V::Float64(1.0000000001))
        );
    }
}

#[test]
fn checked_collection_handles_numeric_storage_parallel_edges_and_missing_values() {
    let mut graph = Graph::new_with_type(GraphType::Directed);
    let n = graph.add_nodes(5).unwrap();
    let mut edges = Vec::new();
    for (u, v, value) in [
        (n[0], n[1], Some(V::SmallInt(2))),
        (n[0], n[1], Some(V::Int(9))),
        (n[1], n[2], Some(V::Float(0.5))),
        (n[2], n[3], Some(V::Float64(1.0000000001))),
        (n[3], n[4], None),
    ] {
        let edge = graph.add_edge(u, v).unwrap();
        if let Some(value) = value {
            graph.set_edge_attr(edge, "w".into(), value).unwrap();
        }
        edges.push(edge);
    }
    let owner = graph.into_shared();
    let selected =
        Subgraph::from_nodes(owner, n.iter().copied().collect(), "weights".into()).unwrap();
    let checked = try_collect_edge_weights(&selected, &"w".into()).unwrap();
    assert_eq!(checked[&(n[0], n[1])], 2.);
    assert_eq!(checked[&(n[1], n[2])], 0.5);
    assert_eq!(checked[&(n[2], n[3])], 1.0000000001);
    assert_eq!(checked[&(n[3], n[4])], 1.);
    let legacy = collect_edge_weights(&selected, &"w".into());
    assert_eq!(legacy[&(n[0], n[1])], 9.);
    assert!(!legacy.contains_key(&(n[3], n[4])));
    for _ in 0..8 {
        assert_eq!(collect_edge_weights(&selected, &"w".into()), legacy);
    }
}

#[test]
fn invalid_sources_and_stale_live_selections_fail_without_partial_output() {
    let mut graph = Graph::new();
    let n = graph.add_nodes(2).unwrap();
    graph.add_edge(n[0], n[1]).unwrap();
    let owner = graph.into_shared();
    let selected =
        Subgraph::from_nodes(owner.clone(), n.iter().copied().collect(), "live".into()).unwrap();
    assert!(try_bfs_layers(&selected, 999).is_err());
    assert!(bfs_layers(&selected, 999).is_empty());
    assert!(try_dijkstra(&selected, 999, |_, _| panic!(
        "invalid source must precede callback"
    ))
    .is_err());
    assert!(dijkstra(&selected, 999, |_, _| 1.).is_empty());
    owner.borrow_mut().remove_node(n[1]).unwrap();
    assert!(try_bfs_layers(&selected, n[0]).is_err());
    assert!(try_dijkstra(&selected, n[0], |_, _| 1.).is_err());
    assert!(try_collect_edge_weights(&selected, &"w".into()).is_err());
    assert!(bfs_layers(&selected, n[0]).is_empty());
    assert!(dijkstra(&selected, n[0], |_, _| 1.).is_empty());
    assert!(collect_edge_weights(&selected, &"w".into()).is_empty());
}

#[test]
fn checked_weights_reject_invalid_values_even_in_unreachable_components() {
    for value in [
        V::Float64(-1.),
        V::Float64(f64::NAN),
        V::Float64(f64::INFINITY),
        V::Null,
        V::Text("bad".into()),
    ] {
        let mut graph = Graph::new();
        let n = graph.add_nodes(3).unwrap();
        let edge = graph.add_edge(n[1], n[2]).unwrap();
        graph.set_edge_attr(edge, "w".into(), value).unwrap();
        let owner = graph.into_shared();
        let selected =
            Subgraph::from_nodes(owner, n.iter().copied().collect(), "invalid".into()).unwrap();
        assert!(try_collect_edge_weights(&selected, &"w".into()).is_err());
    }
    for value in [-1., f64::NAN, f64::INFINITY] {
        let mut graph = Graph::new();
        let n = graph.add_nodes(3).unwrap();
        graph.add_edge(n[1], n[2]).unwrap();
        let owner = graph.into_shared();
        let selected =
            Subgraph::from_nodes(owner, n.iter().copied().collect(), "callback".into()).unwrap();
        assert!(try_dijkstra(&selected, n[0], |_, _| value).is_err());
        assert!(dijkstra(&selected, n[0], |_, _| value).is_empty());
    }
}

#[test]
fn callback_distances_reject_overflow_and_preserve_topology_during_owner_mutation() {
    let mut graph = Graph::new_with_type(GraphType::Directed);
    let n = graph.add_nodes(3).unwrap();
    graph.add_edge(n[0], n[1]).unwrap();
    graph.add_edge(n[1], n[2]).unwrap();
    let owner = graph.into_shared();
    let selected = Subgraph::from_nodes(
        owner.clone(),
        n.iter().copied().collect(),
        "callback".into(),
    )
    .unwrap();
    assert!(try_dijkstra(&selected, n[0], |_, _| f64::MAX).is_err());
    let mut changed = false;
    let distances = try_dijkstra(&selected, n[0], |_, _| {
        if !changed {
            owner.borrow_mut().remove_node(n[1]).unwrap();
            changed = true;
        }
        2.
    })
    .unwrap();
    assert_eq!(distances, [(n[0], 0.), (n[1], 2.), (n[2], 4.)].into());
}

#[test]
fn induced_selection_and_sparse_ids_match_canonical_captured_algorithms() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        let mut graph = Graph::new_with_type(kind);
        let n = graph.add_nodes(5).unwrap();
        graph.remove_node(n[1]).unwrap();
        graph.add_edge(n[0], n[2]).unwrap();
        graph.add_edge(n[2], n[3]).unwrap();
        graph.add_edge(n[0], n[4]).unwrap();
        graph.add_edge(n[2], n[2]).unwrap();
        let owner = graph.into_shared();
        let selected =
            Subgraph::from_nodes(owner, HashSet::from([n[0], n[2], n[3]]), "subset".into())
                .unwrap();
        let view = selected.pin_view().unwrap();
        for start in [n[0], n[2], n[3]] {
            let bfs: std::collections::HashMap<_, _> = view
                .bfs_distances(start)
                .unwrap()
                .into_iter()
                .map(|(id, d)| (id, d as usize))
                .collect();
            assert_eq!(try_bfs_layers(&selected, start).unwrap(), bfs);
            let expected = view
                .dijkstra_distances(start, None)
                .unwrap()
                .into_iter()
                .collect();
            assert_eq!(try_dijkstra(&selected, start, |_, _| 1.).unwrap(), expected);
        }
    }
}

#[test]
fn stale_edges_and_endpoint_incomplete_selections_reject() {
    let mut graph = Graph::new();
    let n = graph.add_nodes(2).unwrap();
    let edge = graph.add_edge(n[0], n[1]).unwrap();
    let owner = graph.into_shared();
    let incomplete = Subgraph::new(
        owner.clone(),
        HashSet::from([n[0]]),
        HashSet::from([edge]),
        "incomplete".into(),
    );
    assert!(try_bfs_layers(&incomplete, n[0]).is_err());
    assert!(try_dijkstra(&incomplete, n[0], |_, _| 1.).is_err());
    assert!(try_collect_edge_weights(&incomplete, &"w".into()).is_err());
    let selected =
        Subgraph::from_nodes(owner.clone(), n.iter().copied().collect(), "live".into()).unwrap();
    owner.borrow_mut().remove_edge(edge).unwrap();
    assert!(try_bfs_layers(&selected, n[0]).is_err());
    assert!(try_dijkstra(&selected, n[0], |_, _| 1.).is_err());
    assert!(try_collect_edge_weights(&selected, &"w".into()).is_err());
    let empty = Subgraph::from_nodes(owner, HashSet::new(), "empty".into()).unwrap();
    assert!(try_bfs_layers(&empty, n[0]).is_err());
    assert!(try_dijkstra(&empty, n[0], |_, _| 1.).is_err());
    assert!(try_collect_edge_weights(&empty, &"w".into())
        .unwrap()
        .is_empty());
}

#[test]
fn weighted_callbacks_match_independent_floyd_warshall_on_all_three_node_graphs() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        for mask in 0..512 {
            let mut graph = Graph::new_with_type_manual(kind);
            let n = graph.add_nodes(3).unwrap();
            let mut expected = [[f64::INFINITY; 3]; 3];
            for (i, row) in expected.iter_mut().enumerate() {
                row[i] = 0.;
            }
            for a in 0..3 {
                for b in 0..3 {
                    let bit = 3 * a + b;
                    if mask & (1 << bit) == 0 {
                        continue;
                    }
                    let weight = (bit % 4) as f64;
                    for extra in [0., 7.] {
                        let edge = graph.add_edge(n[a], n[b]).unwrap();
                        graph
                            .set_edge_attr(edge, "w".into(), V::Float64(weight + extra))
                            .unwrap();
                    }
                    expected[a][b] = expected[a][b].min(weight);
                    if kind == GraphType::Undirected {
                        expected[b][a] = expected[b][a].min(weight);
                    }
                }
            }
            for k in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        expected[a][b] = expected[a][b].min(expected[a][k] + expected[k][b]);
                    }
                }
            }
            let owner = graph.into_shared();
            let view = owner.borrow().read_view().unwrap();
            let selected = Subgraph::from_frozen_view(owner, view, "exhaustive".into());
            let weights = try_collect_edge_weights(&selected, &"w".into()).unwrap();
            for start in 0..3 {
                let distances = try_dijkstra(&selected, n[start], |u, v| weights[&(u, v)]).unwrap();
                let reference: std::collections::HashMap<_, _> = (0..3)
                    .filter(|&i| expected[start][i].is_finite())
                    .map(|i| (n[i], expected[start][i]))
                    .collect();
                assert_eq!(
                    distances, reference,
                    "kind={kind:?} mask={mask} start={start}"
                );
            }
        }
    }
}
