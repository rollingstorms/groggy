use groggy::{query::PathFindingOptions, types::GraphType, AttrValue, Graph};

fn options(limit: usize) -> PathFindingOptions {
    PathFindingOptions {
        weight_attribute: Some("w".into()),
        max_path_length: Some(limit),
        ..Default::default()
    }
}

// Independent finite path enumeration, not the production layered relaxation.
fn enumerate_simple_costs(
    edges: &[(usize, usize, f64)],
    kind: GraphType,
    node: usize,
    remaining: usize,
    cost: f64,
    seen: &mut [bool; 4],
    best: &mut [f64; 4],
) {
    best[node] = best[node].min(cost);
    if remaining == 0 {
        return;
    }
    seen[node] = true;
    for &(u, v, weight) in edges {
        let next = if u == node {
            Some(v)
        } else if kind == GraphType::Undirected && v == node {
            Some(u)
        } else {
            None
        };
        if let Some(next) = next.filter(|&next| !seen[next]) {
            enumerate_simple_costs(edges, kind, next, remaining - 1, cost + weight, seen, best);
        }
    }
    seen[node] = false;
}

#[test]
fn bounded_paths_keep_costly_short_prefixes_and_exact_parallel_edge_ids() {
    let mut graph = Graph::new_directed_manual();
    graph.add_nodes(5).unwrap();
    let cheap_a = graph.add_edge(0, 1).unwrap();
    let cheap_b = graph.add_edge(1, 2).unwrap();
    let short = graph.add_edge(0, 2).unwrap();
    let expensive_parallel = graph.add_edge(0, 2).unwrap();
    let finish = graph.add_edge(2, 3).unwrap();
    for (edge, weight) in [
        (cheap_a, 0.),
        (cheap_b, 0.),
        (short, 5.),
        (expensive_parallel, 9.),
        (finish, 1.),
    ] {
        graph
            .set_edge_attr(edge, "w".into(), AttrValue::Float64(weight))
            .unwrap();
    }
    let head = graph.current_state_id();
    assert!(graph.shortest_path(0, 3, options(1)).unwrap().is_none());
    let path = graph.shortest_path(0, 3, options(2)).unwrap().unwrap();
    assert_eq!(path.nodes, vec![0, 2, 3]);
    assert_eq!(path.edges, vec![short, finish]);
    assert_eq!(path.total_weight, 6.);
    let path = graph.shortest_path(0, 3, options(3)).unwrap().unwrap();
    assert_eq!(path.edges, vec![cheap_a, cheap_b, finish]);
    assert_eq!(path.total_weight, 1.);
    assert_eq!(graph.current_state_id(), head);
}

#[test]
fn bounded_paths_match_independent_simple_path_costs_on_all_tiny_graphs() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        for mask in 0..256 {
            let mut graph = Graph::new_with_type_manual(kind);
            graph.add_nodes(5).unwrap();
            graph.remove_node(1).unwrap();
            let nodes = [0, 2, 3, 4];
            let pairs = [
                (0, 1),
                (1, 0),
                (1, 2),
                (2, 3),
                (0, 3),
                (2, 2),
                (0, 1),
                (3, 0),
            ];
            let mut edges = Vec::new();
            for (bit, &(u, v)) in pairs.iter().enumerate() {
                if mask & (1 << bit) != 0 {
                    let edge = graph.add_edge(nodes[u], nodes[v]).unwrap();
                    let weight = [0., 2., 1., 0., 8., 0., 1., 3.][bit];
                    graph
                        .set_edge_attr(edge, "w".into(), AttrValue::Float64(weight))
                        .unwrap();
                    edges.push((u, v, weight));
                }
            }
            for source in 0..4 {
                for limit in [0, 1, 2, 3, 10, usize::MAX] {
                    let mut best = [f64::INFINITY; 4];
                    enumerate_simple_costs(
                        &edges,
                        kind,
                        source,
                        limit.min(3),
                        0.,
                        &mut [false; 4],
                        &mut best,
                    );
                    for target in 0..4 {
                        let result = graph
                            .shortest_path(nodes[source], nodes[target], options(limit))
                            .unwrap();
                        if best[target].is_infinite() {
                            assert!(result.is_none());
                            continue;
                        }
                        let path = result.unwrap();
                        assert_eq!(
                            path.total_weight, best[target],
                            "{kind:?} mask {mask} {source}->{target} bound {limit}"
                        );
                        assert!(path.edges.len() <= limit);
                        assert_eq!(path.metadata.length, path.edges.len());
                        assert_eq!(path.nodes.len(), path.edges.len() + 1);
                        assert_eq!(path.nodes[0], nodes[source]);
                        assert_eq!(*path.nodes.last().unwrap(), nodes[target]);
                        let mut actual_cost = 0.;
                        for (pair, &edge) in path.nodes.windows(2).zip(&path.edges) {
                            let (u, v) = graph.edge_endpoints(edge).unwrap();
                            assert!(
                                (pair == [u, v])
                                    || (kind == GraphType::Undirected && pair == [v, u])
                            );
                            let value = graph.get_edge_attr(edge, &"w".into()).unwrap().unwrap();
                            let AttrValue::Float64(weight) = value else {
                                panic!("expected f64 weight")
                            };
                            actual_cost += weight;
                        }
                        assert_eq!(actual_cost, path.total_weight);
                        assert_eq!(
                            path.nodes
                                .iter()
                                .collect::<std::collections::HashSet<_>>()
                                .len(),
                            path.nodes.len()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn path_options_validate_before_trivial_results_and_reject_unsupported_heuristics() {
    let mut graph = Graph::new_manual();
    graph.add_nodes(4).unwrap();
    let edge = graph.add_edge(2, 3).unwrap();
    for heuristic in ["", "zero", "w"] {
        let result = graph.shortest_path(
            0,
            0,
            PathFindingOptions {
                heuristic: Some(heuristic.into()),
                max_path_length: Some(0),
                ..Default::default()
            },
        );
        assert!(result.unwrap_err().to_string().contains("heuristic"));
    }
    graph
        .set_edge_attr(edge, "w".into(), AttrValue::Float64(-1.))
        .unwrap();
    assert!(graph.shortest_path(0, 0, options(0)).is_err());
    assert!(graph.shortest_path(0, 1, options(0)).is_err());
    graph.remove_edge(edge).unwrap();
    assert!(graph.shortest_path(0, 1, options(0)).unwrap().is_none());
    assert_eq!(
        graph
            .shortest_path(0, 0, options(0))
            .unwrap()
            .unwrap()
            .nodes,
        vec![0]
    );
}

#[test]
fn explored_distance_overflow_rejects_with_or_without_a_hop_bound() {
    let mut graph = Graph::new_directed_manual();
    graph.add_nodes(5).unwrap();
    for (u, v) in [(0, 1), (1, 2)] {
        let edge = graph.add_edge(u, v).unwrap();
        graph
            .set_edge_attr(edge, "w".into(), AttrValue::Float64(f64::MAX))
            .unwrap();
    }
    let head = graph.current_state_id();
    for limit in [None, Some(2), Some(usize::MAX)] {
        let result = graph.shortest_path(
            0,
            2,
            PathFindingOptions {
                weight_attribute: Some("w".into()),
                max_path_length: limit,
                ..Default::default()
            },
        );
        assert!(result.unwrap_err().to_string().contains("finite"));
    }
    assert_eq!(graph.current_state_id(), head);
}

#[test]
fn bounded_unit_and_compact_weights_share_defaults_and_removed_edges_are_excluded() {
    let mut graph = Graph::new_manual();
    graph.add_nodes(5).unwrap();
    let first = graph.add_edge(0, 1).unwrap();
    let last = graph.add_edge(1, 2).unwrap();
    let bad = graph.add_edge(3, 4).unwrap();
    graph
        .set_edge_attr(first, "w".into(), AttrValue::Int(7))
        .unwrap();
    graph
        .set_edge_attr(bad, "w".into(), AttrValue::Text("bad".into()))
        .unwrap();
    graph.remove_edge(bad).unwrap();
    let result = graph.shortest_path(2, 0, options(2)).unwrap().unwrap();
    assert_eq!(result.edges, vec![last, first]);
    assert_eq!(result.total_weight, 8.);
    let result = graph
        .shortest_path(
            2,
            0,
            PathFindingOptions {
                max_path_length: Some(2),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(result.total_weight, 2.);
}
