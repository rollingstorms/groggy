use groggy::{types::GraphType, Graph};
use std::collections::BTreeSet;

fn enumerate(
    edges: &[(usize, usize, usize)],
    directed: bool,
    endpoints: (usize, usize),
    limit: usize,
    visited: &mut BTreeSet<usize>,
    path: &mut Vec<usize>,
    output: &mut BTreeSet<Vec<usize>>,
) {
    let (current, target) = endpoints;
    if current == target {
        output.insert(path.clone());
        return;
    }
    if path.len() == limit {
        return;
    }
    visited.insert(current);
    for &(edge, source, target_node) in edges {
        let next = if source == current {
            Some(target_node)
        } else if !directed && target_node == current {
            Some(source)
        } else {
            None
        };
        if let Some(next) = next.filter(|node| !visited.contains(node)) {
            path.push(edge);
            enumerate(
                edges,
                directed,
                (next, target),
                limit,
                visited,
                path,
                output,
            );
            path.pop();
        }
    }
    visited.remove(&current);
}

#[test]
fn enumeration_uses_inclusive_edge_limits_and_allows_the_zero_edge_path() {
    let mut graph = Graph::new_manual();
    graph.add_nodes(3).unwrap();
    let first = graph.add_edge(0, 1).unwrap();
    let last = graph.add_edge(1, 2).unwrap();
    assert_eq!(graph.all_paths(0, 0, 0).unwrap().len(), 1);
    assert_eq!(graph.all_paths(0, 1, 1).unwrap()[0].edges, vec![first]);
    assert!(graph.all_paths(0, 2, 1).unwrap().is_empty());
    assert_eq!(
        graph.all_paths(0, 2, 2).unwrap()[0].edges,
        vec![first, last]
    );
}

#[test]
fn iterative_enumeration_matches_independent_edge_path_sets() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        for mask in 0..256 {
            let mut graph = Graph::new_with_type_manual(kind);
            graph.add_nodes(5).unwrap();
            graph.remove_node(1).unwrap();
            let nodes = [0, 2, 3, 4];
            let mut edges = Vec::new();
            for (bit, (u, v)) in [
                (0, 1),
                (1, 0),
                (1, 2),
                (2, 3),
                (0, 3),
                (2, 2),
                (0, 1),
                (3, 0),
            ]
            .into_iter()
            .enumerate()
            {
                if mask & (1 << bit) != 0 {
                    let edge = graph.add_edge(nodes[u], nodes[v]).unwrap();
                    edges.push((edge, nodes[u], nodes[v]));
                }
            }
            let head = graph.current_state_id();
            for source in nodes {
                for target in nodes {
                    for limit in [0, 1, 2, 3, usize::MAX] {
                        let mut expected = BTreeSet::new();
                        enumerate(
                            &edges,
                            kind == GraphType::Directed,
                            (source, target),
                            limit.min(3),
                            &mut BTreeSet::new(),
                            &mut Vec::new(),
                            &mut expected,
                        );
                        let paths = graph.all_paths(source, target, limit).unwrap();
                        let actual: BTreeSet<_> =
                            paths.iter().map(|path| path.edges.clone()).collect();
                        assert_eq!(actual.len(), paths.len());
                        assert_eq!(
                            actual, expected,
                            "{kind:?} mask {mask} {source}->{target} limit {limit}"
                        );
                        for path in paths {
                            assert_eq!(path.metadata.length, path.edges.len());
                            assert!(path.edges.len() <= limit);
                            assert_eq!(path.total_weight, path.edges.len() as f64);
                            assert_eq!(path.nodes.len(), path.edges.len() + 1);
                            assert_eq!(path.nodes[0], source);
                            assert_eq!(*path.nodes.last().unwrap(), target);
                            assert_eq!(
                                path.nodes.iter().collect::<BTreeSet<_>>().len(),
                                path.nodes.len()
                            );
                        }
                    }
                }
            }
            assert_eq!(graph.current_state_id(), head);
        }
    }
}

#[test]
fn long_single_path_uses_heap_frames_instead_of_native_recursion() {
    let mut graph = Graph::new_directed_manual();
    let nodes = graph.add_nodes(10_000).unwrap();
    for pair in nodes.windows(2) {
        graph.add_edge(pair[0], pair[1]).unwrap();
    }
    let paths = graph
        .all_paths(nodes[0], nodes[nodes.len() - 1], usize::MAX)
        .unwrap();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].nodes, nodes);
    assert_eq!(paths[0].edges.len(), 9_999);
}
