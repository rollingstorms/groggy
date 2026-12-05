use groggy::{
    algorithms::community::ComponentMode,
    query::{EdgeFilter, NodeFilter, TraversalEngine, TraversalOptions},
    types::GraphType,
    AttrValue, Graph,
};
use std::collections::{BTreeSet, HashSet};

fn groups(result: &groggy::query::ConnectedComponentsResult) -> BTreeSet<Vec<usize>> {
    result
        .components
        .iter()
        .map(|c| {
            let mut nodes = c.nodes.clone();
            nodes.sort_unstable();
            nodes
        })
        .collect()
}

#[test]
fn direct_components_match_weak_reachability_and_captured_edge_instances() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        for mask in 0..256 {
            let mut graph = Graph::new_with_type_manual(kind);
            graph.add_nodes(6).unwrap();
            graph.remove_node(1).unwrap();
            let nodes = [0, 2, 3, 4, 5];
            let pairs = [
                (2, 0),
                (3, 2),
                (0, 3),
                (4, 3),
                (0, 0),
                (2, 0),
                (4, 4),
                (3, 4),
            ];
            let mut reach = [[false; 5]; 5];
            for (i, row) in reach.iter_mut().enumerate() {
                row[i] = true;
            }
            let mut edges = Vec::new();
            for (bit, &(u, v)) in pairs.iter().enumerate() {
                if mask & (1 << bit) != 0 {
                    edges.push(graph.add_edge(u, v).unwrap());
                    let a = nodes.iter().position(|&id| id == u).unwrap();
                    let b = nodes.iter().position(|&id| id == v).unwrap();
                    reach[a][b] = true;
                    reach[b][a] = true;
                }
            }
            for k in 0..5 {
                for i in 0..5 {
                    for j in 0..5 {
                        reach[i][j] |= reach[i][k] && reach[k][j];
                    }
                }
            }
            let captured = graph.read_view().unwrap();
            let expected: BTreeSet<_> = captured
                .connected_components(ComponentMode::Weak)
                .unwrap()
                .iter()
                .map(|v| v.node_ids())
                .collect();
            let head = graph.current_state_id();
            for selected in [nodes.to_vec(), nodes.iter().rev().copied().collect()] {
                let result = TraversalEngine::new()
                    .connected_components_for_nodes(
                        &graph.pool(),
                        graph.space(),
                        selected,
                        Default::default(),
                    )
                    .unwrap();
                assert_eq!(groups(&result), expected);
                let mut labels = [usize::MAX; 5];
                for (label, component) in result.components.iter().enumerate() {
                    assert_eq!(component.size, component.nodes.len());
                    assert_eq!(component.root, *component.nodes.iter().min().unwrap());
                    for &node in &component.nodes {
                        let row = nodes.iter().position(|&id| id == node).unwrap();
                        assert_eq!(labels[row], usize::MAX);
                        labels[row] = label;
                    }
                    let actual: HashSet<_> = component.edges.iter().copied().collect();
                    assert_eq!(actual.len(), component.edges.len());
                    let expected: HashSet<_> = edges
                        .iter()
                        .copied()
                        .filter(|&edge| {
                            let (u, v) = graph.edge_endpoints(edge).unwrap();
                            component.nodes.contains(&u) && component.nodes.contains(&v)
                        })
                        .collect();
                    assert_eq!(actual, expected);
                }
                for i in 0..5 {
                    for j in 0..5 {
                        assert_eq!(labels[i] == labels[j], reach[i][j], "{kind:?} mask {mask}");
                    }
                }
            }
            assert_eq!(graph.current_state_id(), head);
        }
    }
}

#[test]
fn component_edge_predicates_split_bridges_and_preserve_parallel_facts_and_loops() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        let mut graph = Graph::new_with_type_manual(kind);
        graph.add_nodes(5).unwrap();
        let left = graph.add_edge(1, 0).unwrap();
        let parallel = graph.add_edge(1, 0).unwrap();
        let bridge = graph.add_edge(2, 1).unwrap();
        let right = graph.add_edge(3, 2).unwrap();
        let looping = graph.add_edge(3, 3).unwrap();
        for edge in [left, parallel, right, looping] {
            graph
                .set_edge_attr(edge, "keep".into(), AttrValue::Bool(true))
                .unwrap();
        }
        let filter = EdgeFilter::HasAttribute {
            name: "keep".into(),
        };
        let result = graph
            .connected_components(TraversalOptions {
                edge_filter: Some(filter.clone()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            groups(&result),
            BTreeSet::from([vec![0, 1], vec![2, 3], vec![4]])
        );
        assert_eq!(
            result
                .components
                .iter()
                .flat_map(|c| c.edges.iter().copied())
                .collect::<HashSet<_>>(),
            HashSet::from([left, parallel, right, looping])
        );
        let result = graph
            .connected_components(TraversalOptions {
                node_filter: Some(NodeFilter::NodeSet(HashSet::from([0, 2, 3]))),
                edge_filter: Some(filter),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(groups(&result), BTreeSet::from([vec![0], vec![2, 3]]));
        let result = graph
            .connected_components(TraversalOptions {
                edge_filter: Some(EdgeFilter::Not(Box::new(EdgeFilter::ConnectsAny(vec![
                    0, 1, 2, 3, 4,
                ])))),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(result.total_components, 5);
        assert!(result.components.iter().all(|c| c.edges.is_empty()));
        assert!(graph.edge_endpoints(bridge).is_ok());
    }
}

#[test]
fn component_traversal_only_options_reject_even_for_empty_selections() {
    for size in [0, 3] {
        let mut graph = Graph::new_manual();
        graph.add_nodes(size).unwrap();
        for options in [
            TraversalOptions {
                max_depth: Some(0),
                ..Default::default()
            },
            TraversalOptions {
                max_nodes: Some(0),
                ..Default::default()
            },
            TraversalOptions {
                target_node: Some(0),
                ..Default::default()
            },
        ] {
            let before = graph.current_state_id();
            let error = graph.connected_components(options).unwrap_err().to_string();
            assert!(error.contains("connected components"), "{error}");
            assert_eq!(graph.current_state_id(), before);
        }
    }
}

#[test]
fn component_indexing_handles_nonzero_dense_spans_and_sparse_retained_ids() {
    for keep in [[70, 71, 72], [13, 79, 99]] {
        let mut graph = Graph::new_directed_manual();
        graph.add_nodes(100).unwrap();
        for node in 0..100 {
            if !keep.contains(&node) {
                graph.remove_node(node).unwrap();
            }
        }
        let first = graph.add_edge(keep[2], keep[0]).unwrap();
        let parallel = graph.add_edge(keep[2], keep[0]).unwrap();
        let looping = graph.add_edge(keep[1], keep[1]).unwrap();
        let result = graph.connected_components(Default::default()).unwrap();
        assert_eq!(
            groups(&result),
            BTreeSet::from([vec![keep[0], keep[2]], vec![keep[1]]])
        );
        assert_eq!(result.components[0].edges, vec![first, parallel]);
        assert_eq!(result.components[1].edges, vec![looping]);
    }
}
