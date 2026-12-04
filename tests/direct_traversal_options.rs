use groggy::{
    query::{EdgeFilter, NodeFilter, TraversalOptions},
    types::GraphType,
    AttrValue, Graph,
};
use std::collections::HashSet;
fn star() -> Graph {
    let mut g = Graph::new();
    g.add_nodes(4).unwrap();
    for n in 1..4 {
        g.add_edge(0, n).unwrap();
    }
    g
}
fn closed(g: &Graph, r: &groggy::query::TraversalResult) {
    for &edge in &r.edges {
        let (u, v) = g.edge_endpoints(edge).unwrap();
        assert!(r.nodes.contains(&u) && r.nodes.contains(&v));
    }
    assert_eq!(r.nodes.len(), r.metadata.nodes_visited);
    assert_eq!(r.nodes.len(), r.attribute_values().unwrap().len());
}
#[test]
fn filters_share_native_query_semantics() {
    let mut g = star();
    g.set_node_attr(1, "x".into(), AttrValue::Int(7)).unwrap();
    let filters = [
        NodeFilter::NodeSet(HashSet::from([0, 1])),
        NodeFilter::DegreeRange { min: 2, max: 4 },
        NodeFilter::Not(Box::new(NodeFilter::HasAttribute { name: "x".into() })),
        NodeFilter::HasNeighbor { neighbor_id: 1 },
    ];
    for filter in filters {
        for dfs in [false, true] {
            let options = TraversalOptions {
                node_filter: Some(filter.clone()),
                ..Default::default()
            };
            let r = if dfs {
                g.dfs(0, options)
            } else {
                g.bfs(0, options)
            }
            .unwrap();
            for &node in &r.nodes {
                let mut engine = groggy::query::QueryEngine::new();
                assert!(engine
                    .filter_nodes(&g.pool(), g.space(), &filter)
                    .unwrap()
                    .contains(&node));
            }
            closed(&g, &r);
        }
    }
}
#[test]
fn edge_filters_and_boolean_composition_constrain_discovery() {
    let mut g = star();
    for dfs in [false, true] {
        let options = TraversalOptions {
            edge_filter: Some(EdgeFilter::ConnectsNodes {
                source: 1,
                target: 2,
            }),
            ..Default::default()
        };
        let r = if dfs {
            g.dfs(0, options)
        } else {
            g.bfs(0, options)
        }
        .unwrap();
        assert_eq!(r.nodes, vec![0]);
        assert!(r.edges.is_empty());
        let options = TraversalOptions {
            edge_filter: Some(EdgeFilter::Not(Box::new(EdgeFilter::ConnectsNodes {
                source: 0,
                target: 1,
            }))),
            ..Default::default()
        };
        let r = if dfs {
            g.dfs(0, options)
        } else {
            g.bfs(0, options)
        }
        .unwrap();
        assert_eq!(r.nodes, vec![0, 2, 3]);
        closed(&g, &r);
    }
}
#[test]
fn every_node_budget_returns_closed_discovery_trees_and_matching_metadata() {
    let mut g = star();
    for dfs in [false, true] {
        for limit in 0..6 {
            let options = TraversalOptions {
                max_nodes: Some(limit),
                ..Default::default()
            };
            let r = if dfs {
                g.dfs(0, options)
            } else {
                g.bfs(0, options)
            }
            .unwrap();
            assert_eq!(r.nodes.len(), limit.min(4));
            closed(&g, &r);
            assert_eq!(r.edges.len(), r.nodes.len().saturating_sub(1));
        }
    }
}
#[test]
fn targets_stop_at_acceptance_and_invalid_or_excluded_sources_targets_reject() {
    let mut g = star();
    for dfs in [false, true] {
        for target in [0, 2] {
            let o = TraversalOptions {
                target_node: Some(target),
                ..Default::default()
            };
            let r = if dfs { g.dfs(0, o) } else { g.bfs(0, o) }.unwrap();
            assert_eq!(r.nodes.last(), Some(&target));
            closed(&g, &r);
        }
        for (start, target, filter) in [
            (999, None, None),
            (0, Some(999), None),
            (0, None, Some(NodeFilter::NodeSet(HashSet::from([1])))),
            (0, Some(1), Some(NodeFilter::NodeSet(HashSet::from([0])))),
        ] {
            let o = TraversalOptions {
                target_node: target,
                node_filter: filter,
                ..Default::default()
            };
            assert!(if dfs {
                g.dfs(start, o)
            } else {
                g.bfs(start, o)
            }
            .is_err());
        }
    }
}
#[test]
fn hop_values_differ_from_discovery_ordinals_and_bad_metadata_fails() {
    let mut g = star();
    let mut r = g.bfs(0, Default::default()).unwrap();
    assert_eq!(
        r.attribute_values().unwrap(),
        vec![
            (0, AttrValue::Int(0)),
            (1, AttrValue::Int(1)),
            (2, AttrValue::Int(1)),
            (3, AttrValue::Int(1))
        ]
    );
    r.metadata.levels.as_mut().unwrap().remove(&2);
    assert!(r.attribute_values().is_err());
    r.metadata.levels.as_mut().unwrap().insert(2, usize::MAX);
    assert!(r.attribute_values().is_err());
}
#[test]
fn directed_sparse_parallel_loop_depths_match_captured_reference() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        for mask in 0..512 {
            let mut g = Graph::new_with_type_manual(kind);
            g.add_nodes(4).unwrap();
            g.remove_node(1).unwrap();
            let n = [0, 2, 3];
            for a in 0..3 {
                for b in 0..3 {
                    if mask & (1 << (a * 3 + b)) != 0 {
                        g.add_edge(n[a], n[b]).unwrap();
                        g.add_edge(n[a], n[b]).unwrap();
                    }
                }
            }
            let view = g.read_view().unwrap();
            for start in n {
                let reference = view.bfs_distances(start).unwrap();
                for depth in 0..4 {
                    let r = g
                        .bfs(
                            start,
                            TraversalOptions {
                                max_depth: Some(depth),
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    closed(&g, &r);
                    let rows: std::collections::HashMap<_, _> = r
                        .attribute_values()
                        .unwrap()
                        .into_iter()
                        .map(|(id, v)| (id, v.as_int().unwrap()))
                        .collect();
                    let expected: std::collections::HashMap<_, _> = reference
                        .iter()
                        .copied()
                        .filter(|(_, d)| *d <= depth as i64)
                        .collect();
                    assert_eq!(rows, expected);
                    let r = g
                        .dfs(
                            start,
                            TraversalOptions {
                                max_depth: Some(depth),
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    closed(&g, &r);
                    assert!(r.metadata.max_depth <= depth);
                }
            }
        }
    }
}

#[test]
fn component_filters_share_query_semantics_and_explicit_lists_reject_invalid_members() {
    let mut graph = star();
    let filter = NodeFilter::NodeSet(HashSet::from([0, 1, 999]));
    let result = graph
        .connected_components(TraversalOptions {
            node_filter: Some(filter),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        result
            .components
            .iter()
            .flat_map(|c| c.nodes.iter().copied())
            .collect::<HashSet<_>>(),
        HashSet::from([0, 1])
    );
    let result = graph
        .connected_components(TraversalOptions {
            node_filter: Some(NodeFilter::DegreeRange { min: 2, max: 9 }),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(result.components[0].nodes, vec![0]);
    for nodes in [vec![0, 999], vec![0, 0]] {
        assert!(groggy::query::TraversalEngine::new()
            .connected_components_for_nodes(&graph.pool(), graph.space(), nodes, Default::default())
            .is_err());
    }
}
