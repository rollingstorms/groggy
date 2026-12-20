//! Unweighted validation preserves exact selected domains and ignores weight payloads.
use groggy::{
    algorithms::{
        centrality::PageRank,
        community::{ComponentMode, ConnectedComponents},
        Algorithm, Context,
    },
    ownership::OwnerCell,
    subgraphs::Subgraph,
    AttrValue, Graph,
};
use std::{collections::HashSet, sync::Arc};

fn algorithms() -> Vec<Box<dyn Algorithm>> {
    vec![
        Box::new(PageRank::new(0.85, 100, 1e-10, None, "out".into()).unwrap()),
        Box::new(ConnectedComponents::new(ComponentMode::Weak, "out".into())),
    ]
}

#[test]
fn malformed_unweighted_domains_reject_without_outputs_or_writes() {
    for algo in algorithms() {
        for kind in [
            "unknown_node",
            "unknown_edge",
            "outside_endpoint",
            "inactive_node",
            "inactive_edge",
        ] {
            let mut graph = Graph::new();
            graph.add_nodes(3).unwrap();
            graph.add_edges(&[(0, 1), (0, 1), (1, 1)]).unwrap();
            let mut nodes = HashSet::from([0, 1]);
            let mut edges = HashSet::from([0]);
            match kind {
                "unknown_node" => {
                    nodes.insert(99);
                }
                "unknown_edge" => {
                    edges.insert(99);
                }
                "outside_endpoint" => {
                    nodes.remove(&1);
                }
                "inactive_node" => {
                    graph.remove_node(1).unwrap();
                }
                _ => {
                    graph.remove_edge(0).unwrap();
                }
            }
            let head = graph.current_state_id();
            let owner = Arc::new(OwnerCell::new(graph));
            let scope = Subgraph::new(owner.clone(), nodes, edges, "invalid".into());
            let mut ctx = Context::new();
            assert!(
                algo.execute(&mut ctx, scope).is_err(),
                "{} {kind}",
                algo.id()
            );
            assert!(ctx.take_outputs().is_empty());
            let graph = owner.borrow();
            assert_eq!(graph.current_state_id(), head);
            assert!(!graph.has_uncommitted_changes());
            assert_eq!(graph.get_node_attr(0, &"out".into()).unwrap(), None);
        }
    }
}

#[test]
fn unweighted_algorithms_accept_parallel_edges_loops_and_nonfinite_unused_weights() {
    for directed in [false, true] {
        for frozen in [false, true] {
            for algo in algorithms() {
                let mut graph = if directed {
                    Graph::new_directed()
                } else {
                    Graph::new()
                };
                graph.add_nodes(3).unwrap();
                let edges = graph.add_edges(&[(0, 1), (0, 1), (1, 1)]).unwrap();
                graph
                    .set_edge_attr(edges[0], "weight".into(), AttrValue::Float64(f64::NAN))
                    .unwrap();
                let head = graph.current_state_id();
                let owner = Arc::new(OwnerCell::new(graph));
                let live = Subgraph::new(
                    owner.clone(),
                    HashSet::from([0, 1, 2]),
                    edges.into_iter().collect(),
                    "test".into(),
                );
                let scope = if frozen { live.freeze().unwrap() } else { live };
                let mut ctx = Context::new();
                ctx.set_persist_results(false);
                algo.execute(&mut ctx, scope).unwrap();
                assert!(!ctx.take_outputs().is_empty());
                assert_eq!(owner.borrow().current_state_id(), head);
                assert!(!owner.borrow().has_uncommitted_changes());
            }
        }
    }
}
