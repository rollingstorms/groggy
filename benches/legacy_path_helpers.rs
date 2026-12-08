//! Bounded public-helper preparation cost, not a graph-wide performance claim.
use groggy::{
    algorithms::pathfinding::utils::{try_bfs_layers, try_collect_edge_weights, try_dijkstra},
    subgraphs::Subgraph,
    types::GraphType,
    AttrValue, Graph,
};
use serde_json::json;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os("GROGGY_RAW_CSR_CONTROLS").is_some() {
        return raw_csr_controls();
    }
    let mut cases = Vec::new();
    for count in [1_000usize, 10_000] {
        let mut graph = Graph::new_with_type_manual(GraphType::Directed);
        let nodes = graph.add_nodes(count)?;
        for i in 1..count {
            let edge = graph.add_edge(nodes[i - 1], nodes[i])?;
            graph.set_edge_attr(edge, "w".into(), AttrValue::Float64(2.))?;
        }
        let owner = graph.into_shared();
        let live = Subgraph::from_nodes(
            owner.clone(),
            nodes.iter().copied().collect(),
            "bench".into(),
        )?;
        let view = live.pin_view()?;
        let frozen = Subgraph::from_frozen_view(owner.clone(), view.clone(), "frozen".into());
        let input = view.algorithm_input()?;
        for (mode, selection) in [("live", &live), ("frozen", &frozen)] {
            let mut bfs = Vec::new();
            let mut dijkstra = Vec::new();
            let mut weights = Vec::new();
            let mut prepared = Vec::new();
            for iteration in 0..7 {
                let start = Instant::now();
                let result = try_bfs_layers(selection, nodes[0])?;
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(result.len(), count);
                assert_eq!(result[&nodes[count - 1]], count - 1);
                if iteration >= 2 {
                    bfs.push(elapsed);
                }
                let start = Instant::now();
                let result = try_dijkstra(selection, nodes[0], |_, _| 2.)?;
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(result.len(), count);
                assert_eq!(result[&nodes[count - 1]], 2. * (count - 1) as f64);
                if iteration >= 2 {
                    dijkstra.push(elapsed);
                }
                let start = Instant::now();
                let result = try_collect_edge_weights(selection, &"w".into())?;
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(result.len(), count - 1);
                assert!(result.values().all(|&weight| weight == 2.));
                if iteration >= 2 {
                    weights.push(elapsed);
                }
                let start = Instant::now();
                let result = input.bfs_distances(nodes[0], None)?;
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(result.len(), count);
                assert_eq!(result[count - 1], (nodes[count - 1], (count - 1) as i64));
                if iteration >= 2 {
                    prepared.push(elapsed);
                }
            }
            cases.push(json!({"nodes":count,"edges":count-1,"mode":mode,"bfs_seconds":bfs,"callback_dijkstra_seconds":dijkstra,"weight_collection_seconds":weights,"reused_prepared_bfs_seconds":prepared}));
        }
        for filtered in [false, true] {
            let mut bfs = Vec::new();
            let mut dfs = Vec::new();
            let options = groggy::query::TraversalOptions {
                node_filter: filtered
                    .then(|| groggy::query::NodeFilter::NodeSet(nodes.iter().copied().collect())),
                ..Default::default()
            };
            let mut graph = owner.borrow_mut();
            for iteration in 0..7 {
                let start = Instant::now();
                let result = graph.bfs(nodes[0], options.clone())?;
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(result.nodes.len(), count);
                assert_eq!(result.edges.len(), count - 1);
                if iteration >= 2 {
                    bfs.push(elapsed);
                }
                let start = Instant::now();
                let result = graph.dfs(nodes[0], options.clone())?;
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(result.nodes.len(), count);
                assert_eq!(result.edges.len(), count - 1);
                if iteration >= 2 {
                    dfs.push(elapsed);
                }
            }
            cases.push(json!({"nodes":count,"edges":count-1,"direct_owner":true,"filtered":filtered,"direct_bfs_seconds":bfs,"direct_dfs_seconds":dfs}));
        }
    }
    cases.extend(component_cases()?);
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "fixture":"directed chain with f64 edge weights; manual graph construction outside timing; two warmups and five samples; correctness assertions outside timing",
            "boundary":"Within-source public-call preparation versus explicitly retained AlgorithmRead only; no before/after, RSS, production-scale or general regression claim. Live owner capture is warm because a frozen view remains retained.",
            "cases":cases
        }))?
    );
    Ok(())
}

/// Default undirected owner calls are valid on both compared implementations.
fn component_cases() -> Result<Vec<serde_json::Value>, Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for count in [1_000usize, 10_000] {
        for shape in ["chain", "star", "pairs", "isolates"] {
            let mut graph = Graph::new_with_type_manual(GraphType::Undirected);
            graph.add_nodes(count)?;
            for node in 1..count {
                match shape {
                    "chain" => {
                        graph.add_edge(node - 1, node)?;
                    }
                    "star" => {
                        graph.add_edge(0, node)?;
                    }
                    "pairs" if node % 2 == 1 => {
                        graph.add_edge(node - 1, node)?;
                    }
                    _ => {}
                }
            }
            let expected = match shape {
                "isolates" => count,
                "pairs" => count / 2,
                _ => 1,
            };
            let head = graph.current_state_id();
            let mut samples = Vec::new();
            for iteration in 0..7 {
                let start = Instant::now();
                let result = graph.connected_components(Default::default())?;
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(result.total_components, expected);
                assert_eq!(
                    result
                        .components
                        .iter()
                        .map(|c| c.nodes.len())
                        .sum::<usize>(),
                    count
                );
                assert_eq!(graph.current_state_id(), head);
                if iteration >= 2 {
                    samples.push(elapsed);
                }
            }
            cases.push(
                json!({"nodes": count, "shape": shape, "direct_components_seconds": samples}),
            );
        }
    }
    Ok(cases)
}

/// Same public calls on both revisions: setup and assertions are outside timers.
fn raw_csr_controls() -> Result<(), Box<dyn std::error::Error>> {
    use groggy::algorithms::pathfinding::utils::bfs_layers_csr;
    use std::collections::VecDeque;
    let mut cases = Vec::new();
    for count in [1_000usize, 10_000, 100_000] {
        let mut graph = Graph::new_with_type_manual(GraphType::Directed);
        let nodes = graph.add_nodes(count)?;
        for i in 1..count {
            graph.add_edge(nodes[i - 1], nodes[i])?;
        }
        let input = graph.read_view()?.algorithm_input()?;
        let mut distances = Vec::with_capacity(count);
        let mut queue = VecDeque::with_capacity(count);
        let mut raw = Vec::new();
        let mut bfs = Vec::new();
        let mut dijkstra = Vec::new();
        for iteration in 0..11 {
            let start = Instant::now();
            let reachable =
                bfs_layers_csr(input.csr(), input.node_ids(), 0, &mut distances, &mut queue);
            let elapsed = start.elapsed().as_secs_f64();
            assert_eq!(reachable, count);
            assert_eq!(distances[count - 1], count - 1);
            if iteration >= 2 {
                raw.push(elapsed);
            }
            let start = Instant::now();
            let result = input.bfs_distances(nodes[0], None)?;
            let elapsed = start.elapsed().as_secs_f64();
            assert_eq!(result.len(), count);
            assert_eq!(result[count - 1], (nodes[count - 1], (count - 1) as i64));
            if iteration >= 2 {
                bfs.push(elapsed);
            }
            let start = Instant::now();
            let result = input.dijkstra_distances(nodes[0], None, None)?;
            let elapsed = start.elapsed().as_secs_f64();
            assert_eq!(result.len(), count);
            assert_eq!(result[count - 1], (nodes[count - 1], (count - 1) as f64));
            if iteration >= 2 {
                dijkstra.push(elapsed);
            }
        }
        cases.push(json!({"nodes":count,"edges":count-1,
            "raw_bfs_seconds":raw,"prepared_bfs_seconds":bfs,"prepared_dijkstra_seconds":dijkstra}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "fixture":"directed chain; warm prepared input; two warmups, nine samples per call",
            "timed":"raw BFS with reusable buffers, prepared BFS and prepared unit-weight Dijkstra",
            "boundary":"Setup, capture, independent chain assertions and output drops outside timing. No allocation/RSS or production-scale guarantee.",
            "cases":cases
        }))?
    );
    Ok(())
}
