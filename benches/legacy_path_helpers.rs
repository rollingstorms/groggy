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
    if std::env::var_os("GROGGY_PRIMED_NEIGHBORHOOD_CONTROLS").is_some() {
        return primed_neighborhood_controls();
    }
    if std::env::var_os("GROGGY_SAMPLER_READ_CONTROLS").is_some() {
        return sampler_read_controls();
    }
    if std::env::var_os("GROGGY_ENTITY_READ_CONTROLS").is_some() {
        return entity_read_controls();
    }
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

// Both modes perform the same correct immutable helper work. Holding a source
// view explicitly excludes its initial capture from warm-call time.
fn entity_read_controls() -> Result<(), Box<dyn std::error::Error>> {
    use groggy::{
        entities::Node,
        traits::{NodeOperations, SubgraphOperations},
    };
    let mut cases = Vec::new();
    for count in [128usize, 2_048] {
        for attributes in [false, true] {
            let mut graph = Graph::new_directed_manual();
            let nodes = graph.add_nodes(count)?;
            for pair in nodes.windows(2) {
                graph.add_edge(pair[0], pair[1])?;
            }
            if attributes {
                graph.set_node_attrs(std::collections::HashMap::from([(
                    "score".into(),
                    nodes
                        .iter()
                        .map(|&id| (id, AttrValue::Float64(id as f64 + 0.25)))
                        .collect(),
                )]))?;
            }
            let owner = graph.into_shared();
            let node = Node::new(nodes[0], owner.clone())?;
            for method in ["neighborhood", "paths"] {
                let invoke = || -> groggy::GraphResult<Vec<Box<dyn SubgraphOperations>>> {
                    if method == "neighborhood" {
                        Ok(vec![node.neighborhood(1)?])
                    } else {
                        node.shortest_paths(&[nodes[count / 2], nodes[count - 1], nodes[count - 1]])
                    }
                };
                let verify = |results: &[Box<dyn SubgraphOperations>]| -> groggy::GraphResult<()> {
                    assert_eq!(results.len(), if method == "neighborhood" { 1 } else { 3 });
                    for (i, result) in results.iter().enumerate() {
                        assert!(result.frozen_view().is_some());
                        let expected = if method == "neighborhood" {
                            2
                        } else if i == 0 {
                            count / 2 + 1
                        } else {
                            count
                        };
                        assert_eq!(result.node_count(), expected);
                        assert_eq!(result.edge_count(), expected - 1);
                        if attributes {
                            assert_eq!(
                                result.get_node_attribute(nodes[0], &"score".into())?,
                                Some(AttrValue::Float64(nodes[0] as f64 + 0.25))
                            );
                        }
                    }
                    Ok(())
                };
                verify(&invoke()?)?;
                let mut samples = Vec::new();
                for repeat in 0..7 {
                    for step in 0..2 {
                        let retained = (repeat + step) % 2 == 1;
                        let held = if retained {
                            Some(owner.borrow().view()?)
                        } else {
                            None
                        };
                        let start = Instant::now();
                        let results = invoke()?;
                        let seconds = start.elapsed().as_secs_f64();
                        verify(&results)?;
                        samples.push(json!({"retained_default_view":retained,"seconds":seconds}));
                        drop(results);
                        drop(held);
                    }
                }
                cases.push(json!({"nodes":count,"attributes":attributes,"method":method,"samples":samples}));
            }
        }
    }
    println!(
        "{}",
        json!({"scope":"Same correct native immutable NodeOperations helpers, cold capture versus explicitly retained shared default source. Two chain sizes, optional scalar properties, seven samples/mode in alternating order. Fixtures/warmup/validation/output destruction excluded; retained mode also excludes the initial capture. Cold source values/topology must be captured for immutable output. No broken connected-result baseline, allocation/RSS measurement or universal performance claim.","cases":cases})
    );
    Ok(())
}

fn sampler_read_controls() -> Result<(), Box<dyn std::error::Error>> {
    use groggy::{
        subgraphs::NeighborhoodSubgraph,
        traits::{NeighborhoodOperations, SubgraphOperations},
    };
    fn invoke(
        graph: &mut Graph,
        method: &str,
        nodes: &[usize],
    ) -> groggy::GraphResult<Vec<NeighborhoodSubgraph>> {
        match method {
            "single" => Ok(vec![graph.neighborhood(nodes[0])?]),
            "multi" => Ok(graph
                .multi_neighborhood(&[nodes[0], nodes[nodes.len() / 2], nodes[0]])?
                .neighborhoods),
            "k_hop" => Ok(vec![graph.k_hop_neighborhood(nodes[0], 2)?]),
            _ => {
                Ok(vec![graph.unified_neighborhood(
                    &[nodes[0], nodes[nodes.len() / 2]],
                    2,
                )?])
            }
        }
    }
    let mut cases = Vec::new();
    for count in [128usize, 2_048] {
        for attributes in [false, true] {
            for shared_owner in [false, true] {
                let mut graph = Graph::new_directed_manual();
                let nodes = graph.add_nodes(count)?;
                graph.add_edges(&nodes.windows(2).map(|p| (p[0], p[1])).collect::<Vec<_>>())?;
                if attributes {
                    graph.set_node_attrs(std::collections::HashMap::from([(
                        "score".into(),
                        nodes
                            .iter()
                            .map(|&id| (id, AttrValue::Float64(id as f64 + 0.25)))
                            .collect(),
                    )]))?;
                }
                let mut standalone = Some(graph);
                let owner = if shared_owner {
                    Some(standalone.take().expect("fixture").into_shared())
                } else {
                    None
                };
                for method in ["single", "multi", "k_hop", "unified"] {
                    let verify = |results: &[NeighborhoodSubgraph]| -> groggy::GraphResult<()> {
                        assert_eq!(results.len(), if method == "multi" { 3 } else { 1 });
                        for result in results {
                            assert!(result.frozen_view().is_some());
                            let expected = match method {
                                "single" | "multi" => 2,
                                "k_hop" => 3,
                                _ => 6,
                            };
                            assert_eq!(result.node_count(), expected);
                            assert_eq!(
                                result.edge_count(),
                                if method == "unified" { 4 } else { expected - 1 }
                            );
                            if attributes {
                                let center = result.central_nodes()[0];
                                assert_eq!(
                                    result.get_node_attribute(center, &"score".into())?,
                                    Some(AttrValue::Float64(center as f64 + 0.25))
                                );
                            }
                        }
                        Ok(())
                    };
                    let warmup = if let Some(owner) = &owner {
                        invoke(&mut owner.borrow_mut(), method, &nodes)?
                    } else {
                        invoke(standalone.as_mut().expect("fixture"), method, &nodes)?
                    };
                    verify(&warmup)?;
                    drop(warmup);
                    let mut samples = Vec::new();
                    for repeat in 0..7 {
                        for step in 0..2 {
                            let retained = (repeat + step) % 2 == 1;
                            let held = if retained {
                                Some(if let Some(owner) = &owner {
                                    owner.borrow().view()?
                                } else {
                                    standalone.as_ref().expect("fixture").view()?
                                })
                            } else {
                                None
                            };
                            let start = Instant::now();
                            let results = if let Some(owner) = &owner {
                                invoke(&mut owner.borrow_mut(), method, &nodes)?
                            } else {
                                invoke(standalone.as_mut().expect("fixture"), method, &nodes)?
                            };
                            let seconds = start.elapsed().as_secs_f64();
                            verify(&results)?;
                            samples
                                .push(json!({"retained_default_view":retained,"seconds":seconds}));
                            drop(results);
                            drop(held);
                        }
                    }
                    cases.push(json!({"nodes":count,"attributes":attributes,"shared_owner":shared_owner,"method":method,"samples":samples}));
                }
            }
        }
    }
    println!(
        "{}",
        json!({"scope":"Correct frozen Graph neighborhood helpers: standalone/shared owner; cold versus caller-retained default source.32 cases/448 observations,seven per mode alternating. Fixture,warmup,source/result checks and final destruction excluded; retained source acquisition excluded. No broken-output baseline,allocation/RSS/peak or production budget claim.","cases":cases})
    );
    Ok(())
}

fn primed_neighborhood_controls() -> Result<(), Box<dyn std::error::Error>> {
    use groggy::{entities::Node, traits::NodeOperations};
    let mut cases = Vec::new();
    for count in [128usize, 2_048] {
        for attributes in [false, true] {
            let mut graph = Graph::new_directed_manual();
            let nodes = graph.add_nodes(count)?;
            graph.add_edges(&nodes.windows(2).map(|p| (p[0], p[1])).collect::<Vec<_>>())?;
            if attributes {
                graph.set_node_attrs(std::collections::HashMap::from([(
                    "score".into(),
                    nodes
                        .iter()
                        .map(|&id| (id, AttrValue::Float64(id as f64 + 0.25)))
                        .collect(),
                )]))?;
            }
            let owner = graph.into_shared();
            let node = Node::new(nodes[0], owner.clone())?;
            let mut samples = Vec::new();
            for repeat in 0..7 {
                for step in 0..2 {
                    let primed = (repeat + step) % 2 == 1;
                    let held = owner.borrow().view()?;
                    if primed {
                        let prepared = held.within_hops(
                            &[nodes[0]],
                            1,
                            groggy::query::TraversalDirection::Outgoing,
                        )?;
                        assert_eq!(prepared.node_count(), 2);
                        assert_eq!(prepared.edge_count(), 1);
                        drop(prepared);
                    }
                    let start = Instant::now();
                    let result = node.neighborhood(1)?;
                    let seconds = start.elapsed().as_secs_f64();
                    assert_eq!(result.node_count(), 2);
                    assert_eq!(result.edge_count(), 1);
                    assert!(result.frozen_view().is_some());
                    if attributes {
                        assert_eq!(
                            result.get_node_attribute(nodes[0], &"score".into())?,
                            Some(AttrValue::Float64(nodes[0] as f64 + 0.25))
                        );
                    }
                    samples.push(json!({"primed_source_query":primed,"seconds":seconds}));
                    drop(result);
                    drop(held);
                }
            }
            cases.push(json!({"nodes":count,"attributes":attributes,"samples":samples}));
        }
    }
    println!(
        "{}",
        json!({"scope":"Same current correct Node neighborhood; both modes hold a default capture outside timing. Primed mode also performs and drops one checked neighborhood query before timing while retaining the source.4 cases/56 observations,seven per mode alternating. Includes first index work in unprimed; does not isolate index allocation from CPU-cache effects. Setup,priming,full checks and final destruction excluded; no allocation/RSS/old-runtime speedup or budget claim.","cases":cases})
    );
    Ok(())
}
