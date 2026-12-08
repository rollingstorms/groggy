use std::collections::BinaryHeap;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};

use crate::algorithms::pathfinding::utils::{checked_dijkstra_weights, DijkstraState};
use crate::algorithms::registry::Registry;
use crate::algorithms::{
    Algorithm, AlgorithmMetadata, AlgorithmOutput, AlgorithmParamValue, Context, CostHint,
    ParameterMetadata, ParameterType,
};
use crate::state::topology::{build_csr_from_edges_with_scratch, Csr, CsrOptions};
use crate::subgraphs::Subgraph;
use crate::types::{AttrName, AttrValue, NodeId};

#[derive(Clone, Debug)]
pub struct DijkstraShortestPath {
    start_attr: AttrName,
    weight_attr: Option<AttrName>,
    output_attr: AttrName,
}

impl DijkstraShortestPath {
    pub fn new(start_attr: AttrName, weight_attr: Option<AttrName>, output_attr: AttrName) -> Self {
        Self {
            start_attr,
            weight_attr,
            output_attr,
        }
    }

    fn metadata_template() -> AlgorithmMetadata {
        AlgorithmMetadata {
            id: "pathfinding.dijkstra".to_string(),
            name: "Dijkstra Shortest Path".to_string(),
            description: "Single-source Dijkstra shortest-path distances.".to_string(),
            version: "0.2.0".to_string(),
            cost_hint: CostHint::Linearithmic,
            supports_cancellation: true,
            parameters: vec![
                ParameterMetadata {
                    name: "start_attr".to_string(),
                    description:
                        "Attribute present on exactly one selected start node; value is ignored."
                            .to_string(),
                    value_type: ParameterType::Text,
                    required: true,
                    default_value: None,
                },
                ParameterMetadata {
                    name: "weight_attr".to_string(),
                    description: "Optional edge weight attribute (defaults to 1.0).".to_string(),
                    value_type: ParameterType::Text,
                    required: false,
                    default_value: None,
                },
                ParameterMetadata {
                    name: "output_attr".to_string(),
                    description: "Attribute name to store distances.".to_string(),
                    value_type: ParameterType::Text,
                    required: false,
                    default_value: Some(AlgorithmParamValue::Text("distance".to_string())),
                },
            ],
        }
    }

    fn resolve_source(
        &self,
        ctx: &Context,
        subgraph: &Subgraph,
        nodes: &[NodeId],
    ) -> Result<usize> {
        let mut sources = Vec::new();
        for (index, &node) in nodes.iter().enumerate() {
            if ctx
                .node_attribute(subgraph, node, &self.start_attr)?
                .is_some()
            {
                sources.push(index);
            }
        }
        if sources.len() != 1 {
            return Err(anyhow!("dijkstra requires exactly one selected node carrying start attribute {:?}; found {}", self.start_attr, sources.len()));
        }
        Ok(sources[0])
    }
}

pub(crate) fn distances(
    is_cancelled: impl Fn() -> bool,
    csr: &Csr,
    nodes: &[NodeId],
    source: usize,
    weights: &HashMap<(NodeId, NodeId), f64>,
) -> Result<Vec<(NodeId, f64)>> {
    if is_cancelled() {
        return Err(anyhow!("dijkstra cancelled"));
    }
    let mut distances = Vec::new();
    let mut heap = BinaryHeap::new();
    fill_distances(
        &is_cancelled,
        csr,
        nodes,
        source,
        |pair| {
            weights
                .get(&pair)
                .copied()
                .ok_or_else(|| anyhow!("missing checked Dijkstra weight for {pair:?}"))
        },
        &mut distances,
        &mut heap,
    )?;
    let rows = nodes
        .iter()
        .copied()
        .zip(distances)
        .filter(|(_, distance)| distance.is_finite())
        .collect();
    if is_cancelled() {
        return Err(anyhow!("dijkstra cancelled"));
    }
    Ok(rows)
}

/// Shared trusted-topology/weight kernel with reusable output and queue buffers.
pub(crate) fn fill_distances(
    is_cancelled: impl Fn() -> bool,
    csr: &Csr,
    nodes: &[NodeId],
    source: usize,
    weight: impl Fn((NodeId, NodeId)) -> Result<f64>,
    distances: &mut Vec<f64>,
    heap: &mut BinaryHeap<DijkstraState>,
) -> Result<usize> {
    if is_cancelled() {
        return Err(anyhow!("dijkstra cancelled"));
    }
    distances.clear();
    distances.resize(nodes.len(), f64::INFINITY);
    heap.clear();
    distances[source] = 0.0;
    heap.push(DijkstraState {
        cost: 0.0,
        node_idx: source,
    });
    let mut reachable = 0;
    while let Some(DijkstraState { cost, node_idx: u }) = heap.pop() {
        if is_cancelled() {
            return Err(anyhow!("dijkstra cancelled"));
        }
        if cost > distances[u] {
            continue;
        }
        reachable += 1;
        for &v in csr.neighbors(u) {
            if is_cancelled() {
                return Err(anyhow!("dijkstra cancelled"));
            }
            let candidate = cost + weight((nodes[u], nodes[v]))?;
            if !candidate.is_finite() {
                return Err(anyhow!("Dijkstra distance overflow"));
            }
            if candidate < distances[v] {
                distances[v] = candidate;
                heap.push(DijkstraState {
                    cost: candidate,
                    node_idx: v,
                });
            }
        }
    }
    if is_cancelled() {
        return Err(anyhow!("dijkstra cancelled"));
    }
    Ok(reachable)
}

impl Algorithm for DijkstraShortestPath {
    fn atomic_mutation_effects(&self) -> Option<crate::algorithms::AtomicMutationEffects> {
        Some(crate::algorithms::AtomicMutationEffects {
            accepts_staged_topology: true,
            ..Default::default()
        })
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "pathfinding.dijkstra"
    }

    fn metadata(&self) -> AlgorithmMetadata {
        Self::metadata_template()
    }

    fn execute(&self, ctx: &mut Context, subgraph: Subgraph) -> Result<Subgraph> {
        let frame = crate::algorithms::read::AlgorithmFrame::new(ctx, subgraph)?;
        let subgraph = frame.scope();
        let t0 = Instant::now();
        if ctx.is_cancelled() {
            return Err(anyhow!("dijkstra cancelled"));
        }
        let weights = checked_dijkstra_weights(ctx, subgraph, self.weight_attr.as_ref())?;

        // Phase 1: Collect nodes
        let nodes_start = Instant::now();
        let nodes = subgraph.ordered_nodes();
        ctx.record_call("dijkstra.collect_nodes", nodes_start.elapsed());
        ctx.record_stat("dijkstra.count.input_nodes", nodes.len() as f64);
        let source = self.resolve_source(ctx, subgraph, &nodes)?;

        // Phase 2: Build indexer
        let idx_start = Instant::now();
        let mut node_to_index = rustc_hash::FxHashMap::default();
        node_to_index.reserve(nodes.len());
        for (i, &node) in nodes.iter().enumerate() {
            node_to_index.insert(node, i);
        }
        ctx.record_call("dijkstra.build_indexer", idx_start.elapsed());

        // Phase 3: Build or retrieve CSR
        let add_reverse = !subgraph.read_is_directed();
        let csr = if let Some(cached) = subgraph.csr_cache_get(add_reverse) {
            ctx.record_call("dijkstra.csr_cache_hit", std::time::Duration::from_nanos(0));
            cached
        } else {
            let csr_start = Instant::now();

            let edges = subgraph.ordered_edges();
            let endpoints = subgraph.endpoint_read();

            let mut csr = Csr::default();
            let csr_time = build_csr_from_edges_with_scratch(
                &mut csr,
                nodes.len(),
                edges.iter().copied(),
                |nid| node_to_index.get(&nid).copied(),
                |eid| endpoints.get(eid).ok(),
                CsrOptions {
                    add_reverse_edges: add_reverse,
                    sort_neighbors: false,
                },
            );
            ctx.record_call("dijkstra.csr_cache_miss", csr_start.elapsed());
            ctx.record_call("dijkstra.build_csr", csr_time);
            let csr = Arc::new(csr);
            subgraph.csr_cache_store(add_reverse, csr.clone());
            csr
        };

        // Phase 3: Execute Dijkstra (will use cached CSR automatically)
        let compute_start = Instant::now();
        let distances = distances(|| ctx.is_cancelled(), &csr, &nodes, source, &weights)?;
        ctx.emit_iteration(0, distances.len());
        ctx.record_call("dijkstra.compute", compute_start.elapsed());
        ctx.record_stat("dijkstra.count.reached_nodes", distances.len() as f64);
        if ctx.is_cancelled() {
            return Err(anyhow!("dijkstra cancelled"));
        }

        // Phase 4: Write results
        if ctx.persist_results() {
            let attr_values: Vec<(NodeId, AttrValue)> = distances
                .iter()
                .map(|&(node, cost)| {
                    if !cost.is_finite() {
                        return Err(anyhow!(
                            "Dijkstra distance for node {node} exceeds finite f64 property range"
                        ));
                    }
                    Ok((node, AttrValue::Float64(cost)))
                })
                .collect::<Result<_>>()?;

            {
                let started = Instant::now();
                let result =
                    ctx.attach_node_column(subgraph, self.output_attr.clone(), attr_values);
                ctx.record_call("dijkstra.write_attributes", started.elapsed());
                result
            }
            .map_err(|err| anyhow!("failed to persist dijkstra distances: {err}"))?;
        } else {
            ctx.add_output(
                "pathfinding.dijkstra.distances",
                AlgorithmOutput::NodeScores(distances),
            );
        }

        ctx.record_duration("dijkstra.total_execution", t0.elapsed());
        Ok(frame.finish())
    }
}

pub fn register(registry: &Registry) -> Result<()> {
    let metadata = DijkstraShortestPath::metadata_template();
    let id = metadata.id.clone();
    registry.register_with_metadata(id.as_str(), metadata, |spec| {
        let start_attr = spec.params.expect_text("start_attr")?.to_string();
        let weight_attr = spec.params.get_text("weight_attr").map(|s| s.to_string());
        let output_attr = spec
            .params
            .get_text("output_attr")
            .unwrap_or("distance")
            .to_string();
        Ok(Box::new(DijkstraShortestPath::new(
            start_attr.into(),
            weight_attr.map(AttrName::from),
            output_attr.into(),
        )) as Box<dyn Algorithm>)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::Context;
    use crate::api::graph::Graph;
    use crate::ownership::OwnerCell;
    use crate::traits::SubgraphOperations;
    use std::collections::HashSet;
    use std::sync::Arc;

    #[test]
    fn dijkstra_finds_shortest_distance() {
        let mut graph = Graph::new_manual();
        let a = graph.add_node().unwrap();
        let b = graph.add_node().unwrap();
        let c = graph.add_node().unwrap();

        graph.add_edge(a, b).unwrap();
        graph.add_edge(b, c).unwrap();
        graph.add_edge(a, c).unwrap();

        graph
            .set_node_attr(a, "source".into(), AttrValue::Bool(true))
            .unwrap();

        let nodes: HashSet<NodeId> = [a, b, c].into_iter().collect();
        let subgraph =
            Subgraph::from_nodes(Arc::new(OwnerCell::new(graph)), nodes, "test".into()).unwrap();

        let algo = DijkstraShortestPath::new("source".into(), None, "distance".into());
        let mut ctx = Context::new();
        let result = algo.execute(&mut ctx, subgraph).unwrap();

        let attr_name: AttrName = "distance".to_string();
        let dist_c = result.get_node_attribute(c, &attr_name).unwrap().unwrap();
        if let AttrValue::Float64(distance) = dist_c {
            assert!((distance - 1.0).abs() <= f64::EPSILON);
        } else {
            panic!("expected float distance");
        }
    }
}
