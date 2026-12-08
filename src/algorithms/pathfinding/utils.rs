use std::collections::BinaryHeap;
use std::collections::HashMap;
use std::collections::VecDeque;

#[cfg(test)]
use rustc_hash::FxHashMap;

use crate::state::topology::Csr;
use crate::subgraphs::Subgraph;
use crate::traits::SubgraphOperations;
use crate::types::{AttrName, NodeId};

/// Efficient NodeId → dense index mapper (used by CSR-optimized functions)
#[cfg(test)]
enum NodeIndexer {
    Dense { min_id: NodeId, indices: Vec<u32> },
    Sparse(FxHashMap<NodeId, usize>),
}

#[cfg(test)]
impl NodeIndexer {
    fn new(nodes: &[NodeId]) -> Self {
        if nodes.is_empty() {
            return Self::Sparse(FxHashMap::default());
        }

        let min = *nodes.iter().min().unwrap();
        let max = *nodes.iter().max().unwrap();
        let span = (max - min) as usize + 1;

        if span <= nodes.len() * 3 / 2 {
            let mut indices = vec![u32::MAX; span];
            for (i, &node) in nodes.iter().enumerate() {
                indices[(node - min) as usize] = i as u32;
            }
            Self::Dense {
                min_id: min,
                indices,
            }
        } else {
            let mut map = FxHashMap::default();
            map.reserve(nodes.len());
            for (i, &node) in nodes.iter().enumerate() {
                map.insert(node, i);
            }
            Self::Sparse(map)
        }
    }

    fn get(&self, node: NodeId) -> Option<usize> {
        match self {
            Self::Dense { min_id, indices } => {
                let offset = node.checked_sub(*min_id)? as usize;
                indices.get(offset).and_then(|&idx| {
                    if idx == u32::MAX {
                        None
                    } else {
                        Some(idx as usize)
                    }
                })
            }
            Self::Sparse(map) => map.get(&node).copied(),
        }
    }
}

/// Reachable hop distances over one captured selection.
/// Invalid or inactive selections and out-of-selection sources return an error.
pub fn try_bfs_layers(
    subgraph: &Subgraph,
    source: NodeId,
) -> crate::GraphResult<HashMap<NodeId, usize>> {
    subgraph
        .pin_view()?
        .bfs_distances(source)?
        .into_iter()
        .map(|(node, distance)| {
            usize::try_from(distance)
                .map(|distance| (node, distance))
                .map_err(|_| crate::GraphError::InvalidInput("BFS distance overflow".into()))
        })
        .collect()
}

/// Compatibility helper: returns an empty map on invalid input, never partial results.
/// Use [`try_bfs_layers`] to distinguish failure from an empty result.
pub fn bfs_layers(subgraph: &Subgraph, source: NodeId) -> HashMap<NodeId, usize> {
    try_bfs_layers(subgraph, source).unwrap_or_default()
}

/// Checked callback-weighted distances over one captured selection.
/// The callback is evaluated once per selected adjacency occurrence, including
/// unreachable components. All weights must be finite and nonnegative; parallel
/// occurrences use their minimum weight. Distance overflow fails the whole call.
/// Callback values are caller-owned; graph topology is pinned before invocation.
pub fn try_dijkstra<SF>(
    subgraph: &Subgraph,
    source: NodeId,
    mut weight_fn: SF,
) -> crate::GraphResult<HashMap<NodeId, f64>>
where
    SF: FnMut(NodeId, NodeId) -> f64,
{
    let input = subgraph.pin_view()?.algorithm_input()?;
    let nodes = input.node_ids();
    let source_index = nodes
        .binary_search(&source)
        .map_err(|_| crate::GraphError::node_not_found(source, "Dijkstra selected subgraph"))?;
    let mut weights: HashMap<_, f64> = HashMap::new();
    for (row, &u) in nodes.iter().enumerate() {
        for &neighbor in input.csr().neighbors(row) {
            let v = nodes[neighbor];
            let weight = weight_fn(u, v);
            if !weight.is_finite() || weight < 0.0 {
                return Err(crate::GraphError::InvalidInput(format!(
                    "Dijkstra weight for ({u}, {v}) must be finite and nonnegative"
                )));
            }
            weights
                .entry((u, v))
                .and_modify(|old| *old = old.min(weight))
                .or_insert(weight);
        }
    }
    super::dijkstra::distances(|| false, input.csr(), nodes, source_index, &weights)
        .map(|rows| rows.into_iter().collect())
        .map_err(|error| crate::GraphError::InvalidInput(error.to_string()))
}

/// Compatibility helper: returns an empty map on invalid input, never partial results.
/// Use [`try_dijkstra`] for explicit errors, including invalid callback weights.
pub fn dijkstra<SF>(subgraph: &Subgraph, source: NodeId, weight_fn: SF) -> HashMap<NodeId, f64>
where
    SF: FnMut(NodeId, NodeId) -> f64,
{
    try_dijkstra(subgraph, source, weight_fn).unwrap_or_default()
}

/// Validate selected entities and build minimum weights per traversable pair.
/// Distance-only kernels can collapse parallel weights without losing the minimum.
pub(crate) fn checked_dijkstra_weights(
    ctx: &crate::algorithms::Context,
    subgraph: &Subgraph,
    attr: Option<&AttrName>,
) -> crate::GraphResult<HashMap<(NodeId, NodeId), f64>> {
    if let Some(view) = subgraph.frozen_view() {
        return crate::query::weights::checked_pairs(
            &subgraph.ordered_edges(),
            view.is_directed(),
            |edge| view.edge_endpoints(edge),
            |edge| {
                Ok(attr.and_then(|name| {
                    ctx.property_batch
                        .as_ref()
                        .and_then(|batch| batch.get(false, edge, name))
                        .or_else(|| {
                            view.read_state()
                                .snapshot()
                                .edge_attributes
                                .get(&edge)
                                .and_then(|attrs| attrs.get(name))
                        })
                }))
            },
        );
    }
    let reference = subgraph.graph();
    let graph = reference.borrow();
    for &node in subgraph.node_set() {
        if !graph.has_node(node) {
            return Err(crate::GraphError::node_not_found(
                node,
                "Dijkstra selected subgraph",
            ));
        }
    }
    let edges = subgraph.ordered_edges();
    let pool = graph.pool();
    crate::query::weights::checked_pairs(
        &edges,
        graph.is_directed(),
        |edge| {
            let (u, v) = graph.edge_endpoints(edge)?;
            if !subgraph.node_set().contains(&u) || !subgraph.node_set().contains(&v) {
                return Err(crate::GraphError::InvalidInput(format!(
                    "edge {edge} has an endpoint outside the selected subgraph"
                )));
            }
            Ok((u, v))
        },
        |edge| {
            if let Some(value) = attr.and_then(|name| {
                ctx.property_batch
                    .as_ref()
                    .and_then(|batch| batch.get(false, edge, name))
            }) {
                return Ok(Some(value));
            }
            attr.and_then(|name| {
                graph
                    .space()
                    .get_edge_attr_index(edge, name)
                    .map(|index| (name, index))
            })
            .map(|(name, index)| {
                pool.get_attr_by_index(name, index, false).ok_or_else(|| {
                    crate::GraphError::InvalidInput(format!(
                        "Invalid weight reference for edge {edge}"
                    ))
                })
            })
            .transpose()
        },
    )
}

/// Checked Dijkstra weights from captured properties, with minimum parallel
/// weights and reverse pairs for undirected selections. Missing weights are one;
/// explicit null, nonnumeric, negative and nonfinite values fail the whole call.
pub fn try_collect_edge_weights(
    subgraph: &Subgraph,
    attr: &AttrName,
) -> crate::GraphResult<HashMap<(NodeId, NodeId), f64>> {
    subgraph
        .pin_view()?
        .algorithm_input()?
        .checked_weights(Some(attr.as_str()))
}

/// Compatibility collector over captured properties. Omits absent/nonnumeric
/// attributes, keeps stored endpoint orientation and lets the greatest edge ID
/// win for parallel pairs. Invalid selections return an empty map.
/// Use [`try_collect_edge_weights`] for checked Dijkstra weight semantics.
pub fn collect_edge_weights(
    subgraph: &Subgraph,
    attr: &AttrName,
) -> HashMap<(NodeId, NodeId), f64> {
    let Ok(view) = subgraph.pin_view() else {
        return HashMap::new();
    };
    let mut weights = HashMap::new();
    let attributes = &view.read_state().snapshot().edge_attributes;
    for edge in view.edge_ids() {
        if let (Ok(pair), Some(weight)) = (
            view.edge_endpoints(edge),
            attributes
                .get(&edge)
                .and_then(|values| values.get(attr))
                .and_then(crate::storage::numeric::scalar::attribute_number),
        ) {
            weights.insert(pair, weight.as_f64());
        }
    }
    weights
}

/// Validate raw topology and its dense-index-to-node-ID mapping.
fn validate_csr_input(csr: &Csr, nodes: &[NodeId], source: usize) -> crate::GraphResult<()> {
    csr.validate()?;
    if nodes.len() != csr.node_count() || source >= nodes.len() {
        return Err(crate::GraphError::InvalidInput(
            "CSR nodes must match row count and source must be in range".into(),
        ));
    }
    // Captured inputs normally supply ascending IDs. Verify that ordering once
    // rather than allocate an identity set on every raw read. Arbitrary row
    // mappings remain supported by the fallback below.
    if nodes.windows(2).all(|pair| pair[0] < pair[1]) {
        return Ok(());
    }
    let mut seen = rustc_hash::FxHashSet::default();
    if nodes.iter().any(|&node| !seen.insert(node)) {
        return Err(crate::GraphError::InvalidInput(
            "CSR node IDs must be unique".into(),
        ));
    }
    Ok(())
}

/// Checked BFS over caller-owned CSR buffers and unique node IDs.
/// Validates all rows, including unreachable rows, before traversing. Empty graphs
/// have no valid source. Distances use `usize::MAX` for unreachable rows. Queue and
/// distance capacities are reused (and may grow); both buffers clear on error.
/// Raw CSR has no owner/liveness/direction metadata: callers must supply the
/// intended topology, or use a captured `AlgorithmRead`/Subgraph instead.
pub fn try_bfs_layers_csr(
    csr: &Csr,
    nodes: &[NodeId],
    source_idx: usize,
    distances: &mut Vec<usize>,
    queue: &mut VecDeque<usize>,
) -> crate::GraphResult<usize> {
    let result = validate_csr_input(csr, nodes, source_idx).and_then(|()| {
        super::bfs_dfs::fill_bfs_distances(|| false, csr, source_idx, distances, queue)
            .map_err(|error| crate::GraphError::InvalidInput(error.to_string()))
    });
    if result.is_err() {
        distances.clear();
        queue.clear();
    }
    result
}

/// Compatibility BFS: returns zero and clears buffers on invalid input.
/// Use [`try_bfs_layers_csr`] for explicit validation errors.
pub fn bfs_layers_csr(
    csr: &Csr,
    nodes: &[NodeId],
    source_idx: usize,
    distances: &mut Vec<usize>,
    queue: &mut VecDeque<usize>,
) -> usize {
    try_bfs_layers_csr(csr, nodes, source_idx, distances, queue).unwrap_or_default()
}

#[derive(Copy, Clone, Debug)]
/// Opaque reusable priority-queue entry for the public CSR Dijkstra helpers.
/// Entries are created and consumed by the traversal kernel.
pub struct DijkstraState {
    pub(crate) cost: f64,
    pub(crate) node_idx: usize,
}

impl Eq for DijkstraState {}

impl PartialEq for DijkstraState {
    fn eq(&self, other: &Self) -> bool {
        self.node_idx == other.node_idx && self.cost.total_cmp(&other.cost).is_eq()
    }
}

impl Ord for DijkstraState {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| self.node_idx.cmp(&other.node_idx))
    }
}

impl PartialOrd for DijkstraState {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Checked Dijkstra over caller-owned CSR and unique node IDs.
/// Validates all traversable weights, including unreachable rows: finite and
/// nonnegative, with missing pairs defaulting to one. Map entries not present in
/// CSR are ignored. CSR controls direction; parallel occurrences share a pair's
/// weight and self-loops are retained. Nonfinite accumulated distances reject.
/// Distances use infinity for unreachable rows. Both reusable buffers clear on
/// any error, retaining capacity. Raw buffers carry no graph liveness metadata.
pub fn try_dijkstra_csr(
    csr: &Csr,
    nodes: &[NodeId],
    source_idx: usize,
    weight_map: Option<&HashMap<(NodeId, NodeId), f64>>,
    distances: &mut Vec<f64>,
    heap: &mut BinaryHeap<DijkstraState>,
) -> crate::GraphResult<usize> {
    let weight = |pair| {
        weight_map
            .and_then(|map| map.get(&pair))
            .copied()
            .unwrap_or(1.0)
    };
    let result = validate_csr_input(csr, nodes, source_idx).and_then(|()| {
        for (u, &node) in nodes.iter().enumerate() {
            for &v in csr.neighbors(u) {
                let value = weight((node, nodes[v]));
                if !value.is_finite() || value < 0.0 {
                    return Err(crate::GraphError::InvalidInput(format!(
                        "Dijkstra weight for ({node}, {}) must be finite and nonnegative",
                        nodes[v]
                    )));
                }
            }
        }
        super::dijkstra::fill_distances(
            || false,
            csr,
            nodes,
            source_idx,
            |pair| Ok(weight(pair)),
            distances,
            heap,
        )
        .map_err(|error| crate::GraphError::InvalidInput(error.to_string()))
    });
    if result.is_err() {
        distances.clear();
        heap.clear();
    }
    result
}

/// Compatibility Dijkstra: returns zero and clears buffers on invalid input.
/// Use [`try_dijkstra_csr`] for explicit errors, including distance overflow.
pub fn dijkstra_csr(
    csr: &Csr,
    nodes: &[NodeId],
    source_idx: usize,
    weight_map: Option<&HashMap<(NodeId, NodeId), f64>>,
    distances: &mut Vec<f64>,
    heap: &mut BinaryHeap<DijkstraState>,
) -> usize {
    try_dijkstra_csr(csr, nodes, source_idx, weight_map, distances, heap).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::graph::Graph;
    use crate::ownership::OwnerCell;
    use crate::state::topology::{build_csr_from_edges_with_scratch, CsrOptions};
    use crate::subgraphs::Subgraph;
    use std::collections::HashSet;
    use std::sync::Arc;

    fn create_test_graph() -> (Graph, Vec<NodeId>) {
        let mut g = Graph::new_manual();
        // Create a simple graph: 0 -> 1 -> 2
        //                          |    |
        //                          v    v
        //                          3    4
        let mut nodes = Vec::new();
        for _ in 0..5 {
            nodes.push(g.add_node().unwrap());
        }
        g.add_edge(nodes[0], nodes[1]).unwrap();
        g.add_edge(nodes[1], nodes[2]).unwrap();
        g.add_edge(nodes[0], nodes[3]).unwrap();
        g.add_edge(nodes[1], nodes[4]).unwrap();
        (g, nodes)
    }

    #[test]
    fn test_bfs_csr_matches_legacy() {
        let (graph, test_nodes) = create_test_graph();
        let node_set: HashSet<NodeId> = test_nodes.iter().copied().collect();
        let subgraph =
            Subgraph::from_nodes(Arc::new(OwnerCell::new(graph)), node_set, "test".into()).unwrap();

        let source = test_nodes[0];

        // Legacy BFS
        let legacy_result = bfs_layers(&subgraph, source);

        // CSR BFS
        let nodes = subgraph.ordered_nodes();
        let indexer = NodeIndexer::new(&nodes);
        let edges = subgraph.ordered_edges();

        let mut csr = Csr::default();
        let graph_ref = subgraph.graph();
        let graph_borrow = graph_ref.borrow();

        build_csr_from_edges_with_scratch(
            &mut csr,
            nodes.len(),
            edges.iter().copied(),
            |nid| indexer.get(nid),
            |eid| graph_borrow.edge_endpoints(eid).ok(),
            CsrOptions {
                add_reverse_edges: false,
                sort_neighbors: false,
            },
        );

        let source_idx = indexer.get(source).unwrap();
        let mut distances = Vec::new();
        let mut queue = VecDeque::new();
        let reachable = bfs_layers_csr(&csr, &nodes, source_idx, &mut distances, &mut queue);

        // Compare results
        assert_eq!(reachable, legacy_result.len());
        for (i, &node) in nodes.iter().enumerate() {
            let csr_dist = distances[i];
            let legacy_dist = legacy_result.get(&node);

            if csr_dist == usize::MAX {
                assert!(legacy_dist.is_none(), "Node {} should be unreachable", node);
            } else {
                assert_eq!(
                    Some(&csr_dist),
                    legacy_dist,
                    "Distance mismatch for node {}",
                    node
                );
            }
        }
    }

    #[test]
    fn test_dijkstra_csr_matches_legacy() {
        let (graph, test_nodes) = create_test_graph();
        let node_set: HashSet<NodeId> = test_nodes.iter().copied().collect();
        let subgraph =
            Subgraph::from_nodes(Arc::new(OwnerCell::new(graph)), node_set, "test".into()).unwrap();

        let source = test_nodes[0];

        // Legacy Dijkstra (unweighted)
        let legacy_result = dijkstra(&subgraph, source, |_, _| 1.0);

        // CSR Dijkstra
        let nodes = subgraph.ordered_nodes();
        let indexer = NodeIndexer::new(&nodes);
        let edges = subgraph.ordered_edges();

        let mut csr = Csr::default();
        let graph_ref = subgraph.graph();
        let graph_borrow = graph_ref.borrow();

        build_csr_from_edges_with_scratch(
            &mut csr,
            nodes.len(),
            edges.iter().copied(),
            |nid| indexer.get(nid),
            |eid| graph_borrow.edge_endpoints(eid).ok(),
            CsrOptions {
                add_reverse_edges: false,
                sort_neighbors: false,
            },
        );

        let source_idx = indexer.get(source).unwrap();
        let mut distances = Vec::new();
        let mut heap = BinaryHeap::new();
        let reachable = dijkstra_csr(&csr, &nodes, source_idx, None, &mut distances, &mut heap);

        // Compare results
        assert_eq!(reachable, legacy_result.len());
        for (i, &node) in nodes.iter().enumerate() {
            let csr_dist = distances[i];
            let legacy_dist = legacy_result.get(&node).copied();

            if csr_dist.is_infinite() {
                assert!(
                    legacy_dist.is_none() || legacy_dist == Some(f64::INFINITY),
                    "Node {} should be unreachable",
                    node
                );
            } else {
                assert!(
                    (csr_dist - legacy_dist.unwrap()).abs() < 1e-6,
                    "Distance mismatch for node {}: CSR={}, legacy={:?}",
                    node,
                    csr_dist,
                    legacy_dist
                );
            }
        }
    }

    #[test]
    fn test_bfs_csr_reachability() {
        let mut g = Graph::new_manual();
        // Disconnected graph: 0-1-2  3-4
        let mut test_nodes = Vec::new();
        for _ in 0..5 {
            test_nodes.push(g.add_node().unwrap());
        }
        g.add_edge(test_nodes[0], test_nodes[1]).unwrap();
        g.add_edge(test_nodes[1], test_nodes[2]).unwrap();
        g.add_edge(test_nodes[3], test_nodes[4]).unwrap();

        let node_set: HashSet<NodeId> = test_nodes.iter().copied().collect();
        let subgraph =
            Subgraph::from_nodes(Arc::new(OwnerCell::new(g)), node_set, "test".into()).unwrap();

        let nodes = subgraph.ordered_nodes();
        let indexer = NodeIndexer::new(&nodes);
        let edges = subgraph.ordered_edges();

        let mut csr = Csr::default();
        let graph_ref = subgraph.graph();
        let graph_borrow = graph_ref.borrow();

        build_csr_from_edges_with_scratch(
            &mut csr,
            nodes.len(),
            edges.iter().copied(),
            |nid| indexer.get(nid),
            |eid| graph_borrow.edge_endpoints(eid).ok(),
            CsrOptions {
                add_reverse_edges: false,
                sort_neighbors: false,
            },
        );

        // BFS from node 0 should reach 0, 1, 2 (3 nodes)
        let source_idx = indexer.get(test_nodes[0]).unwrap();
        let mut distances = Vec::new();
        let mut queue = VecDeque::new();
        let reachable = bfs_layers_csr(&csr, &nodes, source_idx, &mut distances, &mut queue);

        assert_eq!(reachable, 3);

        // Nodes 0, 1, 2 should be reachable
        assert_ne!(distances[indexer.get(test_nodes[0]).unwrap()], usize::MAX);
        assert_ne!(distances[indexer.get(test_nodes[1]).unwrap()], usize::MAX);
        assert_ne!(distances[indexer.get(test_nodes[2]).unwrap()], usize::MAX);

        // Nodes 3, 4 should be unreachable
        assert_eq!(distances[indexer.get(test_nodes[3]).unwrap()], usize::MAX);
        assert_eq!(distances[indexer.get(test_nodes[4]).unwrap()], usize::MAX);
    }

    #[test]
    fn test_bfs_auto_uses_csr() {
        let (graph, test_nodes) = create_test_graph();
        let node_set: HashSet<NodeId> = test_nodes.iter().copied().collect();
        let subgraph =
            Subgraph::from_nodes(Arc::new(OwnerCell::new(graph)), node_set, "test".into()).unwrap();

        let source = test_nodes[0];

        // Build CSR in cache
        let nodes = subgraph.ordered_nodes();
        let indexer = NodeIndexer::new(&nodes);
        let edges = subgraph.ordered_edges();
        let mut csr = Csr::default();
        let graph_ref = subgraph.graph();
        let graph_borrow = graph_ref.borrow();

        build_csr_from_edges_with_scratch(
            &mut csr,
            nodes.len(),
            edges.iter().copied(),
            |nid| indexer.get(nid),
            |eid| graph_borrow.edge_endpoints(eid).ok(),
            CsrOptions {
                add_reverse_edges: false,
                sort_neighbors: false,
            },
        );
        subgraph.csr_cache_store(false, std::sync::Arc::new(csr));

        // Now call bfs_layers - it should use CSR path
        let result = bfs_layers(&subgraph, source);

        // Verify we got results
        assert!(!result.is_empty());
        assert_eq!(result.get(&source), Some(&0));
    }
}
