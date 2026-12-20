//! Read-only graph traversal, pathfinding and weak components.
//!
//! Traversals use active GraphSpace membership and shared column predicates.
//! Adjacency preparation and deterministic neighbor sorting have their own costs;
//! accepted-node limits do not bound snapshot/preflight work. Execution is serial.
//! TraversalConfig retains compatibility fields, not enforced resource limits.

use crate::errors::{GraphError, GraphResult};
use crate::query::query::{EdgeFilter, NodeFilter, QueryEngine};
use crate::state::space::GraphSpace;
use crate::storage::pool::GraphPool;
use crate::types::{AttrName, EdgeId, NodeId};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

/// High-performance graph traversal engine
///
/// RESPONSIBILITIES:
/// - Execute BFS, DFS, and shortest path algorithms
/// - Find connected components and analyze connectivity
/// - Support filtered traversals and early termination
/// - Reuse native weak-component labels and Dijkstra state
///
/// NOT RESPONSIBLE FOR:
/// - Graph modification (read-only operations)
/// - Query result caching (that's QueryEngine's job)
/// - Attribute management (that's GraphPool's job)
#[derive(Debug)]
pub struct TraversalEngine {
    /// Reusable state to avoid allocations
    state_pool: TraversalStatePool,

    /// Performance configuration
    #[allow(dead_code)] // TODO: Implement configuration system
    config: TraversalConfig,

    /// Statistics tracking
    stats: TraversalStats,

    /// Query engine for bulk filtering operations
    #[allow(dead_code)]
    query_engine: QueryEngine,
}

/// Filter result cache for avoiding repeated evaluations
#[derive(Debug)]
pub struct FilterCache {
    cache: HashMap<(NodeId, String), bool>,
    max_size: usize,
}

impl FilterCache {
    pub fn new(max_size: usize) -> Self {
        Self {
            cache: HashMap::with_capacity(max_size),
            max_size,
        }
    }

    pub fn get(&self, node_id: NodeId, filter_key: &str) -> Option<bool> {
        self.cache.get(&(node_id, filter_key.to_string())).copied()
    }

    pub fn insert(&mut self, node_id: NodeId, filter_key: String, result: bool) {
        if self.cache.len() >= self.max_size {
            // Simple LRU: clear half the cache
            let to_remove: Vec<_> = self.cache.keys().take(self.max_size / 2).cloned().collect();
            for key in to_remove {
                self.cache.remove(&key);
            }
        }

        self.cache.insert((node_id, filter_key), result);
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }
}

impl TraversalEngine {
    /// Create a new traversal engine with default configuration
    pub fn new() -> Self {
        Self {
            state_pool: TraversalStatePool::new(),
            config: TraversalConfig::default(),
            stats: TraversalStats::new(),
            query_engine: QueryEngine::new(),
        }
    }

    /// Retain compatibility configuration; resource/performance fields are reserved.
    pub fn with_config(config: TraversalConfig) -> Self {
        Self {
            state_pool: TraversalStatePool::new(),
            config,
            stats: TraversalStats::new(),
            query_engine: QueryEngine::new(),
        }
    }

    /*
    === BASIC TRAVERSAL ALGORITHMS ===
    Core BFS and DFS implementations with filtering support
    */

    /// Breadth-First Search from a starting node
    ///
    /// Discover an ascending-neighbor BFS tree with accepted-node limits.
    /// Snapshot/filter preparation and sorting precede the serial walk.
    pub fn bfs(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace,
        start: NodeId,
        options: TraversalOptions,
    ) -> GraphResult<TraversalResult> {
        self.traverse(pool, space, start, options, false)
    }

    /// Ascending-neighbor DFS discovery tree with filters and accepted-node limits.
    pub fn dfs(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace,
        start: NodeId,
        options: TraversalOptions,
    ) -> GraphResult<TraversalResult> {
        self.traverse(pool, space, start, options, true)
    }

    fn traverse(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace,
        start: NodeId,
        options: TraversalOptions,
        dfs: bool,
    ) -> GraphResult<TraversalResult> {
        let start_time = std::time::Instant::now();
        if !space.contains_node(start) {
            return Err(GraphError::node_not_found(start, "traverse from start"));
        }
        let source = super::filtering::Live::new(pool, space, None);
        let eligible_nodes = options
            .node_filter
            .as_ref()
            .map(|filter| {
                super::filtering::nodes(&source, &space.node_ids(), filter)
                    .map(|ids| ids.into_iter().collect::<HashSet<_>>())
            })
            .transpose()?;
        let eligible_edges = options
            .edge_filter
            .as_ref()
            .map(|filter| {
                super::filtering::edges(&source, &space.edge_ids(), filter)
                    .map(|ids| ids.into_iter().collect::<HashSet<_>>())
            })
            .transpose()?;
        let allowed = |id| {
            eligible_nodes
                .as_ref()
                .is_none_or(|nodes| nodes.contains(&id))
        };
        if !allowed(start) {
            return Err(GraphError::InvalidInput(
                "Traversal start is excluded by the node filter".into(),
            ));
        }
        if let Some(target) = options.target_node {
            if !space.contains_node(target) || !allowed(target) {
                return Err(GraphError::InvalidInput(
                    "Traversal target is inactive or excluded by the node filter".into(),
                ));
            }
        }
        let adjacency = space.snapshot(pool).3;
        let mut frontier = VecDeque::from([(start, 0usize, None)]);
        let mut scheduled = HashSet::new();
        if !dfs {
            scheduled.insert(start);
        }
        let mut visited = HashSet::new();
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut values = HashMap::new();
        let mut max_depth = 0;
        while let Some((node, depth, parent_edge)) = if dfs {
            frontier.pop_back()
        } else {
            frontier.pop_front()
        } {
            if options.max_nodes.is_some_and(|limit| nodes.len() >= limit) {
                break;
            }
            if dfs && !visited.insert(node) {
                continue;
            }
            values.insert(node, if dfs { nodes.len() } else { depth });
            nodes.push(node);
            if let Some(edge) = parent_edge {
                edges.push(edge);
            }
            max_depth = max_depth.max(depth);
            if options.target_node == Some(node) {
                break;
            }
            if options.max_depth.is_some_and(|limit| depth >= limit) {
                continue;
            }
            let raw = adjacency.get(&node).map_or(&[][..], Vec::as_slice);
            let pre_filtered =
                raw.len() > 1 && (eligible_nodes.is_some() || eligible_edges.is_some());
            let mut row = if pre_filtered {
                std::borrow::Cow::Owned(
                    raw.iter()
                        .copied()
                        .filter(|(neighbor, edge)| {
                            allowed(*neighbor)
                                && eligible_edges.as_ref().is_none_or(|ids| ids.contains(edge))
                        })
                        .collect::<Vec<_>>(),
                )
            } else {
                std::borrow::Cow::Borrowed(raw)
            };
            if row.len() > 1 {
                row.to_mut().sort_unstable();
            }
            for index in 0..row.len() {
                let index = if dfs { row.len() - 1 - index } else { index };
                let (neighbor, edge) = row[index];
                if !pre_filtered
                    && (!allowed(neighbor)
                        || eligible_edges
                            .as_ref()
                            .is_some_and(|ids| !ids.contains(&edge)))
                {
                    continue;
                }
                let unseen = if dfs {
                    !visited.contains(&neighbor)
                } else {
                    scheduled.insert(neighbor)
                };
                if unseen {
                    frontier.push_back((neighbor, depth + 1, Some(edge)));
                }
            }
        }
        let duration = start_time.elapsed();
        self.stats.record_traversal(
            if dfs { "dfs" } else { "bfs" }.into(),
            nodes.len(),
            duration,
        );
        let count = nodes.len();
        let (levels, discovery_order) = if dfs {
            (None, Some(values))
        } else {
            (Some(values), None)
        };
        Ok(TraversalResult {
            algorithm: if dfs {
                TraversalAlgorithm::DFS
            } else {
                TraversalAlgorithm::BFS
            },
            nodes,
            edges,
            paths: Vec::new(),
            metadata: TraversalMetadata {
                start_node: Some(start),
                end_node: options.target_node,
                max_depth,
                nodes_visited: count,
                execution_time: duration,
                levels,
                discovery_order,
            },
        })
    }

    /*
    === PATH FINDING ALGORITHMS ===
    Shortest path and path enumeration algorithms
    */

    /// Find shortest path between two nodes using Dijkstra's algorithm
    ///
    /// Whole-active-graph weight validation precedes search and trivial results.
    /// Ordinary search uses a binary heap; binding hop limits use exact-hop
    /// relaxation with O(L*E) work and O(L*V) predecessor entries, in addition
    /// to adjacency preparation. Explored nonfinite sums reject.
    pub fn shortest_path(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace, // Changed to &GraphSpace (no longer mutable)
        start: NodeId,
        end: NodeId,
        options: PathFindingOptions,
    ) -> GraphResult<Option<Path>> {
        if !space.contains_node(start) {
            return Err(GraphError::node_not_found(start, "traverse from start"));
        }
        if !space.contains_node(end) {
            return Err(GraphError::node_not_found(end, "traverse to end"));
        }
        if options.heuristic.is_some() {
            return Err(GraphError::InvalidInput(
                "Direct shortest_path does not support a heuristic; use the checked A* algorithm"
                    .into(),
            ));
        }
        // Validate the whole selected weighted graph before early target exit.
        let mut weights = HashMap::new();
        if let Some(name) = &options.weight_attribute {
            let mut edges = space.edge_ids();
            edges.sort_unstable();
            let mut errors = Vec::new();
            for edge in edges {
                let value = space
                    .get_edge_attr_index(edge, name)
                    .map(|index| {
                        pool.get_attr_by_index(name, index, false).ok_or_else(|| {
                            GraphError::InvalidInput(format!(
                                "Missing stored weight for edge {edge}"
                            ))
                        })
                    })
                    .transpose()?;
                match super::weights::dijkstra_weight(value, edge) {
                    Ok(weight) => {
                        weights.insert(edge, weight);
                    }
                    Err(error) => errors.push(error.to_string()),
                }
            }
            if !errors.is_empty() {
                return Err(GraphError::InvalidInput(errors.join("; ")));
            }
        }
        let start_time = std::time::Instant::now();
        // Nonnegative shortest paths have a simple representative, so a bound
        // of V-1 or more imposes no additional constraint on the ordinary search.
        if let Some(limit) = options
            .max_path_length
            .filter(|&limit| limit < space.node_count().saturating_sub(1))
        {
            let neighbors = space.snapshot(pool).3;
            let result = Self::bounded_shortest_path(&neighbors, &weights, start, end, limit)?;
            self.stats.record_traversal(
                "shortest_path".into(),
                result.as_ref().map_or(0, |path| path.nodes.len()),
                start_time.elapsed(),
            );
            return Ok(result);
        }

        let mut state = self.state_pool.get_state();
        state.distances.clear();
        state.predecessors.clear();
        state.visited.clear();

        // Priority queue for Dijkstra's algorithm
        let mut heap = BinaryHeap::new();

        // Initialize
        state.distances.insert(start, 0.0);
        heap.push(DijkstraNode {
            id: start,
            distance: 0.0,
        });

        // The snapshot adjacency applies the graph's direction policy.
        let (_, _, _, neighbors) = space.snapshot(pool);

        while let Some(DijkstraNode {
            id: current,
            distance,
        }) = heap.pop()
        {
            // Early termination if we reached the target
            if current == end {
                let path = self.reconstruct_path(&state.predecessors, start, end, distance)?;
                self.state_pool.return_state(state);

                let duration = start_time.elapsed();
                self.stats.record_traversal(
                    "shortest_path".to_string(),
                    path.nodes.len(),
                    duration,
                );

                return Ok(Some(path));
            }

            // Skip if we've found a better path to this node
            if let Some(&current_distance) = state.distances.get(&current) {
                if distance > current_distance {
                    continue;
                }
            }

            state.visited.insert(current);

            // Explore only traversable edge instances from this node.
            for &(neighbor, edge_id) in neighbors.get(&current).into_iter().flatten() {
                if state.visited.contains(&neighbor) {
                    continue;
                }

                // Calculate edge weight
                let edge_weight = weights.get(&edge_id).copied().unwrap_or(1.0);
                let new_distance = distance + edge_weight;
                if !new_distance.is_finite() {
                    self.state_pool.return_state(state);
                    return Err(GraphError::InvalidInput(
                        "Shortest path distance must remain finite".into(),
                    ));
                }

                // Update if we found a shorter path
                if !state.distances.contains_key(&neighbor)
                    || new_distance < state.distances[&neighbor]
                {
                    state.distances.insert(neighbor, new_distance);
                    state.predecessors.insert(neighbor, (current, edge_id));
                    heap.push(DijkstraNode {
                        id: neighbor,
                        distance: new_distance,
                    });
                }
            }
        }

        // No path found
        self.state_pool.return_state(state);
        let duration = start_time.elapsed();
        self.stats
            .record_traversal("shortest_path".to_string(), 0, duration);

        Ok(None)
    }

    /// Minimum finite cost with at most `limit` edges. A layer retains the best
    /// cost for each exact hop count; a cheap long prefix cannot erase a costlier
    /// short prefix. Equal-cost end results keep the earlier (shorter) path.
    fn bounded_shortest_path(
        neighbors: &HashMap<NodeId, Vec<(NodeId, EdgeId)>>,
        weights: &HashMap<EdgeId, f64>,
        start: NodeId,
        end: NodeId,
        limit: usize,
    ) -> GraphResult<Option<Path>> {
        let mut current = HashMap::from([(start, 0.0_f64)]);
        let mut predecessors = HashMap::new();
        let mut best = (start == end).then_some((0.0, 0));
        for hops in 1..=limit {
            if best.is_some_and(|(cost, _)| cost == 0.0) {
                break;
            }
            let mut next = HashMap::new();
            for (&node, &distance) in &current {
                for &(neighbor, edge) in neighbors.get(&node).into_iter().flatten() {
                    let candidate = distance + weights.get(&edge).copied().unwrap_or(1.0);
                    if !candidate.is_finite() {
                        return Err(GraphError::InvalidInput(
                            "Shortest path distance must remain finite".into(),
                        ));
                    }
                    if next.get(&neighbor).is_none_or(|&old| candidate < old) {
                        next.insert(neighbor, candidate);
                        predecessors.insert((neighbor, hops), (node, edge));
                    }
                }
            }
            if let Some(&cost) = next.get(&end) {
                if best.is_none_or(|(old, _)| cost < old) {
                    best = Some((cost, hops));
                }
            }
            if next.is_empty() {
                break;
            }
            current = next;
        }
        let Some((total_weight, mut hops)) = best else {
            return Ok(None);
        };
        let length = hops;
        let mut nodes = vec![end];
        let mut edges = Vec::with_capacity(hops);
        let mut node = end;
        while hops > 0 {
            let &(previous, edge) = predecessors.get(&(node, hops)).ok_or_else(|| {
                GraphError::InvalidInput("Missing bounded path predecessor".into())
            })?;
            nodes.push(previous);
            edges.push(edge);
            node = previous;
            hops -= 1;
        }
        nodes.reverse();
        edges.reverse();
        Ok(Some(Path {
            nodes,
            edges,
            total_weight,
            metadata: PathMetadata {
                algorithm: "shortest_path".into(),
                is_simple: true,
                length,
            },
        }))
    }

    /// Find all simple edge-instance paths with at most `max_length` edges.
    /// The zero-edge path is valid when start equals end. Uses heap DFS frames.
    ///
    /// WARNING: Can be expensive for large graphs or long paths
    pub fn all_paths(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace, // Changed to &GraphSpace (no longer mutable)
        start: NodeId,
        end: NodeId,
        max_length: usize,
    ) -> GraphResult<Vec<Path>> {
        if !space.contains_node(start) {
            return Err(GraphError::node_not_found(start, "traverse from start"));
        }
        if !space.contains_node(end) {
            return Err(GraphError::node_not_found(end, "traverse to end"));
        }
        let start_time = std::time::Instant::now();

        let adjacency = space.snapshot(pool).3;
        let max_length = max_length.min(space.node_count().saturating_sub(1));
        let mut all_paths = Vec::new();
        let mut path_nodes = vec![start];
        let mut path_edges = Vec::new();
        let mut visited = HashSet::from([start]);
        // One heap frame per current path node, storing the next adjacency row
        // position. Each edge instance gets its own branch, including parallels.
        let mut positions = vec![0];
        while let Some(position) = positions.last_mut() {
            let node = path_nodes[path_nodes.len() - 1];
            if node == end {
                all_paths.push(Path {
                    nodes: path_nodes.clone(),
                    edges: path_edges.clone(),
                    total_weight: path_edges.len() as f64,
                    metadata: PathMetadata {
                        algorithm: "all_paths".into(),
                        is_simple: true,
                        length: path_edges.len(),
                    },
                });
            } else if path_edges.len() < max_length {
                let row = adjacency.get(&node).map_or(&[][..], Vec::as_slice);
                if let Some(&(neighbor, edge)) = row.get(*position) {
                    *position += 1;
                    if visited.insert(neighbor) {
                        path_nodes.push(neighbor);
                        path_edges.push(edge);
                        positions.push(0);
                    }
                    continue;
                }
            }
            positions.pop();
            visited.remove(&node);
            path_nodes.pop();
            path_edges.pop();
        }

        let duration = start_time.elapsed();
        self.stats
            .record_traversal("all_paths".to_string(), all_paths.len(), duration);

        Ok(all_paths)
    }

    /*
    === CONNECTIVITY ALGORITHMS ===
    Connected components and connectivity analysis
    */

    /// Find complete weakly connected components (orientation is ignored).
    /// Node/edge predicates select an induced node set and accepted edge instances.
    /// Depth/node limits and targets reject rather than return partial partitions.
    pub fn connected_components(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace,
        options: TraversalOptions,
    ) -> GraphResult<ConnectedComponentsResult> {
        self.connected_components_for_nodes(pool, space, space.node_ids(), options)
    }

    /// Complete weak components for an explicit active, unique node selection.
    /// Uses the same native labeling kernel as captured component reads.
    pub fn connected_components_for_nodes(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace,
        nodes: Vec<NodeId>,
        options: TraversalOptions,
    ) -> GraphResult<ConnectedComponentsResult> {
        use super::filtering::{Live, Source};
        use crate::algorithms::community::components::{bfs_components, NodeIndexer};
        use crate::state::topology::{build_csr_from_edges_with_scratch, Csr, CsrOptions};

        let start_time = std::time::Instant::now();
        if options.max_depth.is_some()
            || options.max_nodes.is_some()
            || options.target_node.is_some()
        {
            return Err(GraphError::InvalidInput(
                "Complete connected components do not support max_depth, max_nodes or target_node; use BFS/DFS for bounded traversal".into(),
            ));
        }
        let mut nodes = nodes;
        nodes.sort_unstable();
        if nodes.iter().any(|&node| !space.contains_node(node))
            || nodes.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(GraphError::InvalidInput(
                "Component nodes must be active and unique".into(),
            ));
        }
        let source = Live::new(pool, space, None);
        let nodes = if let Some(filter) = &options.node_filter {
            super::filtering::nodes(&source, &nodes, filter)?
        } else {
            nodes
        };
        if nodes.len() >= u32::MAX as usize {
            return Err(GraphError::InvalidInput(
                "Components require fewer than u32::MAX nodes".into(),
            ));
        }
        let index = NodeIndexer::new(&nodes);
        let candidates = space.edge_ids();
        let candidates = if let Some(filter) = &options.edge_filter {
            super::filtering::edges(&source, &candidates, filter)?
        } else {
            candidates
        };
        // Validate once before the infallible CSR builder; static borrows prevent
        // endpoint changes between preparation, labeling and result assembly.
        let mut edges = Vec::new();
        for edge in candidates {
            let (u, v) = source.endpoints(edge)?;
            if index.get(u).is_some() && index.get(v).is_some() {
                edges.push(edge);
            }
        }
        edges.sort_unstable();
        let mut csr = Csr::default();
        build_csr_from_edges_with_scratch(
            &mut csr,
            nodes.len(),
            edges.iter().copied(),
            |id| index.get(id),
            |edge| pool.get_edge_endpoints(edge),
            CsrOptions {
                add_reverse_edges: true,
                sort_neighbors: false,
            },
        );
        let preprocessing_time = start_time.elapsed();
        let traversal_start = std::time::Instant::now();
        let mut labels = vec![0; nodes.len()];
        let count = bfs_components(&csr, &mut labels, None, None)
            .map_err(|error| GraphError::InvalidInput(error.to_string()))?
            as usize;
        let traversal_time = traversal_start.elapsed();
        let postprocess_start = std::time::Instant::now();
        let mut components: Vec<_> = (0..count)
            .map(|_| ConnectedComponent {
                nodes: Vec::new(),
                edges: Vec::new(),
                size: 0,
                root: 0,
            })
            .collect();
        for (row, &node) in nodes.iter().enumerate() {
            let component = &mut components[labels[row] as usize];
            if component.nodes.is_empty() {
                component.root = node;
            }
            component.nodes.push(node);
            component.size += 1;
        }
        for edge in edges {
            let (u, _) = pool.get_edge_endpoints(edge).ok_or_else(|| {
                GraphError::InvalidInput("Missing validated component endpoints".into())
            })?;
            let row = index.get(u).ok_or_else(|| {
                GraphError::InvalidInput("Missing validated component node".into())
            })?;
            components[labels[row] as usize].edges.push(edge);
        }
        components.sort_unstable_by_key(|c| (std::cmp::Reverse(c.size), c.root));
        let largest_component_size = components.first().map_or(0, |c| c.size);
        let postprocessing_time = postprocess_start.elapsed();
        let execution_time = start_time.elapsed();
        self.stats
            .record_traversal("connected_components".into(), nodes.len(), execution_time);
        Ok(ConnectedComponentsResult {
            components,
            total_components: count,
            largest_component_size,
            execution_time,
            preprocessing_time,
            traversal_time,
            postprocessing_time,
        })
    }

    /*
    === HELPER METHODS ===
    Internal utility methods for traversal algorithms
    */

    /// Pre-filter nodes using bulk operations for O(n) performance instead of O(n²)
    /// NOTE: This is slower for sparse traversals - kept for compatibility
    #[allow(dead_code)]
    fn get_eligible_nodes(
        &mut self,
        pool: &GraphPool,
        space: &GraphSpace, // Changed to &GraphSpace (no longer mutable)
        candidate_nodes: &[NodeId],
        options: &TraversalOptions,
    ) -> GraphResult<HashSet<NodeId>> {
        if let Some(ref filter) = options.node_filter {
            // Use bulk filtering - O(n) instead of O(n²)
            let filtered_nodes = self
                .query_engine
                .find_nodes_by_filter_with_space(pool, space, filter)?;
            // Return intersection with candidate nodes - convert filtered to HashSet for O(1) lookups
            let filtered_set: HashSet<NodeId> = filtered_nodes.into_iter().collect();
            Ok(candidate_nodes
                .iter()
                .copied()
                .filter(|node| filtered_set.contains(node))
                .collect())
        } else {
            // No filter - all candidates are eligible, direct conversion is faster
            Ok(candidate_nodes.iter().copied().collect())
        }
    }

    /// Get edge weight for pathfinding algorithms
    /// Reconstruct path from predecessor information
    fn reconstruct_path(
        &self,
        predecessors: &HashMap<NodeId, (NodeId, EdgeId)>,
        start: NodeId,
        end: NodeId,
        total_weight: f64,
    ) -> GraphResult<Path> {
        let mut path_nodes = Vec::new();
        let mut path_edges = Vec::new();
        let mut current = end;

        // Build path backwards
        path_nodes.push(current);

        while current != start {
            if let Some(&(predecessor, edge_id)) = predecessors.get(&current) {
                path_nodes.push(predecessor);
                path_edges.push(edge_id);
                current = predecessor;
            } else {
                return Err(crate::errors::GraphError::InternalError {
                    message: "Path reconstruction failed - missing predecessor".to_string(),
                    location: "reconstruct_path".to_string(),
                    context: std::collections::HashMap::new(),
                });
            }
        }

        // Reverse to get correct order
        path_nodes.reverse();
        path_edges.reverse();

        let path_length = path_nodes.len().saturating_sub(1);

        Ok(Path {
            nodes: path_nodes,
            edges: path_edges,
            total_weight,
            metadata: PathMetadata {
                algorithm: "shortest_path".to_string(),
                is_simple: true,
                length: path_length,
            },
        })
    }

    /// Get traversal statistics
    pub fn statistics(&self) -> &TraversalStats {
        &self.stats
    }

    /// Clear performance statistics
    pub fn clear_stats(&mut self) {
        self.stats.clear();
    }
}

/*
=== SUPPORTING DATA STRUCTURES ===
*/

/// Node for Dijkstra's algorithm priority queue
#[derive(Debug, Clone)]
struct DijkstraNode {
    id: NodeId,
    distance: f64,
}

impl PartialEq for DijkstraNode {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for DijkstraNode {}

impl PartialOrd for DijkstraNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DijkstraNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap behavior
        other
            .distance
            .partial_cmp(&self.distance)
            .unwrap_or(Ordering::Equal)
    }
}

/// Reusable state pool to avoid allocations
#[derive(Debug)]
struct TraversalStatePool {
    available_states: Vec<TraversalState>,
}

impl TraversalStatePool {
    fn new() -> Self {
        Self {
            available_states: Vec::new(),
        }
    }

    fn get_state(&mut self) -> TraversalState {
        self.available_states
            .pop()
            .unwrap_or_else(|| TraversalState {
                visited: HashSet::new(),
                queue: VecDeque::new(),
                distances: HashMap::new(),
                predecessors: HashMap::new(),
            })
    }

    fn return_state(&mut self, state: TraversalState) {
        self.available_states.push(state);
    }
}

/// Reusable traversal state
#[derive(Debug)]
struct TraversalState {
    visited: HashSet<NodeId>,
    #[allow(dead_code)] // TODO: Implement queue-based traversal
    queue: VecDeque<NodeId>,
    distances: HashMap<NodeId, f64>,
    predecessors: HashMap<NodeId, (NodeId, EdgeId)>,
}

/// Compatibility configuration; these fields currently do not alter execution.
///
/// Traversals run serially, no memory budget is enforced, and statistics are
/// collected regardless of track_performance. These are not resource guarantees.
#[derive(Debug, Clone)]
pub struct TraversalConfig {
    /// Reserved parallel threshold; currently ignored.
    pub parallel_threshold: usize,
    /// Reserved state-memory budget in bytes; currently ignored.
    pub max_memory: usize,
    /// Reserved statistics toggle; currently ignored.
    pub track_performance: bool,
}

impl Default for TraversalConfig {
    fn default() -> Self {
        Self {
            parallel_threshold: 1000,
            max_memory: 64 * 1024 * 1024, // 64MB
            track_performance: true,
        }
    }
}

/// Options for controlling traversal behavior
#[derive(Debug, Clone)]
pub struct TraversalOptions {
    /// Filter nodes during traversal
    pub node_filter: Option<NodeFilter>,
    /// Filter edges during traversal  
    pub edge_filter: Option<EdgeFilter>,
    /// Maximum depth to traverse
    pub max_depth: Option<usize>,
    /// Maximum number of nodes to visit
    pub max_nodes: Option<usize>,
    /// Early termination condition
    pub target_node: Option<NodeId>,
}

impl Default for TraversalOptions {
    fn default() -> Self {
        Self {
            node_filter: None,
            edge_filter: None,
            max_depth: None,
            max_nodes: None,
            target_node: None,
        }
    }
}

/// Options for pathfinding algorithms
#[derive(Debug, Clone)]
pub struct PathFindingOptions {
    /// Attribute name to use as edge weight
    pub weight_attribute: Option<AttrName>,
    /// Maximum number of edge instances in the minimum-cost path (zero is valid).
    pub max_path_length: Option<usize>,
    /// Reserved for A*; any supplied value rejects in direct shortest_path.
    pub heuristic: Option<String>,
}

impl Default for PathFindingOptions {
    fn default() -> Self {
        Self {
            weight_attribute: None,
            max_path_length: None,
            heuristic: None,
        }
    }
}

/// Result of a traversal operation
#[derive(Debug, Clone)]
pub struct TraversalResult {
    pub algorithm: TraversalAlgorithm,
    pub nodes: Vec<NodeId>,
    pub edges: Vec<EdgeId>,
    pub paths: Vec<Path>,
    pub metadata: TraversalMetadata,
}

impl TraversalResult {
    /// Checked scalar rows for explicit BFS-distance or DFS-order attachment.
    /// Interpretation and range validation finish before the caller publishes writes.
    pub fn attribute_values(&self) -> GraphResult<Vec<(NodeId, crate::AttrValue)>> {
        let values = match self.algorithm {
            TraversalAlgorithm::BFS => self.metadata.levels.as_ref(),
            TraversalAlgorithm::DFS => self.metadata.discovery_order.as_ref(),
            _ => None,
        }
        .ok_or_else(|| {
            GraphError::InvalidInput("Traversal has no scalar result metadata".into())
        })?;
        self.nodes
            .iter()
            .map(|&node| {
                let value = values.get(&node).ok_or_else(|| {
                    GraphError::InvalidInput("Missing traversal scalar row".into())
                })?;
                let value = i64::try_from(*value)
                    .map_err(|_| GraphError::InvalidInput("Traversal scalar exceeds i64".into()))?;
                Ok((node, crate::AttrValue::Int(value)))
            })
            .collect()
    }
}

/// Type of traversal algorithm
#[derive(Debug, Clone, PartialEq)]
pub enum TraversalAlgorithm {
    BFS,
    DFS,
    ShortestPath,
    AllPaths,
    ConnectedComponents,
}

/// Metadata about traversal execution
#[derive(Debug, Clone)]
pub struct TraversalMetadata {
    pub start_node: Option<NodeId>,
    pub end_node: Option<NodeId>,
    pub max_depth: usize,
    pub nodes_visited: usize,
    pub execution_time: std::time::Duration,
    pub levels: Option<HashMap<NodeId, usize>>, // For BFS
    pub discovery_order: Option<HashMap<NodeId, usize>>, // For DFS
}

/// A path through the graph
#[derive(Debug, Clone)]
pub struct Path {
    pub nodes: Vec<NodeId>,
    pub edges: Vec<EdgeId>,
    pub total_weight: f64,
    pub metadata: PathMetadata,
}

/// Scalar node output to prepare from the selected shortest path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathNodeOutput {
    /// Zero-based position from source to target.
    Order,
    /// Weight accumulated along the selected edge instances, starting at zero.
    CumulativeWeight,
}

/// A selected path and owned node values prepared from the same graph state.
#[derive(Debug, Clone)]
pub struct PathNodeValues {
    pub path: Path,
    pub values: Vec<(NodeId, crate::AttrValue)>,
}

impl Path {
    pub(crate) fn node_values(
        &self,
        output: PathNodeOutput,
        mut edge_weight: impl FnMut(EdgeId) -> GraphResult<f64>,
    ) -> GraphResult<Vec<(NodeId, crate::AttrValue)>> {
        if self.nodes.is_empty() || self.edges.len() != self.nodes.len() - 1 {
            return Err(GraphError::InvalidInput(
                "Invalid path shape for node output".into(),
            ));
        }
        let mut cumulative = 0.0;
        self.nodes
            .iter()
            .enumerate()
            .map(|(position, &node)| {
                let value = match output {
                    PathNodeOutput::Order => {
                        crate::AttrValue::Int(i64::try_from(position).map_err(|_| {
                            GraphError::InvalidInput("Path order exceeds i64".into())
                        })?)
                    }
                    PathNodeOutput::CumulativeWeight => {
                        if position > 0 {
                            cumulative += edge_weight(self.edges[position - 1])?;
                            if !cumulative.is_finite() {
                                return Err(GraphError::InvalidInput(
                                    "Cumulative path weight must remain finite".into(),
                                ));
                            }
                        }
                        crate::AttrValue::Float64(cumulative)
                    }
                };
                Ok((node, value))
            })
            .collect()
    }
}

/// Metadata about a path
#[derive(Debug, Clone)]
pub struct PathMetadata {
    pub algorithm: String,
    pub is_simple: bool,
    pub length: usize,
}

/// Result of connected components analysis
#[derive(Debug, Clone)]
pub struct ConnectedComponentsResult {
    pub components: Vec<ConnectedComponent>,
    pub total_components: usize,
    pub largest_component_size: usize,
    pub execution_time: std::time::Duration,
    pub preprocessing_time: std::time::Duration,
    pub traversal_time: std::time::Duration,
    pub postprocessing_time: std::time::Duration,
}

/// A connected component
#[derive(Debug, Clone)]
pub struct ConnectedComponent {
    pub nodes: Vec<NodeId>,
    pub edges: Vec<EdgeId>, // Induced edges within this component
    pub size: usize,
    pub root: NodeId, // Representative node
}

/// Performance statistics for traversal operations
#[derive(Debug, Clone)]
pub struct TraversalStats {
    pub total_traversals: usize,
    pub total_nodes_visited: usize,
    pub total_time: std::time::Duration,
    pub algorithm_counts: HashMap<String, usize>,
    pub algorithm_times: HashMap<String, std::time::Duration>,
}

impl TraversalStats {
    fn new() -> Self {
        Self {
            total_traversals: 0,
            total_nodes_visited: 0,
            total_time: std::time::Duration::new(0, 0),
            algorithm_counts: HashMap::new(),
            algorithm_times: HashMap::new(),
        }
    }

    fn record_traversal(
        &mut self,
        algorithm: String,
        nodes_visited: usize,
        duration: std::time::Duration,
    ) {
        self.total_traversals += 1;
        self.total_nodes_visited += nodes_visited;
        self.total_time += duration;

        *self.algorithm_counts.entry(algorithm.clone()).or_insert(0) += 1;
        *self
            .algorithm_times
            .entry(algorithm)
            .or_insert(std::time::Duration::new(0, 0)) += duration;
    }

    fn clear(&mut self) {
        *self = Self::new();
    }

    pub fn average_time_per_traversal(&self) -> f64 {
        if self.total_traversals > 0 {
            self.total_time.as_secs_f64() / self.total_traversals as f64
        } else {
            0.0
        }
    }

    pub fn average_nodes_per_traversal(&self) -> f64 {
        if self.total_traversals > 0 {
            self.total_nodes_visited as f64 / self.total_traversals as f64
        } else {
            0.0
        }
    }
}

impl Default for TraversalEngine {
    fn default() -> Self {
        Self::new()
    }
}
