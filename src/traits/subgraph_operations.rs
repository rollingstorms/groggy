//! SubgraphOperations - Shared interface for all subgraph-like entities
//!
//! This trait provides common operations for all subgraph types while leveraging
//! our existing efficient storage (HashSet<NodeId>, HashSet<EdgeId>) and algorithms.
//! All subgraph types use the same optimized foundation with specialized behaviors.

use crate::errors::{GraphError, GraphResult};
use crate::subgraphs::composer::{EdgeStrategy, MetaNodePlan};
use crate::traits::GraphEntity;
use crate::types::{AttrName, AttrValue, EdgeId, NodeId};
use std::collections::HashMap;
use std::collections::HashSet;

/// Enhanced aggregation specification supporting multiple syntax forms
#[derive(Debug, Clone)]
pub struct AggregationSpec {
    /// Target attribute name for the result
    pub target_attr: AttrName,
    /// Aggregation function to apply
    pub function: String,
    /// Source attribute name (None for count/node-based functions)
    pub source_attr: Option<AttrName>,
    /// Default value if source attribute is missing
    pub default_value: Option<AttrValue>,
}

/// Strategy for handling edges to external nodes during meta-node creation
#[derive(Debug, Clone, PartialEq)]
pub enum ExternalEdgeStrategy {
    /// Create separate meta-edges for each original edge (preserves all attributes)
    Copy,
    /// Create single meta-edge with aggregated attributes (default)
    Aggregate,
    /// Create single meta-edge with only count information
    Count,
    /// Connect distinct reachable external endpoint pairs through selected internal edges.
    Contract,
    /// No meta-edges to external nodes created
    None,
}

impl Default for ExternalEdgeStrategy {
    fn default() -> Self {
        Self::Aggregate
    }
}

/// Strategy for handling edges between meta-nodes
#[derive(Debug, Clone, PartialEq)]
pub enum MetaEdgeStrategy {
    /// Automatically create meta-to-meta edges based on subgraph connections (default)
    Auto,
    /// Only create meta-to-meta edges when explicitly requested
    Explicit,
    /// Only connect to these active external meta-node IDs.
    Selected(HashSet<NodeId>),
    /// No meta-to-meta edges created automatically
    None,
}

impl MetaEdgeStrategy {
    /// Validate a caller's target sequence before constructing a selector.
    pub fn selected(targets: impl IntoIterator<Item = NodeId>) -> GraphResult<Self> {
        let mut selected = HashSet::new();
        for id in targets {
            if !selected.insert(id) {
                return Err(GraphError::InvalidInput(
                    "Duplicate explicit meta target".into(),
                ));
            }
        }
        Ok(Self::Selected(selected))
    }
}

impl Default for MetaEdgeStrategy {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Copy)]
pub enum NodeStrategy {
    /// Extract: Keep original nodes alongside the meta-node (current behavior)
    Extract,
    /// Collapse: Remove original nodes after creating the meta-node
    Collapse,
}

impl Default for NodeStrategy {
    fn default() -> Self {
        Self::Extract // Current behavior - extract creates meta-node but keeps originals
    }
}

/// Edge attribute aggregation function
#[derive(Debug, Clone, PartialEq)]
pub enum EdgeAggregationFunction {
    Sum,
    Mean,
    Max,
    Min,
    Count,
    Concat,
    ConcatUnique,
    First,
    Last,
}

impl Default for EdgeAggregationFunction {
    fn default() -> Self {
        Self::Sum
    }
}

impl EdgeAggregationFunction {
    /// Parse aggregation function from string
    pub fn from_string(s: &str) -> GraphResult<Self> {
        match s.to_lowercase().as_str() {
            "sum" => Ok(Self::Sum),
            "mean" | "avg" => Ok(Self::Mean),
            "max" => Ok(Self::Max),
            "min" => Ok(Self::Min),
            "count" => Ok(Self::Count),
            "concat" => Ok(Self::Concat),
            "concat_unique" => Ok(Self::ConcatUnique),
            "first" => Ok(Self::First),
            "last" => Ok(Self::Last),
            _ => Err(GraphError::InvalidInput(format!(
                "Unknown edge aggregation function: {}",
                s
            ))),
        }
    }

    /// Apply aggregation function to a collection of attribute values
    pub fn aggregate(&self, values: &[AttrValue]) -> GraphResult<AttrValue> {
        if values.is_empty() {
            return Err(GraphError::InvalidInput(
                "Cannot aggregate empty values".to_string(),
            ));
        }

        match self {
            Self::Sum | Self::Mean | Self::Max | Self::Min => {
                let operation = match self {
                    Self::Sum => "sum",
                    Self::Mean => "mean",
                    Self::Max => "max",
                    _ => "min",
                };
                let result = crate::storage::array::BaseArray::new(values.to_vec())
                    .aggregate_numeric(operation)?;
                if matches!(result, AttrValue::Null) {
                    return Err(GraphError::InvalidInput(
                        "Numeric aggregation requires numeric observations".into(),
                    ));
                }
                Ok(result)
            }
            Self::Count => Ok(AttrValue::Int(values.len() as i64)),
            Self::Concat => {
                let concatenated = values
                    .iter()
                    .filter_map(AttrValue::get_text)
                    .collect::<Vec<String>>()
                    .join(",");
                Ok(AttrValue::Text(concatenated))
            }
            Self::ConcatUnique => {
                let mut unique_vals = std::collections::HashSet::new();
                for val in values {
                    if let Some(s) = val.get_text() {
                        unique_vals.insert(s);
                    }
                }
                let mut unique_vals: Vec<_> = unique_vals.into_iter().collect();
                unique_vals.sort_unstable();
                let concatenated = unique_vals.join(",");
                Ok(AttrValue::Text(concatenated))
            }
            Self::First => Ok(values.first().unwrap().clone()),
            Self::Last => Ok(values.last().unwrap().clone()),
        }
    }
}

/// Configuration for edge aggregation during meta-node creation
#[derive(Debug, Clone)]
pub struct EdgeAggregationConfig {
    /// Strategy for handling edges to external nodes
    pub edge_to_external: ExternalEdgeStrategy,
    /// Strategy for handling edges between meta-nodes
    pub edge_to_meta: MetaEdgeStrategy,
    /// Per-attribute aggregation functions (attribute_name -> function)
    pub edge_aggregation: HashMap<AttrName, EdgeAggregationFunction>,
    /// Default aggregation function for unlisted attributes
    pub default_aggregation: EdgeAggregationFunction,
    /// Minimum number of parallel edges required to create a meta-edge
    pub min_edge_count: u32,
    /// Whether to include edge_count attribute on meta-edges
    pub include_edge_count: bool,
    /// Whether to mark meta-edges with entity_type="meta"
    pub mark_entity_type: bool,
    /// Strategy for handling original nodes during collapse
    pub node_strategy: NodeStrategy,
}

impl EdgeAggregationConfig {
    /// Select external meta-node targets explicitly; ordinary external nodes remain eligible.
    pub fn with_meta_targets(mut self, targets: HashSet<NodeId>) -> Self {
        self.edge_to_meta = MetaEdgeStrategy::Selected(targets);
        self
    }
}

impl Default for EdgeAggregationConfig {
    fn default() -> Self {
        Self {
            edge_to_external: ExternalEdgeStrategy::default(),
            edge_to_meta: MetaEdgeStrategy::default(),
            edge_aggregation: HashMap::new(),
            default_aggregation: EdgeAggregationFunction::default(),
            min_edge_count: 1,
            include_edge_count: true,
            mark_entity_type: true,
            node_strategy: NodeStrategy::default(),
        }
    }
}

/// Common operations that all subgraph-like entities support
///
/// This trait provides a unified interface over our existing efficient subgraph storage.
/// All implementations use the same HashSet<NodeId> and HashSet<EdgeId> foundation
/// with our existing optimized algorithms accessed through the Graph reference.
///
/// # Design Principles
/// - **Same Storage**: All subgraphs use HashSet<NodeId> + HashSet<EdgeId> + Arc<OwnerCell<Graph>>
/// - **Algorithm Reuse**: All operations delegate to existing optimized algorithms
/// - **Zero Copying**: Methods return references to existing data structures
/// - **Trait Objects**: Methods return Box<dyn SubgraphOperations> for composability
pub trait SubgraphOperations: GraphEntity {
    /// Immutable source for a bound read; explicit execution scopes return None.
    fn frozen_view(&self) -> Option<&crate::GraphView> {
        None
    }

    /// Reference to our efficient node set (no copying)
    ///
    /// # Returns
    /// Reference to the HashSet<NodeId> containing this subgraph's nodes
    ///
    /// # Performance
    /// O(1) - Direct reference to existing efficient storage
    fn node_set(&self) -> &HashSet<NodeId>;

    /// Reference to our efficient edge set (no copying)
    ///
    /// # Returns
    /// Reference to the HashSet<EdgeId> containing this subgraph's edges
    ///
    /// # Performance
    /// O(1) - Direct reference to existing efficient storage
    fn edge_set(&self) -> &HashSet<EdgeId>;

    /// Node count using our existing efficient structure
    ///
    /// # Returns
    /// Number of nodes in this subgraph
    ///
    /// # Performance
    /// O(1) - Direct .len() call on HashSet
    fn node_count(&self) -> usize {
        self.node_set().len()
    }

    /// Edge count using our existing efficient structure
    ///
    /// # Returns
    /// Number of edges in this subgraph
    ///
    /// # Performance
    /// O(1) - Direct .len() call on HashSet
    fn edge_count(&self) -> usize {
        self.edge_set().len()
    }

    /// Containment check using our existing HashSet lookups
    ///
    /// # Arguments
    /// * `node_id` - Node to check for membership
    ///
    /// # Returns
    /// true if node is in this subgraph
    ///
    /// # Performance
    /// O(1) - Direct HashSet.contains() call
    fn contains_node(&self, node_id: NodeId) -> bool {
        self.node_set().contains(&node_id)
    }

    /// Edge containment check using our existing HashSet lookups
    ///
    /// # Arguments
    /// * `edge_id` - Edge to check for membership
    ///
    /// # Returns
    /// true if edge is in this subgraph
    ///
    /// # Performance
    /// O(1) - Direct HashSet.contains() call
    fn contains_edge(&self, edge_id: EdgeId) -> bool {
        self.edge_set().contains(&edge_id)
    }

    /// Calculate subgraph density (ratio of actual edges to possible edges)
    ///
    /// # Returns
    /// Simple-graph density; edge instances/loops may make it exceed one.
    ///
    /// # Performance
    /// O(1) - Uses existing efficient node_count() and edge_count() methods
    fn density(&self) -> f64 {
        if let Some(view) = self.frozen_view() {
            return view.density();
        }
        let directed = self.graph_ref().borrow().is_directed();
        crate::algorithms::structural::density(self.node_count(), self.edge_count(), directed)
    }

    /// Node attribute access using GraphPool (no copying)
    ///
    /// # Arguments
    /// * `node_id` - Node whose attribute to retrieve
    /// * `name` - Attribute name
    ///
    /// # Returns
    /// Optional reference to attribute value in GraphPool
    ///
    /// # Performance
    /// O(1) - Direct lookup in optimized columnar storage
    fn get_node_attribute(
        &self,
        node_id: NodeId,
        name: &AttrName,
    ) -> GraphResult<Option<AttrValue>> {
        if !self.contains_node(node_id) {
            return Err(GraphError::InvalidInput(format!(
                "Node {node_id} is outside the subgraph selection"
            )));
        }
        if let Some(view) = self.frozen_view() {
            return view.node_attr(node_id, name);
        }
        let binding = self.graph_ref();
        let graph = binding.borrow();
        // Use the proper space-mapped attribute access instead of direct pool access
        match graph.get_node_attr(node_id, name) {
            Ok(value) => Ok(value),
            Err(e) => Err(e.into()),
        }
    }

    /// Edge attribute access through the active graph state
    ///
    /// # Arguments
    /// * `edge_id` - Edge whose attribute to retrieve
    /// * `name` - Attribute name
    ///
    /// # Returns
    /// Optional reference to attribute value in GraphPool
    ///
    /// # Performance
    /// O(1) - Direct lookup in optimized columnar storage
    fn get_edge_attribute(
        &self,
        edge_id: EdgeId,
        name: &AttrName,
    ) -> GraphResult<Option<AttrValue>> {
        if !self.contains_edge(edge_id) {
            return Err(GraphError::InvalidInput(format!(
                "Edge {edge_id} is outside the subgraph selection"
            )));
        }
        if let Some(view) = self.frozen_view() {
            return view.edge_attr(edge_id, name);
        }
        let binding = self.graph_ref();
        let graph = binding.borrow();
        graph.get_edge_attr(edge_id, name)
    }

    /// Topology queries using our existing efficient algorithms
    ///
    /// # Arguments
    /// * `node_id` - Node whose neighbors to find
    ///
    /// # Returns
    /// Vector of neighbor node IDs within this subgraph
    ///
    /// # Performance
    /// Uses existing optimized neighbor algorithm with subgraph filtering
    fn neighbors(&self, node_id: NodeId) -> GraphResult<Vec<NodeId>> {
        if let Some(view) = self.frozen_view() {
            return view.neighbors(node_id);
        }
        let binding = self.graph_ref();
        let graph = binding.borrow();
        graph.neighbors_filtered(node_id, self.node_set())
    }

    /// Node degree within this subgraph
    ///
    /// # Arguments
    /// * `node_id` - Node whose degree to calculate
    ///
    /// # Returns
    /// Number of edges connected to this node within the subgraph
    ///
    /// # Performance
    /// Uses existing optimized degree algorithm with subgraph filtering
    fn degree(&self, node_id: NodeId) -> GraphResult<usize> {
        if let Some(view) = self.frozen_view() {
            return view.degree(node_id);
        }
        let binding = self.graph_ref();
        let graph = binding.borrow();
        graph.degree_filtered(node_id, self.node_set())
    }

    /// Edge endpoints within this subgraph
    ///
    /// # Arguments
    /// * `edge_id` - Edge whose endpoints to retrieve
    ///
    /// # Returns
    /// Tuple of (source, target) node IDs
    ///
    /// # Performance
    /// Uses existing efficient edge endpoint lookup
    fn edge_endpoints(&self, edge_id: EdgeId) -> GraphResult<(NodeId, NodeId)> {
        if let Some(view) = self.frozen_view() {
            return view.edge_endpoints(edge_id);
        }
        let graph_ref = self.graph_ref();
        let graph = graph_ref.borrow();
        graph.edge_endpoints(edge_id)
    }

    /// Check for edge between nodes in this subgraph
    ///
    /// # Arguments
    /// * `source` - Source node ID
    /// * `target` - Target node ID
    ///
    /// # Returns
    /// true if edge exists between nodes within this subgraph
    ///
    /// # Performance
    /// Uses existing efficient edge existence check
    fn has_edge_between(&self, source: NodeId, target: NodeId) -> GraphResult<bool> {
        if let Some(view) = self.frozen_view() {
            return Ok(view.contains_node(source)
                && view.contains_node(target)
                && view.neighbors(source)?.contains(&target));
        }
        let binding = self.graph_ref();
        let graph = binding.borrow();
        graph.has_edge_between_filtered(source, target, self.edge_set())
    }

    // === SUBGRAPH CREATION (Returns trait objects for composability) ===

    /// Create induced subgraph from node subset
    ///
    /// # Arguments
    /// * `nodes` - Slice of node IDs to include in new subgraph
    ///
    /// # Returns
    /// New subgraph containing only specified nodes and edges between them
    ///
    /// # Performance
    /// Uses existing efficient induced subgraph algorithm
    fn induced_subgraph(&self, nodes: &[NodeId]) -> GraphResult<Box<dyn SubgraphOperations>>;

    /// Create subgraph from edge subset
    ///
    /// # Arguments
    /// * `edges` - Slice of edge IDs to include in new subgraph
    ///
    /// # Returns
    /// New subgraph containing specified edges and their endpoint nodes
    ///
    /// # Performance
    /// Uses existing efficient edge-based subgraph creation
    fn subgraph_from_edges(&self, edges: &[EdgeId]) -> GraphResult<Box<dyn SubgraphOperations>>;

    // === ALGORITHMS (Delegate to existing implementations, return trait objects) ===

    /// Find connected components within this subgraph
    ///
    /// # Returns
    /// Vector of subgraphs, each representing a connected component
    ///
    /// # Performance
    /// Uses existing optimized connected components algorithm on subgraph data
    fn connected_components(&self) -> GraphResult<Vec<Box<dyn SubgraphOperations>>>;

    /// Breadth-first search from starting node within this subgraph
    ///
    /// # Arguments
    /// * `start` - Starting node for BFS
    /// * `max_depth` - Optional maximum depth to traverse
    ///
    /// # Returns
    /// Subgraph containing nodes reachable via BFS
    ///
    /// # Performance
    /// Uses existing efficient BFS algorithm with subgraph constraints
    fn bfs(
        &self,
        start: NodeId,
        max_depth: Option<usize>,
    ) -> GraphResult<Box<dyn SubgraphOperations>>;

    /// Depth-first search from starting node within this subgraph
    ///
    /// # Arguments
    /// * `start` - Starting node for DFS
    /// * `max_depth` - Optional maximum depth to traverse
    ///
    /// # Returns
    /// Subgraph containing nodes reachable via DFS
    ///
    /// # Performance
    /// Uses existing efficient DFS algorithm with subgraph constraints
    fn dfs(
        &self,
        start: NodeId,
        max_depth: Option<usize>,
    ) -> GraphResult<Box<dyn SubgraphOperations>>;

    /// Find shortest path between nodes within this subgraph
    ///
    /// # Arguments
    /// * `source` - Starting node
    /// * `target` - Destination node
    ///
    /// # Returns
    /// Optional subgraph representing the shortest path (None if no path exists)
    ///
    /// # Performance
    /// Uses existing efficient shortest path algorithm with subgraph constraints
    fn shortest_path_subgraph(
        &self,
        source: NodeId,
        target: NodeId,
    ) -> GraphResult<Option<Box<dyn SubgraphOperations>>>;

    // === HIERARCHICAL OPERATIONS (Integration with GraphPool storage) ===

    /// Collapse this subgraph into a meta-node with enhanced missing attribute handling
    ///
    /// # Arguments
    /// * `agg_functions` - Attribute aggregation functions (e.g., "mean", "sum", "count")
    /// * `defaults` - Default values for missing attributes (advanced usage)
    ///
    /// # Returns
    /// NodeId of the created meta-node in GraphPool
    ///
    /// # Behavior
    /// - Errors by default when aggregating non-existent attributes (strict validation)
    /// - Uses provided defaults for missing attributes when specified
    /// - Count aggregation always works regardless of attribute existence
    ///
    ///   Collapse subgraph with both defaults for missing attributes AND edge configuration
    fn collapse_to_node_with_defaults_and_edge_config(
        &self,
        agg_functions: HashMap<AttrName, String>,
        defaults: HashMap<AttrName, AttrValue>,
        edge_config: &EdgeAggregationConfig,
    ) -> GraphResult<NodeId> {
        let specs: Vec<_> = agg_functions
            .into_iter()
            .map(|(name, function)| AggregationSpec {
                target_attr: name.clone(),
                source_attr: Some(name.clone()),
                function,
                default_value: defaults.get(&name).cloned(),
            })
            .collect();
        crate::subgraphs::composition::compose(self, &specs, edge_config, false)
    }

    fn collapse_to_node_with_defaults(
        &self,
        agg_functions: HashMap<AttrName, String>,
        defaults: HashMap<AttrName, AttrValue>,
    ) -> GraphResult<NodeId> {
        let config = EdgeAggregationConfig {
            edge_to_external: ExternalEdgeStrategy::None,
            ..Default::default()
        };
        self.collapse_to_node_with_defaults_and_edge_config(agg_functions, defaults, &config)
    }

    /// Create meta-edges with configurable aggregation strategy
    ///
    /// This enhanced method provides full control over edge aggregation behavior:
    /// - External edge handling: copy, aggregate, count, or none
    /// - Meta-to-meta edge strategy: auto, explicit, or none
    /// - Per-attribute aggregation functions with defaults
    ///
    ///   Aggregate attribute with defaults for missing values
    fn aggregate_attribute_with_defaults(
        &self,
        attr_name: &str,
        agg_function: &str,
        defaults: &HashMap<AttrName, AttrValue>,
    ) -> GraphResult<AttrValue> {
        use crate::subgraphs::hierarchical::AggregationFunction;

        let attr_name: AttrName = attr_name.into();
        let agg_func = AggregationFunction::from_string(agg_function)?;

        // Special handling for Count aggregation - count all nodes in subgraph
        if matches!(agg_func, AggregationFunction::Count) {
            return Ok(AttrValue::Int(self.node_set().len() as i64));
        }

        // Collect all values for this attribute from nodes in the subgraph
        let mut values = Vec::new();

        let mut nodes: Vec<_> = self.node_set().iter().copied().collect();
        nodes.sort_unstable();
        for node_id in nodes {
            if let Some(value) = self.get_node_attribute(node_id, &attr_name)? {
                values.push(value);
            }
        }

        // If no values found, provide sensible defaults based on aggregation function
        if values.is_empty() {
            if let Some(default_value) = defaults.get(&attr_name) {
                return Ok(default_value.clone());
            }
            let default = match agg_function {
                "sum" => AttrValue::Int(0),
                "mean" | "min" | "max" => AttrValue::Float64(0.0),
                "first" | "concat" => AttrValue::Text("".to_string()),
                _ => AttrValue::Int(0),
            };
            Ok(default)
        } else {
            // Apply aggregation with collected values
            agg_func.aggregate(&values)
        }
    }

    /// - Edge filtering based on count and attributes
    ///
    /// # Arguments
    /// * `meta_node_id` - The meta-node to create edges from
    /// * `config` - Edge aggregation configuration
    fn create_meta_edges_with_config(
        &self,
        meta_node_id: NodeId,
        config: &EdgeAggregationConfig,
    ) -> GraphResult<()> {
        let binding = self.graph_ref();
        let mut graph = binding.borrow_mut();
        if let Some(view) = self.frozen_view() {
            graph.validate_bound_source(view, true)?;
        }
        if !graph.contains_node(meta_node_id) {
            return Err(GraphError::InvalidInput("Meta-node is inactive".into()));
        }
        let staged = if config.edge_to_external == ExternalEdgeStrategy::Contract {
            crate::subgraphs::composition::contraction_edges(
                &graph,
                self.frozen_view().map(|view| view.read_state()),
                self.node_set(),
                self.edge_set(),
                config,
            )?
        } else {
            crate::subgraphs::composition::boundary_edges(
                &graph,
                self.frozen_view().map(|view| view.read_state()),
                self.node_set(),
                meta_node_id,
                config,
            )?
        };
        graph.add_edges_with_attrs(staged)?;
        Ok(())
    }

    /// Helper method to create an aggregated meta-edge
    fn create_aggregated_meta_edge(
        &self,
        graph: &mut crate::api::graph::Graph,
        meta_node_id: NodeId,
        target_node: NodeId,
        edge_count: u32,
        attr_collections: std::collections::HashMap<AttrName, Vec<AttrValue>>,
        config: &EdgeAggregationConfig,
    ) -> GraphResult<()> {
        let mut attrs = HashMap::new();
        for (name, values) in attr_collections {
            if !values.is_empty() {
                let function = config
                    .edge_aggregation
                    .get(&name)
                    .unwrap_or(&config.default_aggregation);
                attrs.insert(name, function.aggregate(&values)?);
            }
        }
        crate::subgraphs::composition::decorate_edge(
            &mut attrs,
            meta_node_id,
            target_node,
            i64::from(edge_count),
            config,
        )?;
        graph.add_edges_with_attrs(vec![(meta_node_id, target_node, attrs)])?;
        Ok(())
    }

    /// Helper method to create a count-only meta-edge
    fn create_count_meta_edge(
        &self,
        graph: &mut crate::api::graph::Graph,
        meta_node_id: NodeId,
        target_node: NodeId,
        edge_count: u32,
        config: &EdgeAggregationConfig,
    ) -> GraphResult<()> {
        let mut attrs = HashMap::new();
        attrs.insert("edge_count".into(), AttrValue::Int(i64::from(edge_count)));
        crate::subgraphs::composition::decorate_edge(
            &mut attrs,
            meta_node_id,
            target_node,
            i64::from(edge_count),
            config,
        )?;
        graph.add_edges_with_attrs(vec![(meta_node_id, target_node, attrs)])?;
        Ok(())
    }

    /// Create meta-edges for a collapsed subgraph (legacy method)
    ///
    /// # Arguments
    /// * `meta_node_id` - The meta-node representing the collapsed subgraph
    ///
    /// # Behavior
    /// Creates two types of meta-edges:
    /// 1. Child-to-External: Edges from collapsed nodes to external nodes
    /// 2. Meta-to-Meta: Edges from collapsed nodes to other meta-nodes
    ///
    /// # Edge Aggregation
    /// - Multiple parallel edges are aggregated using sum by default
    /// - Edge attributes are aggregated (weight, etc.)
    fn create_meta_edges(&self, meta_node_id: NodeId) -> GraphResult<()> {
        // Use default configuration for backward compatibility
        self.create_meta_edges_with_config(meta_node_id, &EdgeAggregationConfig::default())
    }

    /// Get parent subgraph (if this is a sub-subgraph)
    ///
    /// # Returns
    /// Optional parent subgraph that contains this one
    fn parent_subgraph(&self) -> Option<Box<dyn SubgraphOperations>> {
        // TODO: Implement parent tracking for hierarchical subgraphs
        None
    }

    /// Get child subgraphs (if this contains other subgraphs)
    ///
    /// # Returns
    /// Vector of child subgraphs contained within this one
    fn child_subgraphs(&self) -> GraphResult<Vec<Box<dyn SubgraphOperations>>> {
        // TODO: Implement child tracking for hierarchical subgraphs
        Ok(Vec::new())
    }

    // === BULK ATTRIBUTE OPERATIONS (OPTIMIZED) ===

    /// Set node attributes only within this selection's exact membership.
    /// Unlike explicit live owner-wide writeback, this is a constrained mutation.
    fn set_selected_node_attrs(
        &self,
        attrs_values: HashMap<AttrName, Vec<(NodeId, AttrValue)>>,
    ) -> GraphResult<()> {
        // Frozen setters already validate both membership and their source pin.
        if self.frozen_view().is_none()
            && attrs_values
                .values()
                .flatten()
                .any(|(id, _)| !self.node_set().contains(id))
        {
            self.graph_ref()
                .borrow()
                .validate_node_attrs(&attrs_values, None)?;
            return Err(GraphError::InvalidInput(
                "Write target is outside the bound selection".into(),
            ));
        }
        self.set_node_attrs(attrs_values)
    }

    /// Set edge attributes within the exact edge domain, including parallel identities.
    fn set_selected_edge_attrs(
        &self,
        attrs_values: HashMap<AttrName, Vec<(EdgeId, AttrValue)>>,
    ) -> GraphResult<()> {
        if self.frozen_view().is_none()
            && attrs_values
                .values()
                .flatten()
                .any(|(id, _)| !self.edge_set().contains(id))
        {
            self.graph_ref()
                .borrow()
                .validate_edge_attrs(&attrs_values, None)?;
            return Err(GraphError::InvalidInput(
                "Write target is outside the bound selection".into(),
            ));
        }
        self.set_edge_attrs(attrs_values)
    }

    /// Set node attributes in bulk using the owner's whole-input validation.
    /// Inactive, unknown and duplicate targets reject the entire operation.
    ///
    /// # Arguments
    /// * `attrs_values` - HashMap mapping attribute names to vectors of (NodeId, AttrValue) pairs
    ///
    /// # Performance
    /// Uses optimized bulk operations for significant performance gains on large datasets
    fn set_node_attrs(
        &self,
        attrs_values: HashMap<AttrName, Vec<(NodeId, AttrValue)>>,
    ) -> GraphResult<()> {
        if let Some(view) = self.frozen_view() {
            if attrs_values
                .values()
                .flatten()
                .any(|(id, _)| !view.contains_node(*id))
            {
                return Err(GraphError::InvalidInput(
                    "Write target is outside the bound selection".into(),
                ));
            }
        }
        let binding = self.graph_ref();
        let mut graph = binding.borrow_mut();
        if let Some(view) = self.frozen_view() {
            graph.validate_bound_source(view, true)?;
        }
        graph.set_node_attrs(attrs_values)
    }

    /// Set a node column without dropping inactive or unknown targets.
    /// The owner validates the entire input before writing any assignment.
    fn set_node_attr_column(
        &self,
        attr_name: AttrName,
        node_values: Vec<(NodeId, AttrValue)>,
    ) -> GraphResult<()> {
        if let Some(view) = self.frozen_view() {
            if node_values.iter().any(|(id, _)| !view.contains_node(*id)) {
                return Err(GraphError::InvalidInput(
                    "Write target is outside the bound selection".into(),
                ));
            }
        }
        let binding = self.graph_ref();
        let mut graph = binding.borrow_mut();
        if let Some(view) = self.frozen_view() {
            graph.validate_bound_source(view, true)?;
        }
        graph.set_node_attr_column(attr_name, node_values)
    }

    /// Set edge attributes in bulk using optimized vectorized operations
    ///
    /// # Arguments
    /// * `attrs_values` - HashMap mapping attribute names to vectors of (EdgeId, AttrValue) pairs
    ///
    /// # Performance
    /// Uses optimized bulk operations for significant performance gains on large datasets
    fn set_edge_attrs(
        &self,
        attrs_values: HashMap<AttrName, Vec<(EdgeId, AttrValue)>>,
    ) -> GraphResult<()> {
        if let Some(view) = self.frozen_view() {
            if attrs_values
                .values()
                .flatten()
                .any(|(id, _)| !view.contains_edge(*id))
            {
                return Err(GraphError::InvalidInput(
                    "Write target is outside the bound selection".into(),
                ));
            }
        }
        let binding = self.graph_ref();
        let mut graph = binding.borrow_mut();
        if let Some(view) = self.frozen_view() {
            graph.validate_bound_source(view, true)?;
        }

        graph.set_edge_attrs(attrs_values)
    }

    /// MetaGraph Composer API - Clean interface for meta-node creation
    ///
    /// This is the new, intuitive way to create meta-nodes with flexible configuration.
    /// It replaces the complex EdgeAggregationConfig system with a simple, discoverable API.
    ///
    /// # Arguments
    /// * `node_aggs` - Node aggregation specifications (flexible input)
    /// * `edge_aggs` - Edge aggregation specifications  
    /// * `edge_strategy` - How to handle edges ("aggregate", "keep_external", "drop_all", "contract_all")
    /// * `preset` - Optional preset configuration
    /// * `include_edge_count` - Add edge_count attribute to meta-edges
    /// * `mark_entity_type` - Mark meta-nodes/edges with entity_type
    /// * `entity_type` - Entity type to use for marking
    ///
    /// # Returns
    /// A `MetaNodePlan` that can be previewed, modified, and executed with `.add_to_graph()`
    ///
    /// # Examples
    /// ```ignore
    /// // Basic usage
    /// let plan = subgraph.collapse(
    ///     vec![("avg_salary", "mean", Some("salary"))],
    ///     vec![("weight", "mean")],
    ///     EdgeStrategy::Aggregate,
    ///     None,
    ///     true,
    ///     true,
    ///     "meta".to_string()
    /// )?;
    /// let meta_node = plan.add_to_graph()?;
    /// ```ignore
    fn collapse(
        &self,
        node_aggs: Vec<(String, String, Option<String>)>, // (target, function, source)
        edge_aggs: Vec<(String, String)>,                 // (attr_name, function)
        edge_strategy: EdgeStrategy,
        node_strategy: NodeStrategy,
        preset: Option<String>,
        include_edge_count: bool,
        mark_entity_type: bool,
        entity_type: String,
    ) -> GraphResult<MetaNodePlan> {
        // Create base plan
        let mut plan = MetaNodePlan::new(self.node_set().clone(), self.edge_set().clone());

        // Set the node strategy
        plan.node_strategy = node_strategy;

        // Apply preset if provided
        if let Some(preset_name) = preset {
            plan = plan.with_preset(&preset_name)?;
        }

        // Add node aggregations
        for (target, function, source) in node_aggs {
            plan = plan.with_node_agg(target, function, source);
        }

        // Add edge aggregations
        for (attr_name, function) in edge_aggs {
            plan = plan.with_edge_agg(attr_name, function);
        }

        // Configure plan
        plan.edge_strategy = edge_strategy;
        plan.include_edge_count = include_edge_count;
        plan.mark_entity_type = mark_entity_type;
        plan.entity_type = entity_type;

        Ok(plan)
    }

    /// Build a composition using preset defaults followed by explicit overrides.
    fn collapse_with_options(
        &self,
        options: crate::subgraphs::composer::ComposerOptions,
    ) -> GraphResult<MetaNodePlan> {
        MetaNodePlan::from_options(self.node_set().clone(), self.edge_set().clone(), options)
    }

    /// Create a VizModule for this subgraph to enable visualization
    ///
    /// This method creates a thread-safe bridge to the visualization system
    /// by extracting the subgraph data into a DataSource wrapper.
    ///
    /// # Returns
    /// A VizModule that can be used for interactive and static visualization
    ///
    /// # Examples
    /// ```ignore
    /// let viz = subgraph.viz();
    /// viz.interactive(); // Start interactive visualization
    /// viz.static_viz("output.html"); // Generate static HTML
    /// ```ignore
    fn viz(&self) -> crate::viz::VizModule;
}

// Note: No default implementations provided to avoid conflicts.
// Each concrete subgraph type implements SubgraphOperations directly.
