//! NodeOperations - Interface for node entities in our existing GraphPool
//!
//! This trait provides a unified interface for nodes that leverages our existing
//! efficient node storage and algorithms. All node operations delegate to our
//! optimized GraphPool/GraphSpace/HistoryForest infrastructure.

use crate::errors::{GraphError, GraphResult};
use crate::query::traversal::TraversalEngine;
use crate::traits::{GraphEntity, SubgraphOperations};
use crate::types::{AttrName, AttrValue, NodeId};
use std::collections::HashMap;

/// Common operations that all node-like entities support
///
/// This trait provides a unified interface over our existing efficient node storage.
/// All node operations delegate to existing optimized algorithms and storage systems.
///
/// # Design Principles
/// - **Storage Integration**: All operations use existing GraphPool/GraphSpace infrastructure
/// - **Algorithm Reuse**: All operations delegate to existing optimized node algorithms
/// - **Zero Copying**: Attribute access returns references to GraphPool data
/// - **Hierarchical Support**: Meta-nodes can expand to subgraphs stored in GraphPool
pub trait NodeOperations: GraphEntity {
    /// Node ID (our existing efficient type)
    ///
    /// # Returns
    /// The NodeId for this node entity
    ///
    /// # Performance
    /// O(1) - Direct field access
    fn node_id(&self) -> NodeId;

    /// Node degree using our existing algorithms
    ///
    /// # Returns
    /// Number of edges connected to this node
    ///
    /// # Performance
    /// Uses existing efficient degree calculation with GraphSpace
    fn degree(&self) -> GraphResult<usize> {
        let graph_ref = self.graph_ref();
        let graph = graph_ref.borrow();
        graph.degree(self.node_id())
    }

    /// Neighbors using our existing efficient topology
    ///
    /// # Returns
    /// Vector of neighboring node IDs
    ///
    /// # Performance
    /// Uses existing efficient neighbor lookup with GraphSpace
    fn neighbors(&self) -> GraphResult<Vec<NodeId>> {
        let graph_ref = self.graph_ref();
        let graph = graph_ref.borrow();
        graph.neighbors(self.node_id())
    }

    /// All attributes of an active node
    ///
    /// # Returns
    /// HashMap of all attributes for this node
    ///
    /// # Performance
    /// Uses the graph's active-state check before reading columnar values
    fn node_attributes(&self) -> GraphResult<HashMap<AttrName, AttrValue>> {
        let binding = self.graph_ref();
        let graph = binding.borrow();
        graph.get_node_attrs(self.node_id())
    }

    /// Get specific node attribute from GraphPool
    ///
    /// # Arguments
    /// * `name` - Attribute name to retrieve
    ///
    /// # Returns
    /// Optional reference to attribute value in GraphPool
    ///
    /// # Performance
    /// O(1) - Direct lookup in optimized columnar storage
    fn get_node_attribute(&self, name: &AttrName) -> GraphResult<Option<AttrValue>> {
        self.get_attribute(name) // Delegates to GraphEntity default implementation
    }

    /// Set node attribute in GraphPool
    ///
    /// # Arguments
    /// * `name` - Attribute name to set
    /// * `value` - Attribute value to store
    ///
    /// # Performance
    /// Uses existing efficient GraphPool attribute storage with memory pooling
    fn set_node_attribute(&self, name: AttrName, value: AttrValue) -> GraphResult<()> {
        self.set_attribute(name, value) // Delegates to GraphEntity default implementation
    }

    // === HIERARCHICAL OPERATIONS (Integration with meta-nodes) ===

    /// Expand meta-node to its contained subgraph
    ///
    /// # Returns
    /// Optional subgraph contained within this meta-node (None for regular nodes)
    ///
    /// # Performance
    /// Queries GraphPool for subgraph reference, then reconstructs appropriate subgraph type
    fn expand_to_subgraph(&self) -> GraphResult<Option<Box<dyn SubgraphOperations>>> {
        crate::entities::meta_node::expand_node_group(self.graph_ref(), self.node_id(), false)
    }

    /// Check if this is a meta-node (contains a subgraph)
    ///
    /// # Returns
    /// true if this node contains a subgraph reference in GraphPool
    ///
    /// # Performance
    /// O(1) - Single attribute lookup in GraphPool
    fn is_meta_node(&self) -> bool {
        crate::entities::meta_node::node_group_reference(&self.graph_ref().borrow(), self.node_id())
            .map(|reference| reference.is_some())
            .unwrap_or(false)
    }

    /// Get entities contained within this meta-node
    ///
    /// # Returns
    /// Vector of entities contained within this meta-node's subgraph
    ///
    /// # Performance
    /// If meta-node: expands subgraph and returns its related entities
    /// If regular node: returns empty vector
    fn contained_entities(&self) -> GraphResult<Vec<Box<dyn GraphEntity>>> {
        if let Some(subgraph) = self.expand_to_subgraph()? {
            subgraph.related_entities()
        } else {
            Ok(Vec::new())
        }
    }

    // === ALGORITHM OPERATIONS ===

    /// Create neighborhood subgraph around this node
    ///
    /// # Arguments
    /// * `hops` - Number of hops to expand the neighborhood
    ///
    /// # Returns
    /// Frozen NeighborhoodSubgraph containing this node and its k-hop neighbors.
    /// Uses outgoing incidence for directed graphs and both orientations for
    /// undirected graphs, preserving induced parallel edges and self-loops.
    /// Missing/inactive centers reject even for zero hops.
    ///
    /// # Performance
    /// Uses existing efficient neighborhood expansion algorithm
    fn neighborhood(&self, hops: usize) -> GraphResult<Box<dyn SubgraphOperations>> {
        let binding = self.graph_ref();
        let graph = binding.borrow();
        if !graph.contains_node(self.node_id()) {
            return Err(GraphError::node_not_found(
                self.node_id(),
                "expand node neighborhood",
            ));
        }
        let mut sampler = crate::subgraphs::neighborhood::NeighborhoodSampler::new();
        sampler.set_graph_ref(&binding);
        let result = sampler.unified_from_view(&graph.view()?, &[self.node_id()], hops)?;
        // The shared adapter already retained the receiver's source and the
        // specialized wrapper/ID; no owner reborrow or recapture is needed.
        Ok(Box::new(result))
    }

    /// Find shortest paths from this node to multiple targets
    ///
    /// # Arguments
    /// * `targets` - Slice of target node IDs
    ///
    /// # Returns
    /// Frozen path subgraphs in target order, including repeated reachable targets.
    /// Current inactive/unknown source or targets reject, even for empty requests.
    /// One captured source is shared by every result; no graph change is published.
    ///
    /// ```
    /// use groggy::{Graph, AttrValue, entities::Node, traits::NodeOperations};
    /// # fn main() -> groggy::GraphResult<()> {
    /// let mut graph = Graph::new();
    /// let a = graph.add_node()?;
    /// let b = graph.add_node()?;
    /// graph.add_edge(a, b)?;
    /// graph.set_node_attr(b, "score".into(), AttrValue::Int(1))?;
    /// let owner = graph.into_shared();
    /// let node = Node::new(a, owner.clone())?;
    /// let paths = node.shortest_paths(&[b])?;
    /// owner.borrow_mut().set_node_attr(b, "score".into(), AttrValue::Int(2))?;
    /// assert_eq!(paths[0].get_node_attribute(b, &"score".into())?, Some(AttrValue::Int(1)));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Performance
    /// Uses existing efficient shortest path algorithm with multiple targets
    fn shortest_paths(&self, targets: &[NodeId]) -> GraphResult<Vec<Box<dyn SubgraphOperations>>> {
        let binding = self.graph_ref();
        let graph = binding.borrow();
        let source = self.node_id();
        if !graph.contains_node(source) {
            return Err(GraphError::node_not_found(source, "traverse from start"));
        }
        // Validate the entire explicit domain, including unreachable targets.
        for &target in targets {
            if !graph.contains_node(target) {
                return Err(GraphError::node_not_found(target, "traverse to end"));
            }
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        // Keep one immutable capture alive through all result wrapping. The
        // default-view weak cache shares it; it creates no permanent history pin.
        let _capture = graph.view()?;
        let mut engine = TraversalEngine::new();
        let mut selected = Vec::new();
        for &target in targets {
            if let Some(path) = engine.shortest_path(
                &graph.pool(),
                graph.space(),
                source,
                target,
                crate::query::traversal::PathFindingOptions::default(),
            )? {
                selected.push((target, path));
            }
        }
        drop(graph);
        selected
            .into_iter()
            .map(|(target, path)| {
                let result = crate::subgraphs::Subgraph::new(
                    binding.clone(),
                    path.nodes.into_iter().collect(),
                    path.edges.into_iter().collect(),
                    format!("path_{source}_{target}"),
                )
                .freeze()?;
                Ok(Box::new(result) as Box<dyn SubgraphOperations>)
            })
            .collect()
    }

    /// Get all edges connected to this node
    ///
    /// # Returns
    /// Vector of edge IDs connected to this node
    ///
    /// # Performance
    /// Uses existing efficient edge enumeration with GraphSpace
    fn incident_edges(&self) -> GraphResult<Vec<crate::types::EdgeId>> {
        let binding = self.graph_ref();
        let graph = binding.borrow();
        graph.incident_edges(self.node_id())
    }

    /// Check if this node is connected to another node
    ///
    /// # Arguments
    /// * `other` - Other node ID to check connection with
    ///
    /// # Returns
    /// true if there's an edge between this node and the other node
    ///
    /// # Performance
    /// Uses existing efficient edge existence check
    fn is_connected_to(&self, other: NodeId) -> GraphResult<bool> {
        let binding = self.graph_ref();
        let graph = binding.borrow();
        graph.has_edge_between(self.node_id(), other)
    }

    // === BULK ATTRIBUTE OPERATIONS ===
    // Note: Bulk operations are available via SubgraphOperations::set_node_attrs()
    // for cross-entity bulk operations. Individual nodes use single attribute methods.
}
