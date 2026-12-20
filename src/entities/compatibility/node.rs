//! EntityNode - GraphEntity implementation for individual nodes
//!
//! This module provides EntityNode, which wraps individual nodes with
//! the GraphEntity and NodeOperations traits, enabling unified access
//! to nodes through the trait system.

use crate::api::graph::Graph;
use crate::errors::GraphResult;
use crate::ownership::OwnerCell;
use crate::traits::{GraphEntity, NodeOperations, SubgraphOperations};
use crate::types::{AttrName, AttrValue, EdgeId, EntityId, NodeId};
use std::collections::HashMap;
use std::sync::Arc;

/// A wrapper around a NodeId that implements GraphEntity and NodeOperations
///
/// EntityNode provides a unified interface to individual nodes, enabling
/// them to participate in the trait system while leveraging all existing
/// efficient storage and algorithms.
#[derive(Debug, Clone)]
pub struct EntityNode {
    // Canonical handle ownership; only legacy API/behavior adaptation lives here.
    inner: crate::entities::Node,
}

impl EntityNode {
    /// Create a new EntityNode wrapper for the given node
    pub fn new(node_id: NodeId, graph_ref: Arc<OwnerCell<Graph>>) -> Self {
        Self {
            inner: crate::entities::Node::from_id_unchecked(node_id, graph_ref),
        }
    }

    /// Get the wrapped node ID
    pub fn node_id(&self) -> NodeId {
        self.inner.id()
    }

    /// Check if this node exists in the graph
    pub fn exists(&self) -> bool {
        self.inner.graph_handle().borrow().has_node(self.inner.id())
    }
}

impl GraphEntity for EntityNode {
    fn entity_id(&self) -> EntityId {
        EntityId::Node(self.inner.id())
    }

    fn entity_type(&self) -> &'static str {
        "node"
    }

    fn graph_ref(&self) -> Arc<OwnerCell<Graph>> {
        self.inner.graph_handle().clone()
    }

    fn related_entities(&self) -> GraphResult<Vec<Box<dyn GraphEntity>>> {
        // Return neighboring nodes as EntityNode wrappers
        let graph = self.inner.graph_handle().borrow();
        let neighbor_ids = graph.neighbors(self.inner.id())?;

        let entities: Vec<Box<dyn GraphEntity>> = neighbor_ids
            .into_iter()
            .map(|neighbor_id| {
                Box::new(EntityNode::new(
                    neighbor_id,
                    self.inner.graph_handle().clone(),
                )) as Box<dyn GraphEntity>
            })
            .collect();

        Ok(entities)
    }

    fn summary(&self) -> String {
        let graph = self.inner.graph_handle().borrow();
        let degree = graph.degree(self.inner.id()).unwrap_or(0);
        format!("EntityNode(id={}, degree={})", self.inner.id(), degree)
    }
}

impl NodeOperations for EntityNode {
    fn node_id(&self) -> NodeId {
        self.inner.id()
    }

    fn degree(&self) -> GraphResult<usize> {
        let graph_ref = self.graph_ref();
        let graph = graph_ref.borrow();
        graph.degree(self.inner.id())
    }

    fn neighbors(&self) -> GraphResult<Vec<NodeId>> {
        let graph_ref = self.graph_ref();
        let graph = graph_ref.borrow();
        graph.neighbors(self.inner.id())
    }

    fn node_attributes(&self) -> GraphResult<HashMap<AttrName, AttrValue>> {
        let graph = self.inner.graph_handle().borrow();
        graph.get_node_attrs(self.inner.id())
    }

    fn get_node_attribute(&self, name: &AttrName) -> GraphResult<Option<AttrValue>> {
        self.get_attribute(name) // Delegates to GraphEntity default implementation
    }

    fn set_node_attribute(&self, name: AttrName, value: AttrValue) -> GraphResult<()> {
        self.set_attribute(name, value) // Delegates to GraphEntity default implementation
    }

    fn expand_to_subgraph(&self) -> GraphResult<Option<Box<dyn SubgraphOperations>>> {
        crate::entities::meta_node::expand_node_group(self.graph_ref(), self.inner.id(), true)
    }

    // Traversal adapters share NodeOperations' checked immutable read boundary.

    fn incident_edges(&self) -> GraphResult<Vec<EdgeId>> {
        let graph = self.inner.graph_handle().borrow();
        graph.incident_edges(self.inner.id())
    }

    fn is_connected_to(&self, other: NodeId) -> GraphResult<bool> {
        let graph = self.inner.graph_handle().borrow();
        graph.has_edge_between(self.inner.id(), other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::graph::Graph;
    use crate::ownership::OwnerCell;
    use crate::types::AttrValue;
    use std::sync::Arc;

    #[test]
    fn test_entity_node_operations() {
        // Test EntityNode and NodeOperations functionality
        let mut graph = Graph::new_manual();

        // Create test nodes and edges
        let node1 = graph.add_node().unwrap();
        let node2 = graph.add_node().unwrap();
        let node3 = graph.add_node().unwrap();

        let _edge1 = graph.add_edge(node1, node2).unwrap();
        let _edge2 = graph.add_edge(node2, node3).unwrap();

        // Set some attributes
        graph
            .set_node_attr(
                node1,
                "name".to_string(),
                AttrValue::Text("Alice".to_string()),
            )
            .unwrap();
        graph
            .set_node_attr(node1, "age".to_string(), AttrValue::Int(25))
            .unwrap();

        // Create EntityNode
        let graph_rc = Arc::new(OwnerCell::new(graph));
        let entity_node = EntityNode::new(node1, graph_rc.clone());

        // Test GraphEntity interface
        assert_eq!(entity_node.entity_type(), "node");
        assert!(entity_node.exists());

        // Test NodeOperations interface
        assert_eq!(entity_node.node_id(), node1);

        // Test degree calculation
        let degree = entity_node.degree().unwrap();
        assert_eq!(degree, 1); // node1 has one edge to node2

        // Test neighbors
        let neighbors = entity_node.neighbors().unwrap();
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0], node2);

        // Test attribute access
        let name = entity_node.get_node_attribute(&"name".to_string()).unwrap();
        assert!(matches!(
            name,
            Some(AttrValue::Text(_)) | Some(AttrValue::CompactText(_))
        ));

        // Test related entities (should return neighbors as EntityNodes)
        let related = entity_node.related_entities().unwrap();
        assert_eq!(related.len(), 1);
        assert_eq!(related[0].entity_type(), "node");

        // Test connectivity
        let is_connected = entity_node.is_connected_to(node2).unwrap();
        assert!(is_connected);

        let is_not_connected = entity_node.is_connected_to(node3).unwrap();
        assert!(!is_not_connected);

        // EntityNode tests passed
    }
}
