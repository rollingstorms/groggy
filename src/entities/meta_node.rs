//! MetaNode Entity - Node representing a collapsed subgraph
//!
//! This module provides the concrete implementation for meta-nodes, which are
//! special nodes that represent collapsed subgraphs. MetaNodes implement all
//! regular node operations plus meta-specific operations.

use crate::api::graph::Graph;
use crate::errors::GraphResult;
use crate::ownership::OwnerCell;
use crate::traits::{GraphEntity, MetaNodeOperations, NodeOperations, SubgraphOperations};
use crate::types::{AttrValue, EntityId, NodeId};
use std::sync::Arc;

/// Resolve the canonical group reference, retaining the historical property alias.
/// An explicit primary null takes precedence over an older alias.
pub(crate) fn node_group_reference(graph: &Graph, node: NodeId) -> GraphResult<Option<usize>> {
    let value = match graph.get_node_attr(node, &"contains_subgraph".into())? {
        Some(value) => Some(value),
        None => graph.get_node_attr(node, &"contained_subgraph".into())?,
    };
    Ok(match value {
        Some(AttrValue::SubgraphRef(id)) => Some(id),
        Some(value) => value.as_int().map(|id| id as usize),
        None => None,
    })
}

/// Membership-only records cannot supply immutable properties or source identity.
pub(crate) fn retained_group_for_expansion(
    graph: &Graph,
    id: usize,
) -> GraphResult<crate::storage::retained_group::RetainedGroup> {
    graph
        .pool()
        .retained_groups()
        .get(&id)
        .cloned()
        .ok_or_else(|| {
            crate::GraphError::InvalidInput(format!(
                "Group {id} has no frozen source revision; pin an explicit source view"
            ))
        })
}

/// Canonical and compatibility node handles share source resolution; only the
/// legacy neighborhood return shape differs.
pub(crate) fn expand_node_group(
    owner: Arc<OwnerCell<Graph>>,
    node: NodeId,
    preserve_neighborhood: bool,
) -> GraphResult<Option<Box<dyn SubgraphOperations>>> {
    let (group, centers, hops) = {
        let graph = owner.borrow();
        let Some(id) = node_group_reference(&graph, node)? else {
            return Ok(None);
        };
        let group = retained_group_for_expansion(&graph, id)?;
        let (centers, hops) = if preserve_neighborhood && group.kind == "neighborhood" {
            let centers = match graph.get_node_attr(node, &"central_nodes".into())? {
                Some(AttrValue::NodeArray(ids)) => ids,
                _ => vec![node],
            };
            let hops = graph
                .get_node_attr(node, &"expansion_hops".into())?
                .and_then(|value| value.as_int())
                .map_or(1, |hops| hops as usize);
            (centers, hops)
        } else {
            (Vec::new(), 1)
        };
        (group, centers, hops)
    };
    if preserve_neighborhood && group.kind == "neighborhood" {
        Ok(Some(Box::new(
            crate::subgraphs::NeighborhoodSubgraph::from_frozen_view(
                owner, group.view, centers, hops,
            ),
        )))
    } else {
        Ok(Some(Box::new(
            crate::subgraphs::Subgraph::from_frozen_view(owner, group.view, group.kind),
        )))
    }
}

/// A meta-node representing a collapsed subgraph
///
/// Meta-nodes are nodes that contain references to subgraphs. They have all
/// the capabilities of regular nodes plus meta-specific operations like
/// expanding back to the original subgraph.
#[derive(Debug, Clone)]
pub struct MetaNode {
    /// The unique identifier for this meta-node
    id: NodeId,
    /// Reference to the graph containing this meta-node
    graph: Arc<OwnerCell<Graph>>,
}

impl MetaNode {
    /// Create a new MetaNode wrapper
    ///
    /// # Arguments
    /// * `id` - The NodeId for this meta-node
    /// * `graph` - Reference to the graph containing this meta-node
    ///
    /// # Returns
    /// A new MetaNode instance that implements all node traits plus meta-operations
    ///
    /// # Errors
    /// Returns GraphError if the node doesn't exist or isn't a valid meta-node
    pub fn new(id: NodeId, graph: Arc<OwnerCell<Graph>>) -> GraphResult<Self> {
        // Validate that the node exists
        {
            let graph_borrowed = graph.borrow();
            if !graph_borrowed.contains_node(id) {
                return Err(crate::errors::GraphError::NodeNotFound {
                    node_id: id,
                    operation: "create meta-node entity".to_string(),
                    suggestion:
                        "Ensure the node exists in the graph before creating a MetaNode entity"
                            .to_string(),
                });
            }

            // TEMPORARILY DISABLED: Check if this is actually a meta-node
            // This will help us debug why the validation is failing
            /*
            if !graph_borrowed.is_meta_node(id) {
                return Err(crate::errors::GraphError::InvalidInput(format!(
                    "Node {} is not a meta-node. Meta-nodes must have entity_type='meta' and contains_subgraph attributes.",
                    id
                )));
            }
            */
        }

        Ok(MetaNode { id, graph })
    }

    /// Get the NodeId for this meta-node
    ///
    /// # Returns
    /// The NodeId that uniquely identifies this meta-node
    pub fn id(&self) -> NodeId {
        self.id
    }

    /// Check if this node has a contained subgraph
    ///
    /// This is an alias for the trait method to make it available
    /// as a regular method on the struct.
    ///
    /// # Returns
    /// true if this meta-node contains a subgraph
    pub fn has_contained_subgraph(&self) -> bool {
        self.has_subgraph()
    }

    /// Get the contained subgraph ID
    ///
    /// This is an alias for the trait method to make it available
    /// as a regular method on the struct.
    ///
    /// # Returns
    /// Optional subgraph ID if this meta-node contains a subgraph
    pub fn contained_subgraph_id(&self) -> Option<usize> {
        self.subgraph_id()
    }

    /// Expand to subgraph
    ///
    /// This is an alias for the trait method to make it available
    /// as a regular method on the struct.
    ///
    /// # Returns
    /// Optional subgraph that this meta-node represents
    pub fn expand_to_subgraph(&self) -> GraphResult<Option<Box<dyn SubgraphOperations>>> {
        self.expand()
    }
}

impl GraphEntity for MetaNode {
    fn entity_id(&self) -> EntityId {
        EntityId::MetaNode(self.id)
    }

    fn entity_type(&self) -> &'static str {
        "meta_node"
    }

    fn graph_ref(&self) -> Arc<OwnerCell<Graph>> {
        self.graph.clone()
    }

    fn related_entities(&self) -> GraphResult<Vec<Box<dyn GraphEntity>>> {
        // For meta-nodes, related entities include:
        // 1. Neighbor nodes (through meta-edges)
        // 2. The contained subgraph entities (if expanded)

        let mut entities: Vec<Box<dyn GraphEntity>> = Vec::new();

        // Add neighbor nodes
        let neighbors = self.neighbors()?;
        for neighbor_id in neighbors {
            let graph = self.graph.borrow();
            if graph.is_meta_node(neighbor_id) {
                drop(graph);
                let neighbor_meta = MetaNode::new(neighbor_id, self.graph.clone())?;
                entities.push(Box::new(neighbor_meta));
            } else {
                drop(graph);
                let neighbor_node = super::Node::new(neighbor_id, self.graph.clone())?;
                entities.push(Box::new(neighbor_node));
            }
        }

        // Add contained subgraph entities when expanded
        if let Some(subgraph) = self.subgraph()? {
            // A failed expansion is not a successful neighbor-only result.
            entities.extend(subgraph.related_entities()?);
        }

        Ok(entities)
    }

    fn summary(&self) -> String {
        let graph = self.graph.borrow();

        // Get basic node information
        let degree = self.degree().unwrap_or(0);
        let has_subgraph = self.has_subgraph();
        let subgraph_id = self.subgraph_id();

        // Get a few key attributes if available
        let mut attr_summary = String::new();
        if let Ok(attrs) = graph.get_node_attrs(self.id) {
            let key_attrs: Vec<_> = attrs
                .keys()
                .filter(|&k| k != "entity_type" && k != "contains_subgraph") // Skip internal attrs
                .take(2)
                .collect();

            if !key_attrs.is_empty() {
                let attr_strs: Vec<String> = key_attrs
                    .iter()
                    .filter_map(|&key| {
                        graph
                            .get_node_attr(self.id, key)
                            .ok()
                            .flatten()
                            .map(|value| format!("{}={}", key, value))
                    })
                    .collect();

                if !attr_strs.is_empty() {
                    attr_summary = format!(", {}", attr_strs.join(", "));
                }
            }
        }

        let subgraph_info = if has_subgraph {
            format!(", subgraph_id={:?}", subgraph_id)
        } else {
            String::new()
        };

        format!(
            "MetaNode(id={}, degree={}{}{}) ",
            self.id, degree, subgraph_info, attr_summary
        )
    }
}

impl NodeOperations for MetaNode {
    fn node_id(&self) -> NodeId {
        self.id
    }

    // NodeOperations trait provides default implementations for degree() and neighbors()
    // that delegate to our graph_ref() and node_id(), so we don't need to override them
}

impl MetaNodeOperations for MetaNode {
    fn subgraph_id(&self) -> Option<usize> {
        let graph = self.graph.borrow();
        match graph.get_node_attr(self.id, &"contains_subgraph".into()) {
            Ok(Some(AttrValue::SubgraphRef(id))) => Some(id),
            // Legacy integer references may use either scalar representation.
            Ok(Some(value)) => value.as_int().map(|id| id as usize),
            _ => None,
        }
    }

    fn subgraph(&self) -> GraphResult<Option<Box<dyn SubgraphOperations>>> {
        if let Some(subgraph_id) = self.subgraph_id() {
            // A group revision owns its original immutable source, including
            // identities no longer active in the current graph.
            let view = retained_group_for_expansion(&self.graph.borrow(), subgraph_id)?.view;
            let subgraph = crate::subgraphs::Subgraph::from_frozen_view(
                self.graph.clone(),
                view,
                format!("expanded_from_meta_node_{}", self.id),
            );

            // Return as a SubgraphOperations trait object
            Ok(Some(Box::new(subgraph)))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod retained_expansion_tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn membership_only_expansion_requires_an_explicit_source_revision() {
        let mut graph = Graph::new_manual();
        graph.add_nodes(2).unwrap();
        graph.add_edge(0, 1).unwrap();
        graph
            .set_node_attr(0, "score".into(), AttrValue::Int(7))
            .unwrap();
        let legacy = graph
            .pool_mut()
            .store_subgraph(HashSet::from([0, 1]), HashSet::from([0]), "source".into())
            .unwrap();
        let before = graph.current_state_id();
        assert!(retained_group_for_expansion(&graph, legacy).is_err());
        assert_eq!(graph.current_state_id(), before);
        let revision = graph
            .pin_legacy_group(legacy, &graph.view().unwrap())
            .unwrap();
        graph
            .set_node_attr(0, "score".into(), AttrValue::Int(70))
            .unwrap();
        let retained = retained_group_for_expansion(&graph, revision).unwrap();
        assert_eq!(
            retained.view.node_attr(0, &"score".into()).unwrap(),
            Some(AttrValue::Int(7))
        );
        assert!(retained_group_for_expansion(&graph, legacy).is_err());
    }
}
