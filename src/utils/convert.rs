//! Graph conversion utilities
//!
//! This module provides conversion functionality for graphs and subgraphs,
//! including exports to NetworkX format and other external representations.

use crate::api::graph::Graph;
use crate::errors::{GraphError, GraphResult};
use crate::subgraphs::subgraph::Subgraph;
use crate::types::{AttrValue, NodeId};
use std::collections::HashMap;

/// NetworkX graph representation
///
/// This struct holds the data needed to create a NetworkX graph in Python.
/// It uses standard Rust types that can be easily serialized to Python.
#[derive(Debug, Clone)]
pub struct NetworkXGraph {
    /// Graph type (directed or undirected)
    pub directed: bool,
    /// Nodes with their attributes
    pub nodes: Vec<NetworkXNode>,
    /// Edges with their attributes
    pub edges: Vec<NetworkXEdge>,
    /// Graph-level attributes
    pub graph_attrs: HashMap<String, NetworkXValue>,
}

/// Presentation options for the existing compatibility export format.
#[derive(Debug, Clone, Copy)]
pub struct NetworkXExportOptions<'a> {
    /// Omitted direction preserves source orientation; no reverse edges are synthesized.
    pub directed: Option<bool>,
    /// When false, property payloads are neither read nor converted.
    pub include_attributes: bool,
    /// Prefix for every exported node property name.
    pub node_attr_prefix: &'a str,
    /// Prefix for every exported edge property name.
    pub edge_attr_prefix: &'a str,
}
impl Default for NetworkXExportOptions<'_> {
    fn default() -> Self {
        Self {
            directed: None,
            include_attributes: true,
            node_attr_prefix: "",
            edge_attr_prefix: "",
        }
    }
}

/// NetworkX node representation
#[derive(Debug, Clone)]
pub struct NetworkXNode {
    pub id: NodeId,
    pub attributes: HashMap<String, NetworkXValue>,
}

/// NetworkX edge representation
#[derive(Debug, Clone)]
pub struct NetworkXEdge {
    pub source: NodeId,
    pub target: NodeId,
    pub attributes: HashMap<String, NetworkXValue>,
}

/// NetworkX-compatible attribute value
#[derive(Debug, Clone)]
pub enum NetworkXValue {
    String(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    Null,
}

impl From<&AttrValue> for NetworkXValue {
    fn from(attr_value: &AttrValue) -> Self {
        match attr_value {
            AttrValue::Text(s) => NetworkXValue::String(s.clone()),
            AttrValue::Int(i) => NetworkXValue::Integer(*i),
            AttrValue::Float(f) => NetworkXValue::Float((*f) as f64),
            AttrValue::Float64(f) => NetworkXValue::Float(*f),
            AttrValue::UtcInstant(f) => NetworkXValue::String(f.to_string()),
            AttrValue::Date(f) => NetworkXValue::String(f.to_string()),
            AttrValue::Duration(f) => NetworkXValue::String(f.to_string()),
            AttrValue::Float64Vec(v) => NetworkXValue::String(format!("{v:?}")),
            AttrValue::SmallInt(i) => NetworkXValue::Integer(*i as i64),
            AttrValue::Bool(b) => NetworkXValue::Boolean(*b),
            AttrValue::Null => NetworkXValue::Null,
            AttrValue::CompactText(s) => NetworkXValue::String(s.as_str().to_string()),
            AttrValue::FloatVec(vec) => {
                // Convert float vector to a string representation for NetworkX
                let formatted = format!("{:?}", vec);
                NetworkXValue::String(formatted)
            }
            AttrValue::Bytes(bytes) => {
                // Convert bytes to a hex string representation
                let hex_string = bytes
                    .iter()
                    .map(|b| format!("{:02x}", b))
                    .collect::<Vec<_>>()
                    .join("");
                NetworkXValue::String(format!("bytes:{}", hex_string))
            }
            AttrValue::CompressedText(compressed) => {
                // Try to decompress, fallback to a placeholder
                match compressed.decompress_text() {
                    Ok(text) => NetworkXValue::String(text),
                    Err(_) => NetworkXValue::String("<compressed_text>".to_string()),
                }
            }
            AttrValue::CompressedFloatVec(compressed) => {
                // Try to decompress, fallback to a placeholder
                match compressed.decompress_float_vec() {
                    Ok(vec) => {
                        let formatted = format!("{:?}", vec);
                        NetworkXValue::String(formatted)
                    }
                    Err(_) => NetworkXValue::String("<compressed_float_vec>".to_string()),
                }
            }
            AttrValue::SubgraphRef(id) => NetworkXValue::String(format!("subgraph_ref:{}", id)),
            AttrValue::NodeArray(nodes) => {
                let formatted = format!("{:?}", nodes);
                NetworkXValue::String(formatted)
            }
            AttrValue::EdgeArray(edges) => {
                let formatted = format!("{:?}", edges);
                NetworkXValue::String(formatted)
            }
            AttrValue::IntVec(v) => {
                let formatted = format!("{:?}", v);
                NetworkXValue::String(formatted)
            }
            AttrValue::TextVec(v) => {
                let formatted = format!("{:?}", v);
                NetworkXValue::String(formatted)
            }
            AttrValue::BoolVec(v) => {
                let formatted = format!("{:?}", v);
                NetworkXValue::String(formatted)
            }
            AttrValue::Json(s) => NetworkXValue::String(s.clone()),
        }
    }
}

/// Borrow exactly one current owner or retained immutable source for export.
enum ExportSource<'a> {
    Live(&'a Graph),
    Frozen(&'a crate::GraphView),
}
impl ExportSource<'_> {
    fn attributes(&self, id: usize, node: bool) -> GraphResult<HashMap<String, NetworkXValue>> {
        match self {
            Self::Live(graph) => {
                graph.map_current_attributes(id, node, |value| NetworkXValue::from(value))
            }
            Self::Frozen(view) => {
                let snapshot = view.read_state().snapshot();
                let rows = if node {
                    &snapshot.node_attributes
                } else {
                    &snapshot.edge_attributes
                };
                Ok(rows
                    .get(&id)
                    .into_iter()
                    .flat_map(|row| row.iter())
                    .map(|(name, value)| (name.clone(), NetworkXValue::from(value)))
                    .collect())
            }
        }
    }
    fn endpoints(&self, edge: crate::EdgeId) -> GraphResult<(NodeId, NodeId)> {
        match self {
            Self::Live(graph) => graph.edge_endpoints(edge),
            Self::Frozen(view) => view.edge_endpoints(edge),
        }
    }
    fn directed(&self) -> bool {
        match self {
            Self::Live(graph) => graph.is_directed(),
            Self::Frozen(view) => view.is_directed(),
        }
    }
}

fn export_selection(
    source: ExportSource<'_>,
    mut node_ids: Vec<NodeId>,
    mut edge_ids: Vec<crate::EdgeId>,
    subgraph_type: Option<&str>,
    options: &NetworkXExportOptions<'_>,
) -> GraphResult<NetworkXGraph> {
    node_ids.sort_unstable();
    edge_ids.sort_unstable();
    let nodes = node_ids
        .into_iter()
        .map(|id| {
            Ok(NetworkXNode {
                id,
                attributes: if options.include_attributes {
                    source.attributes(id, true)?
                } else {
                    HashMap::new()
                },
            })
        })
        .collect::<GraphResult<Vec<_>>>()?;
    let edges = edge_ids
        .into_iter()
        .map(|id| {
            let (u, v) = source.endpoints(id)?;
            Ok(NetworkXEdge {
                source: u,
                target: v,
                attributes: if options.include_attributes {
                    source.attributes(id, false)?
                } else {
                    HashMap::new()
                },
            })
        })
        .collect::<GraphResult<Vec<_>>>()?;
    let mut graph_attrs = HashMap::from([
        (
            "groggy_version".into(),
            NetworkXValue::String(crate::VERSION.into()),
        ),
        ("directed".into(), NetworkXValue::Boolean(source.directed())),
    ]);
    if let Some(name) = subgraph_type {
        graph_attrs.insert("subgraph_type".into(), NetworkXValue::String(name.into()));
        graph_attrs.insert(
            "subgraph_node_count".into(),
            NetworkXValue::Integer(nodes.len() as i64),
        );
        graph_attrs.insert(
            "subgraph_edge_count".into(),
            NetworkXValue::Integer(edges.len() as i64),
        );
    }
    Ok(NetworkXGraph {
        directed: source.directed(),
        nodes,
        edges,
        graph_attrs,
    }
    .apply_options(options))
}

/// Convert active graph membership through checked borrowed property reads.
pub fn graph_to_networkx(graph: &Graph) -> GraphResult<NetworkXGraph> {
    graph_to_networkx_with_options(graph, &NetworkXExportOptions::default())
}

/// Export current membership with property projection and presentation options.
pub fn graph_to_networkx_with_options(
    graph: &Graph,
    options: &NetworkXExportOptions<'_>,
) -> GraphResult<NetworkXGraph> {
    export_selection(
        ExportSource::Live(graph),
        graph.node_ids(),
        graph.edge_ids(),
        None,
        options,
    )
}

/// Convert one selected source, rejecting stale/incomplete live membership.
/// Frozen exports borrow retained values directly; no full snapshot copy is made.
pub fn subgraph_to_networkx(subgraph: &Subgraph) -> GraphResult<NetworkXGraph> {
    subgraph_to_networkx_with_options(subgraph, &NetworkXExportOptions::default())
}

/// Export selected captured/current membership with explicit property projection.
pub fn subgraph_to_networkx_with_options(
    subgraph: &Subgraph,
    options: &NetworkXExportOptions<'_>,
) -> GraphResult<NetworkXGraph> {
    if let Some(view) = subgraph.frozen_view() {
        export_selection(
            ExportSource::Frozen(view),
            view.node_ids(),
            view.edge_ids(),
            Some(subgraph.subgraph_type()),
            options,
        )
    } else {
        let owner = subgraph.graph();
        let graph = owner.borrow();
        subgraph.validate_query_scope(&graph)?;
        export_selection(
            ExportSource::Live(&graph),
            subgraph.node_ids(),
            subgraph.edge_ids(),
            Some(subgraph.subgraph_type()),
            options,
        )
    }
}

impl NetworkXGraph {
    /// Apply presentation options to an owned export. Omitted direction preserves source.
    pub fn apply_options(mut self, options: &NetworkXExportOptions<'_>) -> Self {
        if let Some(directed) = options.directed {
            self.directed = directed;
            self.graph_attrs
                .insert("directed".into(), NetworkXValue::Boolean(directed));
        }
        fn attributes(attrs: &mut HashMap<String, NetworkXValue>, include: bool, prefix: &str) {
            if !include {
                attrs.clear();
            } else if !prefix.is_empty() {
                *attrs = attrs
                    .drain()
                    .map(|(name, value)| (format!("{prefix}{name}"), value))
                    .collect();
            }
        }
        for node in &mut self.nodes {
            attributes(
                &mut node.attributes,
                options.include_attributes,
                options.node_attr_prefix,
            );
        }
        for edge in &mut self.edges {
            attributes(
                &mut edge.attributes,
                options.include_attributes,
                options.edge_attr_prefix,
            );
        }
        self
    }
    /// Whether simple destination storage would collapse distinct exported edges.
    pub fn has_parallel_edges(&self) -> bool {
        let mut seen = rustc_hash::FxHashSet::default();
        self.edges.iter().any(|edge| {
            let pair = if self.directed || edge.source <= edge.target {
                (edge.source, edge.target)
            } else {
                (edge.target, edge.source)
            };
            !seen.insert(pair)
        })
    }
}

/// Convert NetworkX graph back to Graph (for future bidirectional conversion)
pub fn networkx_to_graph(nx_graph: NetworkXGraph) -> GraphResult<Graph> {
    let mut graph = if nx_graph.directed {
        Graph::new_directed_manual()
    } else {
        Graph::new_undirected_manual()
    };

    // Create a mapping from original node IDs to new node IDs
    let mut node_id_map = HashMap::new();

    // Add nodes
    for nx_node in &nx_graph.nodes {
        let new_node_id = graph.add_node()?;
        node_id_map.insert(nx_node.id, new_node_id);

        // Set node attributes (skip entity_type as it's automatically managed)
        for (attr_name, nx_value) in &nx_node.attributes {
            // Skip entity_type - it's immutable and set automatically by add_node
            if attr_name == "entity_type" {
                continue;
            }
            let attr_value = networkx_value_to_attr_value(nx_value)?;
            graph.set_node_attr(new_node_id, attr_name.clone(), attr_value)?;
        }
    }

    // Add edges
    for nx_edge in &nx_graph.edges {
        let source = node_id_map.get(&nx_edge.source).ok_or_else(|| {
            GraphError::InvalidInput(format!(
                "Source node {} not found in node mapping",
                nx_edge.source
            ))
        })?;
        let target = node_id_map.get(&nx_edge.target).ok_or_else(|| {
            GraphError::InvalidInput(format!(
                "Target node {} not found in node mapping",
                nx_edge.target
            ))
        })?;

        let edge_id = graph.add_edge(*source, *target)?;

        // Set edge attributes
        for (attr_name, nx_value) in &nx_edge.attributes {
            let attr_value = networkx_value_to_attr_value(nx_value)?;
            graph.set_edge_attr(edge_id, attr_name.clone(), attr_value)?;
        }
    }

    Ok(graph)
}

/// Convert NetworkXValue to AttrValue
fn networkx_value_to_attr_value(nx_value: &NetworkXValue) -> GraphResult<AttrValue> {
    match nx_value {
        NetworkXValue::String(s) => Ok(AttrValue::Text(s.clone())),
        NetworkXValue::Integer(i) => Ok(AttrValue::Int(*i)),
        NetworkXValue::Float(f) => Ok(AttrValue::Float64(*f)),
        NetworkXValue::Boolean(b) => Ok(AttrValue::Bool(*b)),
        NetworkXValue::Null => Ok(AttrValue::Null),
    }
}

/// Trait to add to_networkx method to Graph
pub trait ToNetworkX {
    /// Convert to NetworkX representation
    fn to_networkx(&self) -> GraphResult<NetworkXGraph>;
}

impl ToNetworkX for Graph {
    fn to_networkx(&self) -> GraphResult<NetworkXGraph> {
        graph_to_networkx(self)
    }
}

impl ToNetworkX for Subgraph {
    fn to_networkx(&self) -> GraphResult<NetworkXGraph> {
        subgraph_to_networkx(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::graph::Graph;
    use crate::types::AttrValue;

    #[test]
    fn test_graph_to_networkx() {
        let mut graph = Graph::new_directed_manual();

        // Add nodes with attributes
        let node1 = graph.add_node().unwrap();
        let node2 = graph.add_node().unwrap();
        graph
            .set_node_attr(
                node1,
                "name".to_string(),
                AttrValue::Text("Alice".to_string()),
            )
            .unwrap();
        graph
            .set_node_attr(
                node2,
                "name".to_string(),
                AttrValue::Text("Bob".to_string()),
            )
            .unwrap();

        // Add edge with attributes
        let edge = graph.add_edge(node1, node2).unwrap();
        graph
            .set_edge_attr(edge, "weight".to_string(), AttrValue::Float(0.8))
            .unwrap();

        // Convert to NetworkX
        let nx_graph = graph.to_networkx().unwrap();

        assert!(nx_graph.directed);
        assert_eq!(nx_graph.nodes.len(), 2);
        assert_eq!(nx_graph.edges.len(), 1);

        // Check node attributes
        let alice_node = nx_graph.nodes.iter().find(|n| n.id == node1).unwrap();
        match alice_node.attributes.get("name").unwrap() {
            NetworkXValue::String(name) => assert_eq!(name, "Alice"),
            _ => panic!("Expected string attribute"),
        }

        // Check edge attributes
        let edge_data = &nx_graph.edges[0];
        match edge_data.attributes.get("weight").unwrap() {
            NetworkXValue::Float(weight) => assert!((*weight - 0.8).abs() < 1e-6),
            _ => panic!("Expected float attribute"),
        }
    }

    #[test]
    fn test_subgraph_to_networkx() {
        let mut graph = Graph::new_undirected_manual();

        // Create a simple graph
        let node1 = graph.add_node().unwrap();
        let node2 = graph.add_node().unwrap();
        let node3 = graph.add_node().unwrap();

        graph
            .set_node_attr(node1, "value".to_string(), AttrValue::Int(1))
            .unwrap();
        graph
            .set_node_attr(node2, "value".to_string(), AttrValue::Int(2))
            .unwrap();
        graph
            .set_node_attr(node3, "value".to_string(), AttrValue::Int(3))
            .unwrap();

        let _edge1 = graph.add_edge(node1, node2).unwrap();
        let _edge2 = graph.add_edge(node2, node3).unwrap();

        // Create subgraph with just node2 and node3
        use crate::ownership::OwnerCell;
        use std::collections::HashSet;
        use std::sync::Arc;

        let graph_rc = Arc::new(OwnerCell::new(graph));
        let subgraph_nodes = HashSet::from([node2, node3]);
        let subgraph = Subgraph::from_nodes(graph_rc, subgraph_nodes, "test".to_string()).unwrap();

        // Convert subgraph to NetworkX
        let nx_graph = subgraph.to_networkx().unwrap();

        assert!(!nx_graph.directed);
        assert_eq!(nx_graph.nodes.len(), 2);
        assert_eq!(nx_graph.edges.len(), 1);

        // Check that only subgraph nodes are included
        let node_ids: Vec<NodeId> = nx_graph.nodes.iter().map(|n| n.id).collect();
        assert!(node_ids.contains(&node2));
        assert!(node_ids.contains(&node3));
        assert!(!node_ids.contains(&node1));
    }

    #[test]
    fn test_bidirectional_conversion() {
        let mut original_graph = Graph::new_undirected_manual();

        // Create a simple graph
        let node1 = original_graph.add_node().unwrap();
        let node2 = original_graph.add_node().unwrap();
        original_graph
            .set_node_attr(node1, "name".to_string(), AttrValue::Text("A".to_string()))
            .unwrap();
        original_graph
            .set_node_attr(node2, "name".to_string(), AttrValue::Text("B".to_string()))
            .unwrap();

        let edge = original_graph.add_edge(node1, node2).unwrap();
        original_graph
            .set_edge_attr(edge, "weight".to_string(), AttrValue::Float(1.5))
            .unwrap();

        // Convert to NetworkX and back
        let nx_graph = original_graph.to_networkx().unwrap();
        let reconstructed_graph = networkx_to_graph(nx_graph).unwrap();

        // Check that the reconstructed graph has the same structure
        assert_eq!(reconstructed_graph.node_ids().len(), 2);
        assert_eq!(reconstructed_graph.edge_ids().len(), 1);

        // Note: Node IDs may be different after reconstruction, so we check by count
        // In a more sophisticated test, we could check attributes match
    }

    #[test]
    fn corrupt_property_indices_reject_unless_properties_are_explicitly_excluded() {
        for node in [false, true] {
            let mut graph = Graph::new_manual();
            graph.add_nodes(2).unwrap();
            graph.add_edge(0, 1).unwrap();
            if node {
                graph
                    .space_mut()
                    .set_node_attr_index(0, "broken".into(), usize::MAX);
            } else {
                graph
                    .space_mut()
                    .set_edge_attr_index(0, "broken".into(), usize::MAX);
            }
            assert!(graph_to_networkx(&graph).is_err());
            let options = NetworkXExportOptions {
                include_attributes: false,
                ..Default::default()
            };
            let result = graph_to_networkx_with_options(&graph, &options).unwrap();
            assert_eq!(result.nodes.len(), 2);
            assert_eq!(result.edges.len(), 1);
            assert!(result.nodes.iter().all(|node| node.attributes.is_empty()));
            assert!(result.edges.iter().all(|edge| edge.attributes.is_empty()));
        }
    }
}
