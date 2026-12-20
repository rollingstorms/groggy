//! Compatibility visualization adapter over the shared checked graph snapshot.
use crate::core::{StreamingDataSchema, StreamingDataWindow};
use crate::display::render::{ColumnSchema, DataType};
use crate::subgraphs::Subgraph;
use crate::traits::SubgraphOperations;
use crate::types::AttrValue;
use crate::viz::streaming::data_source::{
    DataSource, GraphEdge, GraphMetadata, GraphNode, LayoutAlgorithm, NodePosition,
};
use crate::viz::streaming::GraphDataSource;
use crate::{GraphError, GraphResult};

/// Thread-safe immutable snapshot. Clones share the canonical visualization payload.
/// Legacy table columns remain id/label/type/attributes; graph/layout operations
/// delegate to GraphDataSource rather than maintaining a second layout engine.
#[derive(Debug, Clone)]
pub struct SubgraphDataSource {
    inner: GraphDataSource,
}

impl SubgraphDataSource {
    /// Capture all selected rows from one frozen source or one current owner guard.
    /// Stale members and endpoints outside the selection reject before publication.
    pub fn try_from_subgraph_operations<T: SubgraphOperations + ?Sized>(
        subgraph: &T,
    ) -> GraphResult<Self> {
        let frozen = subgraph.frozen_view();
        let owner = subgraph.graph_ref();
        let graph = frozen.is_none().then(|| owner.borrow());
        let mut node_ids: Vec<_> = subgraph.node_set().iter().copied().collect();
        let mut edge_ids: Vec<_> = subgraph.edge_set().iter().copied().collect();
        node_ids.sort_unstable();
        edge_ids.sort_unstable();
        let mut nodes = Vec::with_capacity(node_ids.len());
        for id in node_ids {
            let attributes = match frozen {
                Some(view) => {
                    if !view.nodes().contains(&id) {
                        return Err(GraphError::node_not_found(id, "visualization capture"));
                    }
                    view.read_state()
                        .snapshot()
                        .node_attributes
                        .get(&id)
                        .cloned()
                        .unwrap_or_default()
                }
                None => graph
                    .as_ref()
                    .ok_or_else(|| {
                        GraphError::InvalidInput("Missing visualization graph source".into())
                    })?
                    .get_node_attrs(id)?,
            };
            let label = attributes
                .get("label")
                .and_then(|value| value.get_text())
                .unwrap_or_else(|| format!("Node {id}"));
            nodes.push(GraphNode {
                id: id.to_string(),
                label: Some(label),
                position: None,
                attributes,
            });
        }
        let mut edges = Vec::with_capacity(edge_ids.len());
        for id in edge_ids {
            let (source, target, attributes) = match frozen {
                Some(view) => {
                    let (source, target) = view.edge_endpoints(id)?;
                    (
                        source,
                        target,
                        view.read_state()
                            .snapshot()
                            .edge_attributes
                            .get(&id)
                            .cloned()
                            .unwrap_or_default(),
                    )
                }
                None => {
                    let graph = graph.as_ref().ok_or_else(|| {
                        GraphError::InvalidInput("Missing visualization graph source".into())
                    })?;
                    let (source, target) = graph.edge_endpoints(id)?;
                    (source, target, graph.get_edge_attrs(id)?)
                }
            };
            let label = attributes.get("label").and_then(|value| value.get_text());
            edges.push(GraphEdge {
                id: id.to_string(),
                source: source.to_string(),
                target: target.to_string(),
                label,
                weight: None,
                attributes,
            });
        }
        let directed = match frozen {
            Some(view) => view.is_directed(),
            None => graph.as_ref().is_some_and(|graph| graph.is_directed()),
        };
        GraphDataSource::from_entities(nodes, edges, directed).map(|inner| Self { inner })
    }

    /// Compatibility constructor. A failed capture remains inspectable through
    /// validate() and is rejected by rendering and server entry points.
    pub fn from_subgraph_operations<T: SubgraphOperations + ?Sized>(subgraph: &T) -> Self {
        Self::try_from_subgraph_operations(subgraph).unwrap_or_else(|error| Self {
            inner: GraphDataSource::from_error(error),
        })
    }

    /// Checked convenience constructor.
    pub fn try_from_subgraph(subgraph: &Subgraph) -> GraphResult<Self> {
        Self::try_from_subgraph_operations(subgraph)
    }

    /// Compatibility convenience constructor.
    pub fn from_subgraph(subgraph: &Subgraph) -> Self {
        Self::from_subgraph_operations(subgraph)
    }
}

impl DataSource for SubgraphDataSource {
    fn validate(&self) -> GraphResult<()> {
        self.inner.validate()
    }
    fn total_rows(&self) -> usize {
        self.inner.total_rows()
    }
    fn total_cols(&self) -> usize {
        4
    }
    fn get_window(&self, start: usize, count: usize) -> StreamingDataWindow {
        let begin = start.min(self.inner.nodes().len());
        let end = start.saturating_add(count).min(self.inner.nodes().len());
        let rows = self.inner.nodes()[begin..end]
            .iter()
            .map(|node| {
                vec![
                    node.id
                        .parse::<usize>()
                        .map(|id| AttrValue::Int(id as i64))
                        .unwrap_or_else(|_| AttrValue::Text(node.id.clone())),
                    node.label
                        .clone()
                        .map(AttrValue::Text)
                        .unwrap_or(AttrValue::Null),
                    AttrValue::Text("node".into()),
                    AttrValue::Text(format!("{} attributes", node.attributes.len())),
                ]
            })
            .collect();
        StreamingDataWindow::new(
            self.get_column_names(),
            rows,
            self.get_schema(),
            self.total_rows(),
            start,
        )
    }
    fn get_schema(&self) -> StreamingDataSchema {
        StreamingDataSchema {
            columns: self
                .get_column_names()
                .into_iter()
                .zip(self.get_column_types())
                .map(|(name, data_type)| ColumnSchema { name, data_type })
                .collect(),
            primary_key: Some("id".into()),
            source_type: "subgraph".into(),
        }
    }
    fn supports_streaming(&self) -> bool {
        true
    }
    fn supports_graph_view(&self) -> bool {
        true
    }
    fn get_column_types(&self) -> Vec<DataType> {
        vec![
            DataType::Integer,
            DataType::String,
            DataType::String,
            DataType::String,
        ]
    }
    fn get_column_names(&self) -> Vec<String> {
        ["id", "label", "type", "attributes"]
            .into_iter()
            .map(String::from)
            .collect()
    }
    fn get_source_id(&self) -> String {
        self.inner.get_source_id()
    }
    fn get_version(&self) -> u64 {
        self.inner.get_version()
    }
    fn get_graph_nodes(&self) -> Vec<GraphNode> {
        self.inner.get_graph_nodes()
    }
    fn get_graph_edges(&self) -> Vec<GraphEdge> {
        self.inner.get_graph_edges()
    }
    fn get_graph_metadata(&self) -> GraphMetadata {
        self.inner.get_graph_metadata()
    }
    fn compute_layout(&self, algorithm: LayoutAlgorithm) -> Vec<NodePosition> {
        self.inner.compute_layout(algorithm)
    }
}
