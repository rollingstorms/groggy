use crate::api::graph::Graph;
use crate::display::render::{ColumnSchema, DataType};
use crate::types::{AttrValue, AttrValueType};
use crate::viz::layouts::{CircularLayout, ForceDirectedLayout, HoneycombLayout, LayoutEngine};
use crate::viz::streaming::data_source::{
    DataSchema, DataSource, DataWindow, DataWindowMetadata, GraphEdge, GraphMetadata, GraphNode,
    HierarchicalDirection, LayoutAlgorithm, NodePosition, Position,
};
use crate::{GraphError, GraphResult};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

static NEXT_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(1);

/// DataSource adapter that exposes a `Graph` through the realtime/streaming pipeline.
/// Clones share one immutable snapshot and stable process-local source identity.
#[derive(Debug, Clone)]
pub struct GraphDataSource {
    snapshot: Arc<GraphSnapshot>,
}

/// Immutable payload and process-local identity shared by every clone.
#[derive(Debug)]
struct GraphSnapshot {
    id: u64,
    is_directed: bool,
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    attribute_types: HashMap<String, String>,
    capture_error: Option<GraphError>,
}

impl GraphDataSource {
    /// Capture checked visualization entities without allocating graph IDs or history.
    /// IDs and typed attributes retain their original identity; all edge endpoints
    /// must belong to the supplied node set. Direction is supplied explicitly.
    pub fn from_entities(
        mut nodes: Vec<GraphNode>,
        mut edges: Vec<GraphEdge>,
        is_directed: bool,
    ) -> GraphResult<Self> {
        let mut node_ids = HashSet::with_capacity(nodes.len());
        for node in &nodes {
            if !node_ids.insert(node.id.as_str()) {
                return Err(GraphError::InvalidInput(format!(
                    "Duplicate visualization node ID {}",
                    node.id
                )));
            }
        }
        let mut edge_ids = HashSet::with_capacity(edges.len());
        for edge in &edges {
            if !edge_ids.insert(edge.id.as_str()) {
                return Err(GraphError::InvalidInput(format!(
                    "Duplicate visualization edge ID {}",
                    edge.id
                )));
            }
            if !node_ids.contains(edge.source.as_str()) || !node_ids.contains(edge.target.as_str())
            {
                return Err(GraphError::InvalidInput(format!(
                    "Visualization edge {} has an endpoint outside the node table",
                    edge.id
                )));
            }
        }
        let mut attribute_types = HashMap::new();
        for node in &mut nodes {
            for (key, value) in &node.attributes {
                record_attribute_type(&mut attribute_types, "node", key, value);
            }
            if node.label.is_none() {
                node.label = Some(
                    node.attributes
                        .get("name")
                        .and_then(attr_to_string)
                        .unwrap_or_else(|| format!("Node {}", node.id)),
                );
            }
            if node.position.is_none() {
                node.position = extract_position(&node.attributes);
            }
        }
        for edge in &mut edges {
            for (key, value) in &edge.attributes {
                record_attribute_type(&mut attribute_types, "edge", key, value);
            }
            if edge.weight.is_none() {
                edge.weight = extract_weight(&edge.attributes);
            }
        }
        Ok(Self::capture(nodes, edges, is_directed, attribute_types))
    }

    /// Capture exactly selected frozen rows and edge instances. No writable graph
    /// or unrelated parent rows are retained; typed values use from_entities policy.
    pub fn from_view(view: &crate::GraphView) -> GraphResult<Self> {
        Self::from_view_rows(view, true)
    }

    /// Capture only selected node rows, preserving IDs/properties/direction without
    /// inducing edges. This is the graph node-accessor visualization contract.
    pub fn from_node_view(view: &crate::GraphView) -> GraphResult<Self> {
        Self::from_view_rows(view, false)
    }

    fn from_view_rows(view: &crate::GraphView, include_edges: bool) -> GraphResult<Self> {
        let snapshot = view.read_state().snapshot();
        let nodes = view
            .node_ids()
            .into_iter()
            .map(|id| GraphNode {
                id: id.to_string(),
                label: None,
                position: None,
                attributes: snapshot
                    .node_attributes
                    .get(&id)
                    .cloned()
                    .unwrap_or_default(),
            })
            .collect();
        let edges = if include_edges {
            view.edge_ids()
                .into_iter()
                .map(|id| {
                    let (source, target) = view.edge_endpoints(id)?;
                    Ok(GraphEdge {
                        id: id.to_string(),
                        source: source.to_string(),
                        target: target.to_string(),
                        label: None,
                        weight: None,
                        attributes: snapshot
                            .edge_attributes
                            .get(&id)
                            .cloned()
                            .unwrap_or_default(),
                    })
                })
                .collect::<GraphResult<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Self::from_entities(nodes, edges, view.is_directed())
    }

    /// Capture checked current rows, reporting corrupt or inactive references.
    pub fn try_new(graph: &Graph) -> GraphResult<Self> {
        Self::try_new_with_label(graph, "name")
    }

    /// Capture current rows with an explicit preferred node label property.
    pub fn try_new_with_label(graph: &Graph, node_label_attr: &str) -> GraphResult<Self> {
        let nodes = graph
            .node_ids()
            .into_iter()
            .map(|id| {
                let attributes = graph.get_node_attrs(id)?;
                let label = attributes
                    .get(node_label_attr)
                    .and_then(attr_to_string)
                    .unwrap_or_else(|| format!("Node {id}"));
                Ok(GraphNode {
                    id: id.to_string(),
                    label: Some(label),
                    position: None,
                    attributes,
                })
            })
            .collect::<GraphResult<Vec<_>>>()?;
        let edges = graph
            .edge_ids()
            .into_iter()
            .map(|id| {
                let (source, target) = graph.edge_endpoints(id)?;
                Ok(GraphEdge {
                    id: id.to_string(),
                    source: source.to_string(),
                    target: target.to_string(),
                    label: None,
                    weight: None,
                    attributes: graph.get_edge_attrs(id)?,
                })
            })
            .collect::<GraphResult<Vec<_>>>()?;
        Self::from_entities(nodes, edges, graph.is_directed())
    }

    /// Compatibility constructor. Capture failures are retained and rejected by
    /// validate(), VizModule rendering and realtime/server entry points.
    pub fn new(graph: &Graph) -> Self {
        Self::new_with_label(graph, "name")
    }

    /// Compatibility constructor with the same checked capture as try_new_with_label.
    pub fn new_with_label(graph: &Graph, node_label_attr: &str) -> Self {
        Self::try_new_with_label(graph, node_label_attr).unwrap_or_else(Self::from_error)
    }

    pub(crate) fn from_error(error: GraphError) -> Self {
        Self {
            snapshot: Arc::new(GraphSnapshot {
                id: NEXT_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed),
                nodes: Vec::new(),
                edges: Vec::new(),
                is_directed: false,
                attribute_types: HashMap::new(),
                capture_error: Some(error),
            }),
        }
    }

    pub(crate) fn nodes(&self) -> &[GraphNode] {
        &self.snapshot.nodes
    }

    fn capture(
        nodes: Vec<GraphNode>,
        edges: Vec<GraphEdge>,
        is_directed: bool,
        attribute_types: HashMap<String, String>,
    ) -> Self {
        Self {
            snapshot: Arc::new(GraphSnapshot {
                id: NEXT_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed),
                nodes,
                edges,
                is_directed,
                attribute_types,
                capture_error: None,
            }),
        }
    }

    fn graph_nodes(&self) -> Vec<crate::viz::streaming::data_source::GraphNode> {
        self.snapshot.nodes.clone()
    }

    fn graph_edges(&self) -> Vec<crate::viz::streaming::data_source::GraphEdge> {
        self.snapshot.edges.clone()
    }
}

impl DataSource for GraphDataSource {
    fn validate(&self) -> GraphResult<()> {
        self.snapshot.capture_error.clone().map_or(Ok(()), Err)
    }

    fn total_rows(&self) -> usize {
        self.snapshot.nodes.len()
    }

    fn total_cols(&self) -> usize {
        4 // id, label, x, y
    }

    fn get_window(&self, start: usize, count: usize) -> DataWindow {
        let begin = start.min(self.snapshot.nodes.len());
        let end = start.saturating_add(count).min(self.snapshot.nodes.len());
        let headers = vec![
            "id".to_string(),
            "label".to_string(),
            "x".to_string(),
            "y".to_string(),
        ];

        let rows = self.snapshot.nodes[begin..end]
            .iter()
            .map(|node| {
                let (x, y) = node
                    .position
                    .as_ref()
                    .map(|pos| (AttrValue::Float64(pos.x), AttrValue::Float64(pos.y)))
                    .unwrap_or((AttrValue::Null, AttrValue::Null));

                vec![
                    AttrValue::Text(node.id.clone()),
                    AttrValue::Text(node.label.clone().unwrap_or_default()),
                    x,
                    y,
                ]
            })
            .collect::<Vec<_>>();

        DataWindow {
            headers,
            rows,
            schema: self.get_schema(),
            total_rows: self.snapshot.nodes.len(),
            start_offset: start,
            metadata: DataWindowMetadata {
                created_at: std::time::SystemTime::now(),
                is_cached: false,
                load_time_ms: 0,
                extra: HashMap::new(),
            },
        }
    }

    fn get_schema(&self) -> DataSchema {
        DataSchema {
            columns: vec![
                ColumnSchema {
                    name: "id".to_string(),
                    data_type: DataType::String,
                },
                ColumnSchema {
                    name: "label".to_string(),
                    data_type: DataType::String,
                },
                ColumnSchema {
                    name: "x".to_string(),
                    data_type: DataType::Float,
                },
                ColumnSchema {
                    name: "y".to_string(),
                    data_type: DataType::Float,
                },
            ],
            primary_key: Some("id".to_string()),
            source_type: "graph".to_string(),
        }
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    fn get_column_types(&self) -> Vec<DataType> {
        vec![
            DataType::String,
            DataType::String,
            DataType::Float,
            DataType::Float,
        ]
    }

    fn get_column_names(&self) -> Vec<String> {
        vec![
            "id".to_string(),
            "label".to_string(),
            "x".to_string(),
            "y".to_string(),
        ]
    }

    fn get_source_id(&self) -> String {
        format!("graph-snapshot-{}", self.snapshot.id)
    }

    fn get_version(&self) -> u64 {
        1
    }

    fn supports_graph_view(&self) -> bool {
        true
    }

    fn get_graph_nodes(&self) -> Vec<GraphNode> {
        self.graph_nodes()
    }

    fn get_graph_edges(&self) -> Vec<GraphEdge> {
        self.graph_edges()
    }

    fn get_graph_metadata(&self) -> GraphMetadata {
        GraphMetadata {
            node_count: self.snapshot.nodes.len(),
            edge_count: self.snapshot.edges.len(),
            is_directed: self.snapshot.is_directed,
            has_weights: self.snapshot.edges.iter().any(|edge| edge.weight.is_some()),
            attribute_types: self.snapshot.attribute_types.clone(),
        }
    }

    fn compute_layout(&self, algorithm: LayoutAlgorithm) -> Vec<NodePosition> {
        let nodes = self.snapshot.nodes.as_slice();
        let edges = self.snapshot.edges.as_slice();

        match algorithm {
            LayoutAlgorithm::ForceDirected {
                charge,
                distance,
                iterations,
            } => {
                let layout = ForceDirectedLayout::default()
                    .with_charge(charge)
                    .with_distance(distance)
                    .with_iterations(iterations);

                layout
                    .compute_layout(nodes, edges)
                    .map(|positions| {
                        positions
                            .into_iter()
                            .map(|(node_id, position)| NodePosition { node_id, position })
                            .collect()
                    })
                    .unwrap_or_else(|_| fallback_positions(nodes))
            }
            LayoutAlgorithm::Circular {
                radius,
                start_angle,
            } => {
                let layout = CircularLayout { radius };
                let (sin, cos) = start_angle.sin_cos();
                layout
                    .compute_layout(nodes, edges)
                    .map(|positions| {
                        positions
                            .into_iter()
                            .map(|(node_id, position)| NodePosition {
                                node_id,
                                position: Position {
                                    x: position.x * cos - position.y * sin,
                                    y: position.x * sin + position.y * cos,
                                },
                            })
                            .collect()
                    })
                    .unwrap_or_else(|_| fallback_positions(nodes))
            }
            LayoutAlgorithm::Honeycomb {
                cell_size,
                energy_optimization,
                iterations,
            } => {
                let layout = HoneycombLayout {
                    cell_size,
                    energy_optimization,
                    iterations,
                    ..Default::default()
                };

                layout
                    .compute_layout(nodes, edges)
                    .map(|positions| {
                        positions
                            .into_iter()
                            .map(|(node_id, position)| NodePosition { node_id, position })
                            .collect()
                    })
                    .unwrap_or_else(|_| fallback_positions(nodes))
            }
            LayoutAlgorithm::Grid { columns, cell_size } => grid_layout(nodes, columns, cell_size),
            LayoutAlgorithm::Hierarchical {
                direction,
                layer_spacing,
                node_spacing,
            } => hierarchical_layout(nodes, direction, layer_spacing, node_spacing),
        }
    }
}

fn record_attribute_type(
    targets: &mut HashMap<String, String>,
    kind: &str,
    key: &str,
    value: &AttrValue,
) {
    let dtype: AttrValueType = value.dtype();
    targets
        .entry(format!("{}.{}", kind, key))
        .or_insert_with(|| format!("{:?}", dtype));
}

fn attr_to_string(value: &AttrValue) -> Option<String> {
    match value {
        AttrValue::Text(text) => Some(text.clone()),
        AttrValue::CompactText(text) => Some(text.as_str().to_string()),
        AttrValue::Int(i) => Some(i.to_string()),
        AttrValue::SmallInt(i) => Some(i.to_string()),
        AttrValue::Float(f) => Some(f.to_string()),
        AttrValue::Float64(f) => Some(f.to_string()),
        AttrValue::Bool(b) => Some(b.to_string()),
        AttrValue::Json(json) => Some(json.clone()),
        _ => None,
    }
}

fn extract_position(attributes: &HashMap<String, AttrValue>) -> Option<Position> {
    let x = attributes
        .get("x")
        .and_then(attr_to_f64)
        .or_else(|| attributes.get("pos_x").and_then(attr_to_f64));
    let y = attributes
        .get("y")
        .and_then(attr_to_f64)
        .or_else(|| attributes.get("pos_y").and_then(attr_to_f64));

    match (x, y) {
        (Some(x), Some(y)) => Some(Position { x, y }),
        _ => attributes.get("position").and_then(|attr| match attr {
            AttrValue::Float64Vec(values) if values.len() >= 2 => Some(Position {
                x: values[0],
                y: values[1],
            }),
            AttrValue::FloatVec(values) if values.len() >= 2 => Some(Position {
                x: values[0] as f64,
                y: values[1] as f64,
            }),
            AttrValue::IntVec(values) if values.len() >= 2 => Some(Position {
                x: values[0] as f64,
                y: values[1] as f64,
            }),
            _ => None,
        }),
    }
}

fn extract_weight(attributes: &HashMap<String, AttrValue>) -> Option<f64> {
    attributes
        .get("weight")
        .and_then(attr_to_f64)
        .or_else(|| attributes.get("value").and_then(attr_to_f64))
}

fn attr_to_f64(value: &AttrValue) -> Option<f64> {
    match value {
        AttrValue::Float(v) => Some(*v as f64),
        AttrValue::Float64(v) => Some(*v),
        AttrValue::Int(v) => Some(*v as f64),
        AttrValue::SmallInt(v) => Some(*v as f64),
        _ => None,
    }
}

fn fallback_positions(nodes: &[GraphNode]) -> Vec<NodePosition> {
    nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let angle = i as f64 * 2.0 * std::f64::consts::PI / nodes.len().max(1) as f64;
            let radius = 200.0;
            NodePosition {
                node_id: node.id.clone(),
                position: Position {
                    x: radius * angle.cos(),
                    y: radius * angle.sin(),
                },
            }
        })
        .collect()
}

fn grid_layout(nodes: &[GraphNode], columns: usize, cell_size: f64) -> Vec<NodePosition> {
    if columns == 0 {
        return fallback_positions(nodes);
    }

    nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let col = index % columns;
            let row = index / columns;
            NodePosition {
                node_id: node.id.clone(),
                position: Position {
                    x: col as f64 * cell_size,
                    y: row as f64 * cell_size,
                },
            }
        })
        .collect()
}

fn hierarchical_layout(
    nodes: &[GraphNode],
    direction: HierarchicalDirection,
    layer_spacing: f64,
    node_spacing: f64,
) -> Vec<NodePosition> {
    nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let idx = index as f64;
            let (x, y) = match direction {
                HierarchicalDirection::TopDown => (0.0, idx * layer_spacing),
                HierarchicalDirection::BottomUp => (0.0, -idx * layer_spacing),
                HierarchicalDirection::LeftRight => (idx * layer_spacing, 0.0),
                HierarchicalDirection::RightLeft => (-idx * layer_spacing, 0.0),
            };
            NodePosition {
                node_id: node.id.clone(),
                position: Position {
                    x: x + idx * node_spacing * 0.5,
                    y,
                },
            }
        })
        .collect()
}

// -- Utility trait implementations --------------------------------------------------------------

impl GraphDataSource {
    /// Convenience method for tests and tooling to access node data by ID.
    pub fn node(&self, id: &str) -> Option<&GraphNode> {
        self.snapshot.nodes.iter().find(|node| node.id == id)
    }

    /// Convenience method to access edge data by ID.
    pub fn edge(&self, id: &str) -> Option<&GraphEdge> {
        self.snapshot.edges.iter().find(|edge| edge.id == id)
    }
}

#[cfg(test)]
mod float_width_tests {
    use super::*;
    #[test]
    fn graph_positions_and_weights_accept_wide_properties() {
        let x = 1.0 + 2f64.powi(-40);
        let mut attributes =
            HashMap::from([("position".into(), AttrValue::Float64Vec(vec![x, 1e300]))]);
        let position = extract_position(&attributes).unwrap();
        assert_eq!(position.x, x);
        assert_eq!(position.y, 1e300);
        attributes.insert("weight".into(), AttrValue::Float64(x));
        assert_eq!(extract_weight(&attributes), Some(x));
    }
}

#[cfg(test)]
mod snapshot_sharing_tests {
    use super::*;

    #[test]
    fn clones_share_the_entire_immutable_payload_and_final_clone_owns_it() {
        let source = GraphDataSource::from_entities(vec![], vec![], false).unwrap();
        let clone = source.clone();
        assert!(Arc::ptr_eq(&source.snapshot, &clone.snapshot));
        assert_eq!(Arc::strong_count(&source.snapshot), 2);
        let key = source.get_source_id();
        drop(source);
        assert_eq!(Arc::strong_count(&clone.snapshot), 1);
        assert_eq!(clone.get_source_id(), key);
        assert_eq!(clone.total_rows(), 0);
    }
}

#[cfg(test)]
mod checked_capture_tests {
    use super::*;

    #[test]
    fn corrupt_current_rows_reject_without_returning_partial_visualization() {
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
            assert!(GraphDataSource::try_new(&graph).is_err());
            assert!(GraphDataSource::try_new_with_label(&graph, "label").is_err());
            let legacy = GraphDataSource::new(&graph);
            assert!(legacy.validate().is_err());
            assert!(legacy.clone().validate().is_err());
            assert!(legacy.get_graph_nodes().is_empty());
            assert!(legacy.get_graph_edges().is_empty());
            assert!(graph
                .viz()
                .render(
                    crate::viz::VizBackend::Local,
                    crate::viz::RenderOptions::default()
                )
                .is_err());
        }
    }
}
