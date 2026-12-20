use groggy::{
    subgraphs::{visualization::SubgraphDataSource, Subgraph},
    viz::{
        realtime::accessor::{DataSourceRealtimeAccessor, RealtimeVizAccessor},
        streaming::{
            data_source::{HierarchicalDirection, LayoutAlgorithm},
            server::StreamingServer,
            types::StreamingConfig,
            DataSource, GraphDataSource,
        },
        ExportFormat, RenderOptions, StaticOptions, VizBackend, VizModule,
    },
    AttrValue as V, Graph,
};
use std::sync::Arc;

fn selected() -> Subgraph {
    let mut graph = Graph::new_directed();
    graph.add_nodes(4).unwrap();
    graph.add_edge(0, 1).unwrap();
    graph.add_edge(0, 1).unwrap();
    graph.add_edge(1, 1).unwrap();
    graph.add_edge(2, 3).unwrap();
    graph
        .set_node_attr(0, "label".into(), V::Text("chosen".into()))
        .unwrap();
    graph
        .set_edge_attr(1, "weight".into(), V::SmallInt(7))
        .unwrap();
    Subgraph::new(
        graph.into_shared(),
        [0, 1, 2].into(),
        [0, 1, 2].into(),
        "chosen".into(),
    )
}

#[test]
fn checked_legacy_capture_preserves_selected_instances_typed_values_and_snapshot_ownership() {
    let subgraph = selected();
    let source = SubgraphDataSource::try_from_subgraph(&subgraph).unwrap();
    let clone = source.clone();
    let identity = source.get_source_id();
    assert_eq!(identity, clone.get_source_id());
    assert!(source.supports_graph_view());
    assert!(source.get_graph_metadata().is_directed);
    assert_eq!(source.get_graph_metadata().edge_count, 3);
    assert_eq!(source.get_graph_edges()[1].weight, Some(7.));
    assert_eq!(source.get_graph_nodes()[0].label.as_deref(), Some("chosen"));
    subgraph.graph().borrow_mut().remove_node(1).unwrap();
    drop(subgraph);
    let moved = std::thread::spawn(move || {
        clone.validate().unwrap();
        assert_eq!(clone.get_graph_edges().len(), 3);
        assert_eq!(clone.get_graph_nodes().len(), 3);
        clone.get_source_id()
    })
    .join()
    .unwrap();
    assert_eq!(identity, moved);
}

#[test]
fn stale_nodes_edges_and_endpoint_incomplete_scopes_reject_whole_capture() {
    let subgraph = selected();
    let owner = subgraph.graph();
    let incomplete = Subgraph::new(owner.clone(), [0, 2].into(), [0].into(), "bad".into());
    assert!(SubgraphDataSource::try_from_subgraph(&incomplete).is_err());
    owner.borrow_mut().remove_edge(0).unwrap();
    assert!(SubgraphDataSource::try_from_subgraph(&subgraph).is_err());
    let nodes_only = Subgraph::new(owner.clone(), [0, 1, 2].into(), [].into(), "nodes".into());
    owner.borrow_mut().remove_node(2).unwrap();
    assert!(SubgraphDataSource::try_from_subgraph(&nodes_only).is_err());
}

#[test]
fn failed_compatibility_capture_rejects_rendering_realtime_and_server_before_side_effects() {
    let subgraph = selected();
    subgraph.graph().borrow_mut().remove_edge(0).unwrap();
    let source = Arc::new(SubgraphDataSource::from_subgraph(&subgraph));
    assert!(source.validate().is_err());
    // Compatibility accessors never expose a partially valid selection.
    assert!(source.get_graph_nodes().is_empty());
    assert!(source.get_graph_edges().is_empty());
    let viz = VizModule::new(source.clone());
    for backend in [
        VizBackend::Local,
        VizBackend::Jupyter,
        VizBackend::File,
        VizBackend::Realtime,
        VizBackend::Streaming,
    ] {
        assert!(viz.render(backend, RenderOptions::default()).is_err());
    }
    assert!(viz.interactive(None).is_err());
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("must-not-exist.html");
    assert!(viz
        .static_viz(StaticOptions {
            filename: destination.to_str().unwrap().into(),
            format: ExportFormat::HTML,
            layout: LayoutAlgorithm::Grid {
                columns: 1,
                cell_size: 10.
            },
            theme: "light".into(),
            dpi: 96,
            width: 600,
            height: 400,
        })
        .is_err());
    assert!(!destination.exists());
    let realtime = DataSourceRealtimeAccessor::new(source.clone());
    assert!(realtime.initial_snapshot().is_err());
    let server = StreamingServer::new(source, StreamingConfig::default());
    assert!(server
        .start_background("127.0.0.1".parse().unwrap(), 0)
        .is_err());
    assert!(subgraph
        .viz()
        .render(VizBackend::Local, RenderOptions::default())
        .is_err());
}

#[test]
fn frozen_legacy_capture_keeps_old_properties_and_endpoints_after_owner_changes() {
    let subgraph = selected();
    let frozen = Subgraph::from_frozen_view(
        subgraph.graph(),
        subgraph.pin_view().unwrap(),
        "frozen".into(),
    );
    subgraph.graph().borrow_mut().remove_node(1).unwrap();
    let source = SubgraphDataSource::try_from_subgraph(&frozen).unwrap();
    assert_eq!(source.get_graph_edges().len(), 3);
    assert_eq!(source.get_graph_edges()[1].weight, Some(7.));
    assert_eq!(source.get_graph_edges()[2].target, "1");
    assert_ne!(
        source.get_source_id(),
        SubgraphDataSource::try_from_subgraph(&frozen)
            .unwrap()
            .get_source_id()
    );
}

#[test]
fn legacy_window_is_aligned_bounded_and_overflow_safe() {
    let source = SubgraphDataSource::try_from_subgraph(&selected()).unwrap();
    assert_eq!(
        source.get_column_names(),
        ["id", "label", "type", "attributes"]
    );
    let window = source.get_window(1, usize::MAX);
    assert_eq!(window.rows.len(), 2);
    assert_eq!(window.rows[0][0], V::Int(1));
    assert_eq!(source.get_window(usize::MAX, usize::MAX).rows.len(), 0);
    assert_eq!(source.get_window(0, 0).rows.len(), 0);
}

fn positions(source: &dyn DataSource, layout: LayoutAlgorithm) -> Vec<(String, f64, f64)> {
    let mut positions: Vec<_> = source
        .compute_layout(layout)
        .into_iter()
        .map(|p| (p.node_id, p.position.x, p.position.y))
        .collect();
    positions.sort_by(|a, b| a.0.cmp(&b.0));
    positions
}

#[test]
fn legacy_layouts_share_native_kernels_instead_of_substituting_circles() {
    let source = SubgraphDataSource::try_from_subgraph(&selected()).unwrap();
    let canonical =
        GraphDataSource::from_entities(source.get_graph_nodes(), source.get_graph_edges(), true)
            .unwrap();
    for layout in [
        LayoutAlgorithm::Grid {
            columns: 2,
            cell_size: 11.,
        },
        LayoutAlgorithm::Hierarchical {
            direction: HierarchicalDirection::LeftRight,
            layer_spacing: 13.,
            node_spacing: 3.,
        },
        LayoutAlgorithm::ForceDirected {
            charge: -30.,
            distance: 15.,
            iterations: 4,
        },
        LayoutAlgorithm::Circular {
            radius: Some(20.),
            start_angle: 0.3,
        },
    ] {
        assert_eq!(
            positions(&source, layout.clone()),
            positions(&canonical, layout)
        );
    }
    // The compatibility kernel handles zero columns without division by zero.
    assert_eq!(
        positions(
            &source,
            LayoutAlgorithm::Grid {
                columns: 0,
                cell_size: 1.
            }
        )
        .len(),
        3
    );
}

#[test]
fn circular_start_angle_is_honored_by_shared_native_layout() {
    let source = SubgraphDataSource::try_from_subgraph(&selected()).unwrap();
    let points = positions(
        &source,
        LayoutAlgorithm::Circular {
            radius: Some(2.),
            start_angle: std::f64::consts::FRAC_PI_2,
        },
    );
    assert!(points[0].1.abs() < 1e-12);
    assert!((points[0].2 - 2.).abs() < 1e-12);
}

#[test]
fn node_only_capture_preserves_original_ids_reserved_properties_and_direction() {
    let mut graph = Graph::new_directed();
    graph.add_nodes(4).unwrap();
    graph.add_edge(1, 3).unwrap();
    graph
        .set_node_attr(1, "node_id".into(), V::Text("user property".into()))
        .unwrap();
    let selected = graph.read_view().unwrap().select_nodes(&[1, 3]).unwrap();
    let source = GraphDataSource::from_node_view(&selected).unwrap();
    assert!(source.get_graph_metadata().is_directed);
    assert!(source.get_graph_edges().is_empty());
    assert_eq!(
        source.node("1").unwrap().attributes["node_id"],
        V::Text("user property".into())
    );
    assert_eq!(
        source
            .get_graph_nodes()
            .iter()
            .map(|n| n.id.as_str())
            .collect::<Vec<_>>(),
        ["1", "3"]
    );
}
