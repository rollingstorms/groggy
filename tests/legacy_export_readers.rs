use groggy::{subgraphs::Subgraph, Graph};

#[test]
fn connected_export_rejects_a_stale_selected_edge() {
    let mut graph = Graph::new();
    graph.add_nodes(2).unwrap();
    let edge = graph.add_edge(0, 1).unwrap();
    let owner = graph.into_shared();
    let selection = Subgraph::new(
        owner.clone(),
        [0, 1].into(),
        [edge].into(),
        "selected".into(),
    );
    owner.borrow_mut().remove_edge(edge).unwrap();
    assert!(selection.to_networkx().is_err());
}

use groggy::{
    types::GraphType,
    utils::convert::{
        graph_to_networkx, graph_to_networkx_with_options, NetworkXExportOptions, NetworkXValue,
    },
    AttrValue as V,
};

#[test]
fn live_exports_reject_stale_nodes_and_incomplete_edge_membership() {
    let mut graph = Graph::new();
    graph.add_nodes(3).unwrap();
    let edge = graph.add_edge(0, 1).unwrap();
    let owner = graph.into_shared();
    let invalid = Subgraph::new(
        owner.clone(),
        [0, 2].into(),
        [edge].into(),
        "invalid".into(),
    );
    assert!(invalid.to_networkx().is_err());
    let selected = Subgraph::new(
        owner.clone(),
        [0, 1, 2].into(),
        [edge].into(),
        "live".into(),
    );
    owner.borrow_mut().remove_node(2).unwrap();
    assert!(selected.to_networkx().is_err());
}

#[test]
fn frozen_exports_keep_selected_values_endpoints_and_parallel_instances() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        let mut graph = Graph::new_with_type(kind);
        graph.add_nodes(4).unwrap();
        let first = graph.add_edge(0, 1).unwrap();
        let second = graph.add_edge(0, 1).unwrap();
        graph.add_edge(2, 3).unwrap();
        graph
            .set_node_attr(0, "custom".into(), V::Int(9007199254740993))
            .unwrap();
        graph
            .set_edge_attr(first, "w".into(), V::Float64(1.0000000000000002))
            .unwrap();
        graph.set_edge_attr(second, "w".into(), V::Int(2)).unwrap();
        let source = graph.read_view().unwrap().select_nodes(&[0, 1, 2]).unwrap();
        let owner = graph.into_shared();
        let captured = Subgraph::from_frozen_view(owner.clone(), source, "capture".into());
        owner.borrow_mut().remove_node(1).unwrap();
        owner
            .borrow_mut()
            .set_node_attr(0, "custom".into(), V::Int(3))
            .unwrap();
        let result = captured.to_networkx().unwrap();
        assert_eq!(
            result.nodes.iter().map(|node| node.id).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(result.edges.len(), 2);
        assert!(result.has_parallel_edges());
        assert!(matches!(
            result.nodes[0].attributes["custom"],
            NetworkXValue::Integer(9007199254740993)
        ));
        assert!(
            matches!(result.edges[0].attributes["w"], NetworkXValue::Float(v) if v.to_bits() == 1.0000000000000002f64.to_bits())
        );
        assert!(matches!(
            result.edges[1].attributes["w"],
            NetworkXValue::Integer(2)
        ));
        assert!(matches!(
            result.graph_attrs["subgraph_edge_count"],
            NetworkXValue::Integer(2)
        ));
    }
}

#[test]
fn direction_projection_detects_only_pairs_that_simple_storage_would_collapse() {
    let mut graph = Graph::new_with_type(GraphType::Directed);
    graph.add_nodes(2).unwrap();
    graph.add_edge(0, 1).unwrap();
    graph.add_edge(1, 0).unwrap();
    assert!(!graph_to_networkx(&graph).unwrap().has_parallel_edges());
    let result = graph_to_networkx_with_options(
        &graph,
        &NetworkXExportOptions {
            directed: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(result.has_parallel_edges());
    assert!(!result.directed);
    assert_eq!(result.edges.len(), 2);
    assert!(matches!(
        result.graph_attrs["directed"],
        NetworkXValue::Boolean(false)
    ));
}

#[test]
fn options_preserve_property_names_and_skip_excluded_payloads() {
    let mut graph = Graph::new();
    graph.add_nodes(2).unwrap();
    graph.add_edge(0, 1).unwrap();
    graph.set_node_attr(0, "custom".into(), V::Null).unwrap();
    graph.set_edge_attr(0, "key".into(), V::Int(8)).unwrap();
    let options = NetworkXExportOptions {
        node_attr_prefix: "n_",
        edge_attr_prefix: "e_",
        ..Default::default()
    };
    let result = graph_to_networkx_with_options(&graph, &options).unwrap();
    assert!(matches!(
        result.nodes[0].attributes["n_custom"],
        NetworkXValue::Null
    ));
    assert!(matches!(
        result.edges[0].attributes["e_key"],
        NetworkXValue::Integer(8)
    ));
    let result = graph_to_networkx_with_options(
        &graph,
        &NetworkXExportOptions {
            include_attributes: false,
            ..options
        },
    )
    .unwrap();
    assert!(result.nodes.iter().all(|node| node.attributes.is_empty()));
    assert!(result.edges.iter().all(|edge| edge.attributes.is_empty()));
}

#[test]
fn empty_graphs_and_selected_self_loops_keep_their_counts() {
    for kind in [GraphType::Directed, GraphType::Undirected] {
        let mut graph = Graph::new_with_type(kind);
        let empty = graph_to_networkx(&graph).unwrap();
        assert!(empty.nodes.is_empty() && empty.edges.is_empty());
        assert!(!empty.has_parallel_edges());
        graph.add_node().unwrap();
        graph.add_edge(0, 0).unwrap();
        assert!(!graph_to_networkx(&graph).unwrap().has_parallel_edges());
        graph.add_edge(0, 0).unwrap();
        assert!(graph_to_networkx(&graph).unwrap().has_parallel_edges());
    }
}
