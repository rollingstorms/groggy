use groggy::{
    query::{PathFindingOptions, PathNodeOutput},
    AttrValue, Graph,
};

#[test]
fn path_outputs_preserve_weighted_route_order_exact_edges_and_owned_rows() {
    for directed in [false, true] {
        let mut graph = if directed {
            Graph::new_directed_manual()
        } else {
            Graph::new_manual()
        };
        graph.add_nodes(5).unwrap();
        let edges = [
            (0, 3, Some(2.)),
            (3, 1, Some(5.)),
            (1, 2, None),
            (0, 3, Some(9.)),
            (0, 2, Some(20.)),
        ];
        let ids: Vec<_> = edges
            .iter()
            .map(|&(u, v, w)| {
                let edge = graph.add_edge(u, v).unwrap();
                if let Some(w) = w {
                    graph
                        .set_edge_attr(edge, "w".into(), AttrValue::Float64(w))
                        .unwrap();
                }
                edge
            })
            .collect();
        let options = PathFindingOptions {
            weight_attribute: Some("w".into()),
            ..Default::default()
        };
        let head = graph.current_state_id();
        let order = graph
            .shortest_path_with_node_values(0, 2, options.clone(), PathNodeOutput::Order)
            .unwrap()
            .unwrap();
        assert_eq!(order.path.nodes, vec![0, 3, 1, 2]);
        assert_eq!(order.path.edges, ids[..3]);
        assert_eq!(
            order.values,
            vec![
                (0, AttrValue::Int(0)),
                (3, AttrValue::Int(1)),
                (1, AttrValue::Int(2)),
                (2, AttrValue::Int(3))
            ]
        );
        let cumulative = graph
            .shortest_path_with_node_values(0, 2, options.clone(), PathNodeOutput::CumulativeWeight)
            .unwrap()
            .unwrap();
        assert_eq!(cumulative.path.total_weight, 8.);
        assert_eq!(
            cumulative.values,
            vec![
                (0, AttrValue::Float64(0.)),
                (3, AttrValue::Float64(2.)),
                (1, AttrValue::Float64(7.)),
                (2, AttrValue::Float64(8.))
            ]
        );
        assert_eq!(graph.current_state_id(), head);
        graph
            .set_edge_attr(ids[0], "w".into(), AttrValue::Float64(99.))
            .unwrap();
        assert_eq!(cumulative.values[1].1, AttrValue::Float64(2.));
        let bounded = graph
            .shortest_path_with_node_values(0, 2, options, PathNodeOutput::CumulativeWeight)
            .unwrap()
            .unwrap();
        assert_eq!(bounded.path.total_weight, 15.);
    }
}

#[test]
fn path_outputs_respect_hop_bounds_and_zero_edge_paths() {
    let mut graph = Graph::new_directed_manual();
    graph.add_nodes(4).unwrap();
    for (u, v, w) in [(0, 1, 1.), (1, 2, 1.), (0, 2, 9.)] {
        let edge = graph.add_edge(u, v).unwrap();
        graph
            .set_edge_attr(edge, "w".into(), AttrValue::Float64(w))
            .unwrap();
    }
    let options = PathFindingOptions {
        weight_attribute: Some("w".into()),
        max_path_length: Some(1),
        ..Default::default()
    };
    let values = graph
        .shortest_path_with_node_values(0, 2, options, PathNodeOutput::CumulativeWeight)
        .unwrap()
        .unwrap();
    assert_eq!(
        values.values,
        vec![(0, AttrValue::Float64(0.)), (2, AttrValue::Float64(9.))]
    );
    for output in [PathNodeOutput::Order, PathNodeOutput::CumulativeWeight] {
        let values = graph
            .shortest_path_with_node_values(0, 0, Default::default(), output)
            .unwrap()
            .unwrap();
        assert_eq!(values.values.len(), 1);
        assert_eq!(values.path.total_weight, 0.);
        assert!(graph
            .shortest_path_with_node_values(0, 3, Default::default(), output)
            .unwrap()
            .is_none());
    }
    let values = graph
        .shortest_path_with_node_values(0, 2, Default::default(), PathNodeOutput::CumulativeWeight)
        .unwrap()
        .unwrap();
    assert_eq!(
        values.values,
        vec![(0, AttrValue::Float64(0.)), (2, AttrValue::Float64(1.))]
    );
}

#[test]
fn path_outputs_reject_invalid_weights_and_unknown_endpoints_without_publication() {
    let mut graph = Graph::new_manual();
    graph.add_nodes(3).unwrap();
    let edge = graph.add_edge(1, 2).unwrap();
    graph
        .set_edge_attr(edge, "w".into(), AttrValue::Float64(-1.))
        .unwrap();
    let head = graph.current_state_id();
    for output in [PathNodeOutput::Order, PathNodeOutput::CumulativeWeight] {
        let options = PathFindingOptions {
            weight_attribute: Some("w".into()),
            ..Default::default()
        };
        assert!(graph
            .shortest_path_with_node_values(0, 0, options, output)
            .is_err());
        assert!(graph
            .shortest_path_with_node_values(0, 99, Default::default(), output)
            .is_err());
    }
    assert_eq!(graph.current_state_id(), head);
}
