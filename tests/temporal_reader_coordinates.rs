use groggy::{AttrValue, Graph};

fn branched() -> (Graph, u64, u64, u64) {
    let mut graph = Graph::new();
    graph.add_nodes(3).unwrap();
    graph.add_edge(0, 1).unwrap();
    graph
        .set_node_attr(0, "value".into(), AttrValue::Int(1))
        .unwrap();
    let base = graph.current_state_id();
    graph.create_branch("side".into()).unwrap();
    graph
        .set_node_attr(0, "value".into(), AttrValue::Int(2))
        .unwrap();
    let main = graph.current_state_id();
    graph.checkout_branch("side".into()).unwrap();
    graph.add_edge(0, 2).unwrap();
    graph
        .set_node_attr(0, "value".into(), AttrValue::Int(3))
        .unwrap();
    let side = graph.current_state_id();
    graph.checkout_branch("main".into()).unwrap();
    (graph, base, main, side)
}

#[test]
fn explicit_graph_reads_follow_the_requested_state_without_switching_the_owner() {
    let (graph, base, main, side) = branched();
    assert_eq!(graph.neighbors_at_commit(&[0], side).unwrap()[&0], [1, 2]);
    assert_eq!(graph.neighbors_at_commit(&[0], main).unwrap()[&0], [1]);
    assert_eq!(graph.neighbors_in_window(0, base, side).unwrap(), [1, 2]);
    let values: Vec<_> = graph
        .node_attr_history(0, &"value".into(), base, side)
        .unwrap()
        .into_iter()
        .map(|(_, value)| value)
        .collect();
    assert_eq!(values, [Some(AttrValue::Int(1)), Some(AttrValue::Int(3))]);
    assert_eq!(graph.current_state_id(), main);
    assert_eq!(
        graph.get_node_attr(0, &"value".into()).unwrap(),
        Some(AttrValue::Int(2))
    );
}

#[test]
fn graph_range_reads_validate_both_coordinates_on_the_end_lineage() {
    let (graph, base, main, side) = branched();
    for (start, end) in [(main, side), (side, main), (base, 999999)] {
        assert!(graph.neighbors_in_window(0, start, end).is_err());
        assert!(graph
            .node_attr_history(0, &"value".into(), start, end)
            .is_err());
    }
    assert!(graph.neighbors_at_commit(&[0], 999999).is_err());
    assert!(graph.neighbors_at_commit(&[0], 0).unwrap()[&0].is_empty());
    assert!(graph.neighbors_in_window(0, 0, 0).unwrap().is_empty());
    assert!(graph
        .node_attr_history(0, &"value".into(), 0, 0)
        .unwrap()
        .is_empty());
}

#[test]
fn timestamp_range_checked_api_preserves_raw_compatibility_and_empty_root() {
    let (graph, _, main, side) = branched();
    let index = graph.build_temporal_index().unwrap();
    assert!(index.try_commits_in_time_range(10, 1).is_err());
    assert!(index.commits_in_time_range(10, 1).is_empty());
    let ids = index.try_commits_in_time_range(0, u64::MAX).unwrap();
    assert!(ids.contains(&main));
    assert!(!ids.contains(&side));
    assert!(Graph::new()
        .build_temporal_index()
        .unwrap()
        .try_commits_in_time_range(0, u64::MAX)
        .unwrap()
        .is_empty());
}
