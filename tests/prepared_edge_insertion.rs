//! Prepared and ordinary edge insertion retain validation and publication semantics.
use groggy::{AttrValue, BatchNodeRef, Graph, GraphBatch};
use std::collections::HashMap;

#[test]
fn prepared_edges_resolve_new_nodes_and_keep_parallel_self_and_retained_states() {
    for directed in [false, true] {
        let mut graph = if directed {
            Graph::new_directed()
        } else {
            Graph::new()
        };
        graph
            .writer("test")
            .apply_batch(
                GraphBatch {
                    add_nodes: 1,
                    effective_at: Some(0),
                    ..Default::default()
                },
                "prepared creation",
            )
            .unwrap();
        let before = graph.read_view().unwrap();
        let previous = graph.current_state_id();
        let result = graph
            .writer("test")
            .apply_batch(
                GraphBatch {
                    add_nodes: 1,
                    add_edges: vec![
                        (BatchNodeRef::Existing(0), BatchNodeRef::Added(0)),
                        (BatchNodeRef::Existing(0), BatchNodeRef::Added(0)),
                        (BatchNodeRef::Added(0), BatchNodeRef::Added(0)),
                    ],
                    edge_attrs: HashMap::from([(
                        "weight".into(),
                        vec![
                            (groggy::BatchEdgeRef::Added(0), AttrValue::Int(7)),
                            (
                                groggy::BatchEdgeRef::Added(1),
                                AttrValue::Float64(1.0000000000000002),
                            ),
                        ],
                    )]),
                    effective_at: Some(10),
                    ..Default::default()
                },
                "prepared creation",
            )
            .unwrap();
        assert_eq!(result.state_id, previous + 1);
        assert_eq!(result.added_nodes, vec![1]);
        assert_eq!(result.added_edges, vec![0, 1, 2]);
        assert_eq!(graph.edge_endpoints(0).unwrap(), (0, 1));
        assert_eq!(graph.edge_endpoints(1).unwrap(), (0, 1));
        assert_eq!(graph.edge_endpoints(2).unwrap(), (1, 1));
        assert_eq!(before.node_count(), 1);
        assert_eq!(before.edge_count(), 0);
        assert_eq!(
            graph.get_edge_attr(1, &"weight".into()).unwrap(),
            Some(AttrValue::Float64(1.0000000000000002))
        );
        let restored = graph.prepare_archive().unwrap().restore().unwrap();
        assert_eq!(restored.edge_count(), 3);
        assert!(!restored
            .snapshot_at_commit(previous)
            .unwrap()
            .edge_exists(0));
        assert!(restored.check_integrity().is_ok());
    }
}

#[test]
fn rejected_prepared_and_manual_endpoints_allocate_nothing_and_retain_pending_work() {
    for manual in [false, true] {
        let mut graph = if manual {
            Graph::new_manual()
        } else {
            Graph::new()
        };
        graph.add_nodes(2).unwrap();
        graph
            .set_node_attr(0, "pending".into(), AttrValue::Int(42))
            .unwrap();
        let previous = graph.current_state_id();
        let allocated = graph.pool().statistics();
        let bad = GraphBatch {
            add_nodes: 1,
            add_edges: vec![
                (BatchNodeRef::Existing(0), BatchNodeRef::Added(0)),
                (BatchNodeRef::Existing(999), BatchNodeRef::Added(0)),
            ],
            ..Default::default()
        };
        assert!(graph.writer("test").apply_batch(bad, "rejected").is_err());
        assert!(graph.add_edges(&[(0, 1), (1, 999)]).is_err());
        assert_eq!(graph.current_state_id(), previous);
        assert_eq!(graph.pool().statistics().node_count, allocated.node_count);
        assert_eq!(graph.pool().statistics().edge_count, allocated.edge_count);
        assert_eq!(
            graph.get_node_attr(0, &"pending".into()).unwrap(),
            Some(AttrValue::Int(42))
        );
        assert_eq!(graph.has_uncommitted_changes(), manual);
        assert_eq!(graph.add_edges(&[(0, 1), (1, 1)]).unwrap(), vec![0, 1]);
        assert_eq!(
            graph.current_state_id(),
            previous + if manual { 0 } else { 1 }
        );
    }
}
