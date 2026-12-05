//! Ordinary row creation shares preparation while preserving manual working state.
use groggy::{AttrValue as V, Graph};
use std::collections::HashMap;

#[test]
fn compound_rows_keep_pending_properties_order_kinds_and_full_recovery() {
    for manual in [false, true] {
        let mut graph = if manual {
            Graph::new_directed_manual()
        } else {
            Graph::new_directed()
        };
        graph
            .add_nodes_with_attrs(vec![HashMap::from([("score".into(), V::Int(1))])])
            .unwrap();
        if manual {
            graph.commit("base".into(), "test".into()).unwrap();
        }
        let old = graph.read_view().unwrap();
        let head = graph.current_state_id();
        graph.set_node_attr(0, "score".into(), V::Int(99)).unwrap();
        let nodes = graph
            .add_nodes_with_attrs(vec![
                HashMap::from([
                    ("labels".into(), V::TextVec(vec!["Z".into(), "A".into()])),
                    ("value".into(), V::Null),
                ]),
                HashMap::from([("value".into(), V::Float64(1.0000000000000002))]),
            ])
            .unwrap();
        assert_eq!(nodes, vec![1, 2]);
        let edges = graph
            .add_edges_with_attrs(vec![
                (0, 1, HashMap::from([("weight".into(), V::Int(7))])),
                (0, 1, HashMap::from([("weight".into(), V::Int(8))])),
                (
                    2,
                    2,
                    HashMap::from([("relationship_type".into(), V::Text("SELF".into()))]),
                ),
            ])
            .unwrap();
        assert_eq!(edges, vec![0, 1, 2]);
        assert_eq!(graph.node_labels(1).unwrap(), vec!["A", "Z"]);
        assert_eq!(old.node_count(), 1);
        assert_eq!(old.node_attr(0, &"score".into()).unwrap(), Some(V::Int(1)));
        assert_eq!(
            graph.get_node_attr(0, &"score".into()).unwrap(),
            Some(V::Int(99))
        );
        assert_eq!(
            graph.get_node_attr(1, &"value".into()).unwrap(),
            Some(V::Null)
        );
        assert_eq!(
            graph.get_edge_attr(1, &"weight".into()).unwrap(),
            Some(V::Int(8))
        );
        assert_eq!(graph.edge_endpoints(2).unwrap(), (2, 2));
        assert_eq!(graph.has_uncommitted_changes(), manual);
        assert_eq!(graph.current_state_id(), head + if manual { 0 } else { 3 });
        if manual {
            graph
                .commit("all pending work".into(), "test".into())
                .unwrap();
        }
        let state = graph.current_state_id();
        let restored = graph.prepare_archive().unwrap().restore().unwrap();
        assert_eq!(restored.current_state_id(), state);
        assert_eq!(restored.automatic_publication(), !manual);
        assert_eq!(
            restored
                .node_ids()
                .into_iter()
                .collect::<std::collections::HashSet<_>>(),
            graph.node_ids().into_iter().collect()
        );
        assert_eq!(
            restored
                .edge_ids()
                .into_iter()
                .collect::<std::collections::HashSet<_>>(),
            graph.edge_ids().into_iter().collect()
        );
        assert_eq!(
            restored.get_node_attr(2, &"value".into()).unwrap(),
            Some(V::Float64(1.0000000000000002))
        );
        assert_eq!(
            restored
                .snapshot_at_commit(state)
                .unwrap()
                .node_attr(0, &"score".into()),
            Some(V::Int(99))
        );
        assert!(restored.check_integrity().is_ok());
    }
}

#[test]
fn rejected_rows_keep_prior_manual_work_and_do_not_allocate_ids_or_columns() {
    let mut graph = Graph::new_manual();
    graph.add_nodes(2).unwrap();
    graph
        .set_node_attr(0, "pending".into(), V::Int(42))
        .unwrap();
    let state = graph.current_state_id();
    let allocated = graph.pool().statistics();
    for bad in [
        HashMap::from([("payload".into(), V::Json("{".into()))]),
        HashMap::from([("entity_type".into(), V::Text("meta".into()))]),
        HashMap::from([(
            "labels".into(),
            V::TextVec(vec!["same".into(), "same".into()]),
        )]),
    ] {
        assert!(graph
            .add_nodes_with_attrs(vec![HashMap::from([("valid".into(), V::Int(7))]), bad])
            .is_err());
    }
    for bad in [
        (1, 999, HashMap::new()),
        (
            1,
            0,
            HashMap::from([("relationship_type".into(), V::Int(7))]),
        ),
        (
            1,
            0,
            HashMap::from([("external_id".into(), V::Text("reserved".into()))]),
        ),
    ] {
        assert!(graph
            .add_edges_with_attrs(vec![
                (0, 1, HashMap::from([("valid".into(), V::Int(7))])),
                bad
            ])
            .is_err());
    }
    assert_eq!(graph.current_state_id(), state);
    assert_eq!(graph.pool().statistics().node_count, allocated.node_count);
    assert_eq!(graph.pool().statistics().edge_count, allocated.edge_count);
    assert!(graph
        .pool()
        .get_node_attribute_column(&"valid".into())
        .is_none());
    assert!(graph
        .pool()
        .get_edge_attribute_column(&"valid".into())
        .is_none());
    assert_eq!(
        graph.get_node_attr(0, &"pending".into()).unwrap(),
        Some(V::Int(42))
    );
    assert!(graph.has_uncommitted_changes());
    assert_eq!(
        graph.add_nodes_with_attrs(vec![HashMap::new()]).unwrap(),
        vec![2]
    );
    assert_eq!(
        graph
            .add_edges_with_attrs(vec![(0, 2, HashMap::new())])
            .unwrap(),
        vec![0]
    );
    graph
        .commit("retained manual work".into(), "test".into())
        .unwrap();
    assert_eq!(
        graph
            .snapshot_at_commit(graph.current_state_id())
            .unwrap()
            .node_attr(0, &"pending".into()),
        Some(V::Int(42))
    );
}
