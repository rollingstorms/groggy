//! Qualified source retention and episode content accept as one operation.
use groggy::{AttrValue as V, ExternalEntityRef as E, Graph};
use std::collections::HashMap;

#[test]
fn evidence_source_and_initial_properties_publish_or_stage_together() {
    for manual in [false, true] {
        let mut source = Graph::new();
        source.add_nodes(2).unwrap();
        source.add_edge(0, 1).unwrap();
        let identity = source.fact_identity(E::Edge(0)).unwrap();
        let view = source.read_view().unwrap();
        let mut graph = if manual {
            Graph::new_manual()
        } else {
            Graph::new()
        };
        let old = graph.read_view().unwrap();
        let before = graph.current_state_id();
        let attrs = HashMap::from([("content".into(), V::Bytes(vec![0, 255, 1]))]);
        let node = graph.create_evidence(&view, attrs, before, None).unwrap();
        assert_eq!(node, 0);
        assert_eq!(graph.current_state_id(), before + u64::from(!manual));
        assert_eq!(graph.has_uncommitted_changes(), manual);
        assert_eq!(graph.pool().subgraph_count(), 1);
        assert_eq!(old.node_count(), 0);
        let index = graph.build_group_index().unwrap();
        let rows = index.fact_node_references(identity, false).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1.entity_id, node);
        assert_eq!(
            index
                .group_view(rows[0].0)
                .unwrap()
                .fact_identity(E::Edge(0))
                .unwrap(),
            identity
        );
        if manual {
            graph.commit("evidence".into(), "test".into()).unwrap();
        }
        let restored = graph.prepare_archive().unwrap().restore().unwrap();
        assert_eq!(
            restored
                .build_group_index()
                .unwrap()
                .fact_node_references(identity, false)
                .unwrap(),
            rows
        );
        assert_eq!(
            restored.get_node_attr(node, &"content".into()).unwrap(),
            Some(V::Bytes(vec![0, 255, 1]))
        );
    }
}

#[test]
fn evidence_rejection_preserves_ids_groups_and_head() {
    let mut source = Graph::new();
    source.add_node().unwrap();
    let view = source.read_view().unwrap();
    for manual in [false, true] {
        let mut graph = if manual {
            Graph::new_manual()
        } else {
            Graph::new()
        };
        for attrs in [
            HashMap::from([("entity_type".into(), V::Text("base".into()))]),
            HashMap::from([("contains_subgraph".into(), V::SubgraphRef(99))]),
            HashMap::from([("external_id".into(), V::Text("hidden".into()))]),
            HashMap::from([("other".into(), V::SubgraphRef(99))]),
        ] {
            assert!(graph.create_evidence(&view, attrs, 0, None).is_err());
            assert_eq!(graph.node_count(), 0);
            assert_eq!(graph.pool().subgraph_count(), 0);
            assert_eq!(graph.current_state_id(), 0);
            assert!(!graph.has_uncommitted_changes());
        }
        assert!(graph
            .create_evidence(&view, HashMap::new(), 99, None)
            .is_err());
        assert_eq!(graph.pool().subgraph_count(), 0);
        assert_eq!(
            graph
                .create_evidence(&view, HashMap::new(), 0, None)
                .unwrap(),
            0
        );
    }
}
