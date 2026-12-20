//! Meta identity, retained source and initial content share one prepared mutation.
use groggy::{AttrValue as V, DurableGraph, Graph, GraphConfig};
use std::collections::HashMap;

fn attrs() -> HashMap<String, V> {
    HashMap::from([
        (
            "labels".into(),
            V::TextVec(vec!["Z".into(), "Episode".into()]),
        ),
        ("content".into(), V::Text("retained café 雪\n".repeat(500))),
        ("raw".into(), V::Bytes(vec![0, 255, 1])),
        ("optional".into(), V::Null),
    ])
}

#[test]
fn meta_initial_properties_publish_or_stage_together_and_archive_exactly() {
    for manual in [false, true] {
        let source = Graph::new();
        let mut graph = if manual {
            Graph::new_manual()
        } else {
            Graph::new()
        };
        let group = graph
            .retain_group(&source.read_view().unwrap(), "evidence".into())
            .unwrap();
        let before = graph.current_state_id();
        let old = graph.read_view().unwrap();
        let node = graph
            .create_meta_node_with_attrs(group, attrs(), None)
            .unwrap();
        assert_eq!(node, 0);
        assert_eq!(graph.current_state_id(), before + u64::from(!manual));
        assert_eq!(graph.has_uncommitted_changes(), manual);
        assert_eq!(old.node_count(), 0);
        assert_eq!(graph.node_labels(node).unwrap(), vec!["Episode", "Z"]);
        for (name, value) in attrs() {
            if name != "labels" {
                assert_eq!(graph.get_node_attr(node, &name).unwrap(), Some(value));
            }
        }
        assert_eq!(
            graph.get_node_attr(node, &"entity_type".into()).unwrap(),
            Some(V::Text("meta".into()))
        );
        assert_eq!(
            graph
                .get_node_attr(node, &"contains_subgraph".into())
                .unwrap(),
            Some(V::SubgraphRef(group))
        );
        if manual {
            graph.commit("episode".into(), "test".into()).unwrap();
        }
        let restored = graph.prepare_archive().unwrap().restore().unwrap();
        assert_eq!(
            restored.get_node_attr(node, &"content".into()).unwrap(),
            graph.get_node_attr(node, &"content".into()).unwrap()
        );
        restored.check_integrity().unwrap();
    }
}

#[test]
fn rejected_meta_properties_leave_ids_and_pending_state_unchanged() {
    for manual in [false, true] {
        let mut graph = if manual {
            Graph::new_manual()
        } else {
            Graph::new()
        };
        let group = graph
            .retain_group(&Graph::new().read_view().unwrap(), "evidence".into())
            .unwrap();
        for bad in [
            HashMap::from([("entity_type".into(), V::Text("base".into()))]),
            HashMap::from([("external_id".into(), V::Text("bypass".into()))]),
            HashMap::from([("contains_subgraph".into(), V::SubgraphRef(group))]),
            HashMap::from([("labels".into(), V::Int(1))]),
            HashMap::from([("other_source".into(), V::SubgraphRef(0))]),
        ] {
            let head = graph.current_state_id();
            assert!(graph.create_meta_node_with_attrs(group, bad, None).is_err());
            assert_eq!(graph.current_state_id(), head);
            assert_eq!(graph.node_count(), 0);
            assert!(!graph.has_uncommitted_changes());
        }
        assert_eq!(
            graph
                .create_meta_node_with_attrs(group, attrs(), None)
                .unwrap(),
            0
        );
    }
}

#[test]
fn durable_meta_properties_replay_and_backup_as_one_publication() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("graph");
    let backup = temp.path().join("backup");
    let mut graph = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
    let group = graph
        .retain_group(&Graph::new().read_view().unwrap(), "evidence".into())
        .unwrap();
    let head = graph.graph().unwrap().current_state_id();
    let bytes = std::fs::read(&path).unwrap();
    assert!(graph
        .create_meta_node_with_attrs(group, attrs(), head + 1, Some(20))
        .is_err());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let node = graph
        .create_meta_node_with_attrs(group, attrs(), head, Some(20))
        .unwrap();
    assert_eq!(node, 0);
    assert_eq!(graph.graph().unwrap().current_state_id(), head + 1);
    graph.backup(&backup).unwrap();
    drop(graph);
    for file in [&path, &backup] {
        let graph = DurableGraph::open(file).unwrap();
        let view = graph.read_view().unwrap();
        assert_eq!(
            view.node_attr(node, &"content".into()).unwrap(),
            attrs().remove("content")
        );
        assert_eq!(graph.graph().unwrap().current_state_id(), head + 1);
        graph.graph().unwrap().check_integrity().unwrap();
    }
}
