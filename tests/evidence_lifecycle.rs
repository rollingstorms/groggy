//! Evidence correction/withdrawal reuse existing typed, timed publication rules.
use groggy::{AttrValue as V, BatchNodeRef as N, ExternalEntityRef as E, Graph, GraphBatch};
use std::collections::HashMap;

#[test]
fn evidence_revision_and_validity_changes_preserve_original_sources_and_history() {
    let mut source = Graph::new();
    source.add_node().unwrap();
    source.set_node_attr(0, "value".into(), V::Int(1)).unwrap();
    let fact = source.fact_identity(E::Node(0)).unwrap();
    let mut graph = Graph::new();
    let episode = graph
        .create_evidence(
            &source.read_view().unwrap(),
            HashMap::from([
                ("content".into(), V::Text("original".into())),
                ("valid".into(), V::Bool(true)),
            ]),
            0,
            Some(10),
        )
        .unwrap();
    let original = graph.read_view_at(25, None).unwrap();
    let original_version = original
        .build_group_index()
        .unwrap()
        .fact_groups(fact)
        .unwrap()[0];
    source.set_node_attr(0, "value".into(), V::Int(2)).unwrap();
    let revision = graph
        .retain_group(&source.read_view().unwrap(), "evidence".into())
        .unwrap();
    let state = graph.current_state_id();
    let corrected = graph
        .apply_batch(
            GraphBatch {
                node_attrs: HashMap::from([
                    (
                        "contains_subgraph".into(),
                        vec![(N::Existing(episode), V::SubgraphRef(revision))],
                    ),
                    (
                        "content".into(),
                        vec![(N::Existing(episode), V::Text("corrected".into()))],
                    ),
                ]),
                effective_at: Some(20),
                ..Default::default()
            },
            state,
            "correct evidence".into(),
            "test".into(),
        )
        .unwrap()
        .state_id;
    assert_eq!(corrected, state + 1);
    let pin = graph.read_view_at(25, None).unwrap();
    graph
        .apply_batch(
            GraphBatch {
                node_attrs: HashMap::from([(
                    "valid".into(),
                    vec![(N::Existing(episode), V::Bool(false))],
                )]),
                effective_at: Some(30),
                ..Default::default()
            },
            corrected,
            "withdraw evidence".into(),
            "test".into(),
        )
        .unwrap();
    assert_eq!(
        graph.fact_identity(E::Node(episode)).unwrap().entity,
        E::Node(episode)
    );
    assert_eq!(
        original.node_attr(episode, &"content".into()).unwrap(),
        Some(V::Text("original".into()))
    );
    assert_eq!(
        pin.node_attr(episode, &"valid".into()).unwrap(),
        Some(V::Bool(true))
    );
    assert_eq!(
        pin.build_group_index().unwrap().fact_groups(fact).unwrap(),
        vec![revision]
    );
    let restored = graph.prepare_archive().unwrap().restore().unwrap();
    assert_eq!(
        restored
            .read_view_at(15, None)
            .unwrap()
            .build_group_index()
            .unwrap()
            .fact_groups(fact)
            .unwrap(),
        vec![original_version]
    );
    assert_eq!(
        restored
            .read_view_at(30, None)
            .unwrap()
            .node_attr(episode, &"valid".into())
            .unwrap(),
        Some(V::Bool(false))
    );
    assert_eq!(
        restored
            .read_view_at(25, None)
            .unwrap()
            .build_group_index()
            .unwrap()
            .fact_groups(fact)
            .unwrap(),
        vec![revision]
    );
}
