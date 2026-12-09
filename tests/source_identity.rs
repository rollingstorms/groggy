//! Stable logical namespaces and exact retained source identities.
use groggy::{ExternalEntityRef as E, Graph, SourceId};
use std::path::Path;

#[test]
fn identical_owners_do_not_alias_and_domain_names_survive_edits_and_inactivity() {
    let mut graph = Graph::new();
    let mut other = Graph::new();
    for g in [&mut graph, &mut other] {
        g.add_node().unwrap();
        g.add_edge(0, 0).unwrap();
        g.set_node_external_id(0, "same".into()).unwrap();
    }
    let node = graph.fact_identity(E::Node(0)).unwrap();
    let edge = graph.fact_identity(E::Edge(0)).unwrap();
    assert_ne!(node, edge);
    assert_ne!(node, other.fact_identity(E::Node(0)).unwrap());
    let before = graph.read_view().unwrap();
    let old = graph.snapshot_at_commit(graph.current_state_id()).unwrap();
    graph.set_node_external_id(0, "renamed".into()).unwrap();
    graph
        .set_edge_attr(0, "weight".into(), groggy::AttrValue::Int(9))
        .unwrap();
    graph.remove_node(0).unwrap();
    assert_eq!(node, graph.fact_identity(E::Node(0)).unwrap());
    assert_eq!(edge, graph.fact_identity(E::Edge(0)).unwrap());
    assert_eq!(node, before.fact_identity(E::Node(0)).unwrap());
    assert_eq!(edge, old.read_view().fact_identity(E::Edge(0)).unwrap());
    assert!(graph
        .read_view()
        .unwrap()
        .fact_identity(E::Node(0))
        .is_err());
    assert!(graph.fact_identity(E::Node(99)).is_err());
    assert!(SourceId::parse("not-a-source").is_err());
    assert!(SourceId::parse("00000000-0000-0000-0000-000000000000").is_err());
    assert_eq!(
        SourceId::parse(&node.source.to_string().to_uppercase()).unwrap(),
        node.source
    );
}

#[test]
fn source_identity_survives_qualified_groups_archives_and_owned_restoration() {
    let mut source = Graph::new();
    source.add_nodes(2).unwrap();
    source.add_edge(0, 1).unwrap();
    let identity = source.fact_identity(E::Edge(0)).unwrap();
    let selected = source.read_view().unwrap().select_edges(&[0]).unwrap();
    let materialized = Graph::from_view(&selected).unwrap();
    assert_ne!(materialized.source_id(), source.source_id());
    let owned = source
        .owned_snapshot_at_commit(source.current_state_id())
        .unwrap();
    assert_eq!(
        owned.to_graph().unwrap().fact_identity(E::Edge(0)).unwrap(),
        identity
    );
    let mut root = Graph::new();
    let group = root.retain_group(&selected, "evidence".into()).unwrap();
    let meta = root.create_meta_node(group).unwrap();
    let capture = root.read_view().unwrap();
    let copy = root.prepare_archive().unwrap().restore().unwrap();
    assert_eq!(copy.source_id(), root.source_id());
    assert_ne!(copy.source_id(), source.source_id());
    drop(source);
    drop(root);
    for view in [
        capture.meta_subgraph(meta).unwrap(),
        copy.read_view().unwrap().meta_subgraph(meta).unwrap(),
    ] {
        assert_eq!(view.fact_identity(E::Edge(0)).unwrap(), identity);
        assert_eq!(view.edge_endpoints(0).unwrap(), (0, 1));
        assert!(view.write_state_id().is_none());
    }
}

#[test]
fn true_legacy_archive_requires_explicit_namespace_and_keeps_old_views_unqualified() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/source_identity_legacy/archive.gga");
    let mut graph = Graph::load_archive(&path).unwrap();
    assert_eq!(graph.source_id(), None);
    assert!(graph.fact_identity(E::Node(0)).is_err());
    let old = graph.view().unwrap();
    let revision = graph.view_revision();
    let state = graph.current_state_id();
    let source = graph.initialize_source_identity();
    assert_eq!(graph.initialize_source_identity(), source);
    assert_eq!(graph.current_state_id(), state);
    assert!(!graph.view_revision_is_current(&revision));
    assert_eq!(old.source_id(), None);
    assert!(old.fact_identity(E::Node(0)).is_err());
    assert_eq!(graph.view().unwrap().source_id(), Some(source));
    // A legacy nested source is not relabeled by qualifying its destination.
    assert_eq!(
        graph
            .read_view()
            .unwrap()
            .meta_subgraph(1)
            .unwrap()
            .source_id(),
        None
    );
    let copy = graph.prepare_archive().unwrap().restore().unwrap();
    assert_eq!(copy.source_id(), Some(source));
    assert_eq!(
        copy.fact_identity(E::Edge(0)).unwrap(),
        graph.fact_identity(E::Edge(0)).unwrap()
    );
}

#[test]
fn qualified_fact_lookup_returns_each_exact_version_and_recursive_root_reference() {
    let mut source = Graph::new();
    source.add_nodes(2).unwrap();
    source.add_edge(0, 1).unwrap();
    let fact = source.fact_identity(E::Edge(0)).unwrap();
    let mut parent = Graph::new();
    let old = parent
        .retain_group(&source.read_view().unwrap(), "evidence".into())
        .unwrap();
    parent.create_meta_node(old).unwrap();
    source
        .set_edge_attr(0, "value".into(), groggy::AttrValue::Int(9))
        .unwrap();
    let new = parent
        .retain_group(&source.read_view().unwrap(), "evidence".into())
        .unwrap();
    parent.create_meta_node(new).unwrap();
    let mut root = Graph::new();
    let outer = root
        .retain_group(&parent.read_view().unwrap(), "envelope".into())
        .unwrap();
    let episode = root.create_meta_node(outer).unwrap();
    let index = root.build_group_index().unwrap();
    let mut expected = vec![old, new];
    expected.sort_unstable();
    assert_eq!(index.fact_groups(fact).unwrap(), expected);
    assert!(index.fact_node_references(fact, false).unwrap().is_empty());
    let references = index.fact_node_references(fact, true).unwrap();
    assert_eq!(references.len(), 2);
    for (group, reference) in references {
        assert!(expected.contains(&group));
        assert_eq!(reference.entity_id, episode);
        assert_eq!(reference.property, "contains_subgraph");
        assert_eq!(
            index
                .group_view(group)
                .unwrap()
                .fact_identity(E::Edge(0))
                .unwrap(),
            fact
        );
    }
    let other = Graph::new().source_id().unwrap();
    assert!(index
        .fact_groups(groggy::FactIdentity {
            source: other,
            entity: E::Edge(0)
        })
        .unwrap()
        .is_empty());
}
