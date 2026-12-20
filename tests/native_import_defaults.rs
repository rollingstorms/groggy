//! Ordinary native active imports share automatic defaults; manual is explicit.
use groggy::{AttrValue as V, Graph};

#[test]
fn typed_and_sparse_legacy_imports_publish_once_then_continue_ordinary_mutations() {
    let dir = tempfile::tempdir().unwrap();
    let typed = dir.path().join("typed.json");
    let mut source = Graph::new_manual();
    source.add_nodes(2).unwrap();
    source.add_edge(0, 1).unwrap();
    source.set_node_attr(0, "value".into(), V::Int(7)).unwrap();
    source.save_to_path(&typed).unwrap();
    let legacy = dir.path().join("legacy.json");
    std::fs::write(&legacy, r#"{"nodes":[{"id":8,"attributes":{"value":7}},{"id":2}],"edges":[{"id":5,"source":8,"target":2}]}"#).unwrap();
    for path in [&typed, &legacy] {
        for loader in [Graph::load_from_path, Graph::load_publishing_from_path] {
            let mut graph = loader(path).unwrap();
            assert!(graph.automatic_publication());
            assert!(!graph.has_uncommitted_changes());
            assert_eq!(graph.current_state_id(), 1);
            assert!(graph.publication_metadata(1).unwrap().is_some());
            assert!(graph.checkpoints().is_empty());
            let old = graph.read_view().unwrap();
            let node = graph.add_node().unwrap();
            assert_eq!(graph.current_state_id(), 2);
            assert!(!graph.has_uncommitted_changes());
            assert!(!old.nodes().contains(&node));
            assert_eq!(graph.commit("checkpoint".into(), "test".into()).unwrap(), 2);
        }
        let mut manual = Graph::load_manual_from_path(path).unwrap();
        assert!(!manual.automatic_publication());
        assert_eq!(manual.current_state_id(), 0);
        assert!(manual.has_uncommitted_changes());
        manual.add_node().unwrap();
        assert_eq!(manual.current_state_id(), 0);
        assert_eq!(
            manual
                .commit("accept import".into(), "test".into())
                .unwrap(),
            1
        );
    }
}

#[test]
fn empty_import_and_rejected_files_preserve_explicit_import_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.json");
    std::fs::write(&path, r#"{"nodes":[],"edges":[]}"#).unwrap();
    let mut graph = Graph::load_from_path(&path).unwrap();
    assert!(graph.automatic_publication());
    assert_eq!(graph.current_state_id(), 0);
    assert!(!graph.has_uncommitted_changes());
    assert_eq!(graph.add_node().unwrap(), 0);
    assert_eq!(graph.current_state_id(), 1);
    std::fs::write(
        &path,
        r#"{"nodes":[],"edges":[{"id":0,"source":2,"target":3}]}"#,
    )
    .unwrap();
    let before = std::fs::read(&path).unwrap();
    assert!(Graph::load_from_path(&path).is_err());
    assert!(Graph::load_publishing_from_path(&path).is_err());
    assert!(Graph::load_manual_from_path(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
}
