//! 07.3: detached group revisions retain typed values and independent ID scopes.
use groggy::storage::retained_group::RetainedGroup;
use groggy::{AttrValue as V, CalendarDate, Graph};

fn revisions() -> (RetainedGroup, RetainedGroup) {
    let mut source = Graph::new_directed();
    source.add_nodes(8).unwrap();
    source.add_edge(7, 0).unwrap();
    source
        .set_node_attr(7, "wide".into(), V::Float64(1.0 + 2f64.powi(-40)))
        .unwrap();
    source
        .set_node_attr(7, "legacy".into(), V::Float(-0.0))
        .unwrap();
    source
        .set_node_attr(
            7,
            "date".into(),
            V::Date(CalendarDate::new(2000, 2, 29).unwrap()),
        )
        .unwrap();
    source
        .set_edge_attr(0, "ids".into(), V::NodeArray(vec![7, 0, 7]))
        .unwrap();
    let view = source.read_view().unwrap();
    let old = std::thread::spawn(move || RetainedGroup::new(view, "typed-source".into()).unwrap())
        .join()
        .unwrap();
    source
        .set_node_attr(7, "wide".into(), V::Float64(-0.0))
        .unwrap();
    let view = source.read_view().unwrap();
    let new = std::thread::spawn(move || RetainedGroup::new(view, "typed-source".into()).unwrap())
        .join()
        .unwrap();
    assert_ne!(old.id(), new.id());
    // Returned revisions own their source, rather than borrowing this graph.
    (old, new)
}

fn verify(graph: &Graph, old_meta: usize, new_meta: usize) {
    let view = graph.read_view().unwrap();
    for (meta, expected) in [(old_meta, 1.0 + 2f64.powi(-40)), (new_meta, -0.0)] {
        let nested = view.meta_subgraph(meta).unwrap();
        assert_eq!(nested.nodes().len(), 8);
        assert_eq!(nested.edge_endpoints(0).unwrap(), (7, 0));
        assert!(nested.read_state().snapshot().graph_type == groggy::types::GraphType::Directed);
        let Some(V::Float64(value)) = nested.node_attr(7, &"wide".into()).unwrap() else {
            panic!("lost f64 tag")
        };
        assert_eq!(value.to_bits(), expected.to_bits());
        let Some(V::Float(value)) = nested.node_attr(7, &"legacy".into()).unwrap() else {
            panic!("lost f32 tag")
        };
        assert_eq!(value.to_bits(), (-0.0f32).to_bits());
        assert_eq!(
            nested.node_attr(7, &"date".into()).unwrap(),
            Some(V::Date(CalendarDate::new(2000, 2, 29).unwrap()))
        );
        assert_eq!(
            nested.edge_attr(0, &"ids".into()).unwrap(),
            Some(V::NodeArray(vec![7, 0, 7]))
        );
    }
    // Root IDs overlap source IDs intentionally; they are distinct graph spaces.
    assert_eq!(graph.node_count(), 2);
    assert!(!graph.has_node(7));
    graph.check_integrity().unwrap();
}

#[test]
fn independently_prepared_typed_revisions_survive_owner_drop_install_and_archive() {
    let (old, new) = revisions();
    let mut graph = Graph::new();
    let old_id = old.id();
    let new_id = new.id();
    assert_eq!(graph.retain_group_revision(old).unwrap(), old_id);
    assert_eq!(graph.retain_group_revision(new).unwrap(), new_id);
    let old_meta = graph.create_meta_node(old_id).unwrap();
    let new_meta = graph.create_meta_node(new_id).unwrap();
    let edge = graph.add_edge(old_meta, new_meta).unwrap();
    graph
        .set_edge_attr(edge, "source".into(), V::SubgraphRef(old_id))
        .unwrap();
    let before = graph.current_state_id();
    graph
        .set_edge_attr(edge, "source".into(), V::SubgraphRef(new_id))
        .unwrap();
    verify(&graph, old_meta, new_meta);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("typed-revisions.gga");
    graph.save_archive(&path).unwrap();
    drop(graph);
    let copy = Graph::load_archive(&path).unwrap();
    verify(&copy, old_meta, new_meta);
    assert_eq!(
        copy.snapshot_at_commit(before)
            .unwrap()
            .edge_attr(edge, &"source".into()),
        Some(V::SubgraphRef(old_id))
    );
    assert_eq!(
        copy.get_edge_attr(edge, &"source".into()).unwrap(),
        Some(V::SubgraphRef(new_id))
    );
}

#[cfg(unix)]
#[test]
fn detached_typed_revisions_persist_as_journal_records_before_referenced_mutations() {
    use groggy::DurableGraph;
    let (old, new) = revisions();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let backup = dir.path().join("backup");
    let mut store = DurableGraph::create(&path, Default::default(), None).unwrap();
    let old_id = store.retain_group_revision(old.clone()).unwrap();
    let accepted = std::fs::read(&path).unwrap();
    assert_eq!(store.retain_group_revision(old).unwrap(), old_id);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        accepted,
        "same immutable revision is a no-op"
    );
    let old_meta = store.create_meta_node(old_id, 0, Some(10)).unwrap();
    let new_id = store.retain_group_revision(new).unwrap();
    let head = store.graph().unwrap().current_state_id();
    let new_meta = store.create_meta_node(new_id, head, Some(20)).unwrap();
    verify(store.graph().unwrap(), old_meta, new_meta);
    drop(store);
    let mut store = DurableGraph::open(&path).unwrap();
    verify(store.graph().unwrap(), old_meta, new_meta);
    let head = store.graph().unwrap().current_state_id();
    store.compact_storage_with_reclamation(head, true).unwrap();
    store.backup(&backup).unwrap();
    drop(store);
    for path in [&path, &backup] {
        let store = DurableGraph::open(path).unwrap();
        verify(store.graph().unwrap(), old_meta, new_meta);
    }
}

#[test]
fn float32_integer_conversion_rejects_overflow_instead_of_saturating() {
    use groggy::NumericType as T;
    for (target, upper) in [(T::Int32, 2f32.powi(31)), (T::Int64, 2f32.powi(63))] {
        for value in [
            upper,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::from_bits(upper.to_bits() + 1),
        ] {
            assert!(
                V::Float(value).to_numeric_type(target).is_none(),
                "{value:?} must not saturate to {target:?}"
            );
        }
        for value in [
            -upper,
            f32::from_bits(upper.to_bits() - 1),
            0.0,
            -0.0,
            1.5,
            -1.5,
            2.5,
            -2.5,
        ] {
            let converted = V::Float(value).to_numeric_type(target).unwrap();
            assert_eq!(converted.numeric_type(), Some(target));
            let expected = f64::from(value).round() as i64;
            assert_eq!(converted.as_int(), Some(expected));
        }
    }
}
