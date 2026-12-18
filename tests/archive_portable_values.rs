//! Also runnable against a separately preserved older test executable.
use groggy::types::{CalendarDate, CompactString, CompressedData, FixedDuration, UtcInstant};
use groggy::{
    AttrValue as V, BatchEdgeRef as E, BatchNodeRef as N, ExternalEntityRef, Graph, GraphBatch,
};
use std::{collections::HashMap, path::Path};

fn values() -> Vec<(&'static str, V)> {
    vec![
        ("null", V::Null),
        ("int", V::Int(i64::MIN)),
        ("small", V::SmallInt(7)),
        ("float", V::Float(f32::from_bits(0x7fc0_0001))),
        ("double", V::Float64(f64::from_bits(0x7ff8_0000_0000_007b))),
        ("negative_zero", V::Float64(-0.0)),
        ("bool", V::Bool(false)),
        ("text", V::Text("quoted \"\0λ".into())),
        ("compact", V::CompactText(CompactString::new("short λ"))),
        (
            "compressed",
            V::CompressedText(CompressedData::compress_text(&"large\0λ".repeat(1024))),
        ),
        (
            "floats",
            V::FloatVec(vec![-0.0, f32::INFINITY, f32::from_bits(0xffc0_0001)]),
        ),
        (
            "doubles",
            V::Float64Vec(vec![
                -0.0,
                f64::INFINITY,
                f64::from_bits(0xfff8_0000_0000_0001),
            ]),
        ),
        (
            "compressed_floats",
            V::CompressedFloatVec(CompressedData::compress_float_vec(&[0.0; 512])),
        ),
        ("ints", V::IntVec(vec![i64::MIN, i64::MAX])),
        ("bools", V::BoolVec(vec![false, true])),
        ("texts", V::TextVec(vec!["λ".into(), "\0".into()])),
        ("bytes", V::Bytes(vec![0, 255, 128])),
        ("nodes", V::NodeArray(vec![0, 1])),
        ("edges", V::EdgeArray(vec![0, 1])),
        (
            "json",
            V::Json(format!(
                "{{ \"large\":1{}, \"null\":null }}",
                "0".repeat(400)
            )),
        ),
        (
            "instant",
            V::UtcInstant(UtcInstant::new(-1, 999_999).unwrap()),
        ),
        ("date", V::Date(CalendarDate::new(2024, 2, 29).unwrap())),
        (
            "duration",
            V::Duration(FixedDuration::new(-1, 86_399, 999_999).unwrap()),
        ),
        ("empty", V::Float64Vec(vec![])),
    ]
}

fn same_value(actual: &V, expected: &V) {
    match (actual, expected) {
        (V::Float(a), V::Float(b)) => assert_eq!(a.to_bits(), b.to_bits()),
        (V::Float64(a), V::Float64(b)) => assert_eq!(a.to_bits(), b.to_bits()),
        (V::FloatVec(a), V::FloatVec(b)) => assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        ),
        (V::Float64Vec(a), V::Float64Vec(b)) => assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        ),
        _ => assert_eq!(actual, expected),
    }
}

fn fixture() -> Graph {
    let mut graph = Graph::new_directed();
    let mut batch = GraphBatch {
        add_nodes: 2,
        add_edges: vec![(N::Added(0), N::Added(1)), (N::Added(0), N::Added(0))],
        node_external_ids: vec![(N::Added(0), "stable".into())],
        effective_at: Some(10),
        ..Default::default()
    };
    for (name, value) in values() {
        batch
            .node_attrs
            .insert(name.into(), vec![(N::Added(0), value.clone())]);
        batch
            .edge_attrs
            .insert(name.into(), vec![(E::Added(0), value)]);
    }
    graph
        .apply_batch(batch, 0, "seed".into(), "test".into())
        .unwrap();
    let mut source = Graph::new();
    source.add_nodes(2).unwrap();
    source.add_edge(0, 1).unwrap();
    source
        .set_node_attr(
            0,
            "date".into(),
            V::Date(CalendarDate::new(2024, 2, 29).unwrap()),
        )
        .unwrap();
    for (name, value) in values() {
        source.set_node_attr(0, name.into(), value.clone()).unwrap();
        source.set_edge_attr(0, name.into(), value).unwrap();
    }
    source.fact_identity(ExternalEntityRef::Edge(0)).unwrap();
    graph
        .create_evidence(
            &source.read_view_at(i64::MAX, None).unwrap(),
            HashMap::new(),
            graph.current_state_id(),
            Some(15),
        )
        .unwrap();
    graph.create_branch("old".into()).unwrap();
    graph.checkpoint("before".into(), "test".into()).unwrap();
    graph
        .writer("test")
        .with_effective_at(Some(20))
        .set_node_attr(0, "double".into(), V::Float64(123.5))
        .unwrap();
    graph
        .writer("test")
        .with_effective_at(Some(21))
        .unset_node_attr(0, "json".into())
        .unwrap();
    graph
        .writer("test")
        .with_effective_at(Some(22))
        .set_edge_endpoints(0, 1, 0)
        .unwrap();
    graph
}

fn verify(mut graph: Graph) {
    graph.check_integrity().unwrap();
    assert_eq!(graph.node_count(), 3);
    assert_eq!(graph.edge_count(), 2);
    assert_eq!(graph.edge_endpoints(0).unwrap(), (1, 0));
    assert_eq!(graph.checkpoints().len(), 1);
    assert_eq!(
        graph.allocated_entity_for_external_id("stable"),
        Some(ExternalEntityRef::Node(0))
    );
    let old = graph.read_view_at(12, None).unwrap();
    assert_eq!(old.node_count(), 2);
    assert_eq!(old.edge_endpoints(0).unwrap(), (0, 1));
    for (name, expected) in values() {
        same_value(&old.node_attr(0, &name.into()).unwrap().unwrap(), &expected);
        same_value(
            &graph.get_edge_attr(0, &name.into()).unwrap().unwrap(),
            &expected,
        );
    }
    assert_eq!(
        graph.get_node_attr(0, &"double".into()).unwrap(),
        Some(V::Float64(123.5))
    );
    assert_eq!(graph.get_node_attr(0, &"json".into()).unwrap(), None);
    assert_eq!(old.node_attr(0, &"null".into()).unwrap(), Some(V::Null));
    assert_eq!(old.node_attr(1, &"null".into()).unwrap(), None);
    let Some(V::SubgraphRef(id)) = graph.get_node_attr(2, &"contains_subgraph".into()).unwrap()
    else {
        panic!("missing retained source");
    };
    let index = graph.build_group_index().unwrap();
    let source = index.group_view(id).unwrap();
    assert!(source.source_id().is_some());
    assert_eq!(source.edge_endpoints(0).unwrap(), (0, 1));
    assert_eq!(
        source.node_attr(0, &"date".into()).unwrap(),
        Some(V::Date(CalendarDate::new(2024, 2, 29).unwrap()))
    );
    for (name, expected) in values() {
        same_value(
            &source.node_attr(0, &name.into()).unwrap().unwrap(),
            &expected,
        );
        same_value(
            &source.edge_attr(0, &name.into()).unwrap().unwrap(),
            &expected,
        );
    }
    graph.checkout_branch("old".into()).unwrap();
    same_value(
        &graph.get_node_attr(0, &"double".into()).unwrap().unwrap(),
        &values()[4].1,
    );
    assert!(graph.get_node_attr(0, &"json".into()).unwrap().is_some());
}

#[test]
fn retained_archive_preserves_portable_types_history_and_frozen_sources() {
    let dir = tempfile::tempdir().unwrap();
    let input = std::env::var_os("GROGGY_ARCHIVE_COMPAT_READ");
    let graph = if let Some(input) = input {
        Graph::load_archive(Path::new(&input)).unwrap()
    } else {
        let path = dir.path().join("own.gga");
        fixture().save_archive(&path).unwrap();
        Graph::load_archive(&path).unwrap()
    };
    if let Some(output) = std::env::var_os("GROGGY_ARCHIVE_COMPAT_WRITE") {
        graph.save_archive(Path::new(&output)).unwrap();
    }
    verify(graph);
}

#[test]
fn retained_journal_preserves_nested_portable_sources_across_baseline_and_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal.ggj");
    let input = std::env::var_os("GROGGY_GROUP_JOURNAL_COMPAT_READ");
    let mut store = if let Some(input) = input {
        std::fs::copy(input, &path).unwrap();
        groggy::DurableGraph::open(&path).unwrap()
    } else {
        let graph = fixture();
        let mut store = groggy::DurableGraph::create_from_graph(&path, &graph, None).unwrap();
        let view = store.graph().unwrap().read_view().unwrap();
        store.retain_group(&view, "journal-source".into()).unwrap();
        let head = store.graph().unwrap().current_state_id();
        assert_eq!(
            store
                .create_evidence(&view, HashMap::new(), head, Some(30))
                .unwrap(),
            3
        );
        drop(store);
        groggy::DurableGraph::open(&path).unwrap()
    };
    verify_journal(&mut store);
    if let Some(output) = std::env::var_os("GROGGY_GROUP_JOURNAL_COMPAT_WRITE") {
        store.backup(Path::new(&output)).unwrap();
    }
}

fn verify_journal(store: &mut groggy::DurableGraph) {
    store.verify_storage().unwrap();
    let graph = store.graph().unwrap();
    assert_eq!(graph.node_count(), 4);
    let outer = graph.read_view().unwrap().meta_subgraph(3).unwrap();
    assert_eq!(outer.node_count(), 3);
    assert_eq!(outer.edge_count(), 2);
    let source = outer.meta_subgraph(2).unwrap();
    for (name, expected) in values() {
        same_value(
            &source.node_attr(0, &name.into()).unwrap().unwrap(),
            &expected,
        );
        same_value(
            &source.edge_attr(0, &name.into()).unwrap().unwrap(),
            &expected,
        );
    }
}

#[test]
fn legacy_frozen_source_fixtures_preserve_content_ids_and_portable_values() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/retained-portable-legacy");
    verify(Graph::load_archive(&root.join("graph.gga")).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("legacy.ggj");
    // A durable owner may repair a torn tail; never open the golden fixture for writes.
    std::fs::copy(root.join("journal.ggj"), &path).unwrap();
    let mut store = groggy::DurableGraph::open(&path).unwrap();
    verify_journal(&mut store);
}

fn field<'a>(value: &'a mut ciborium::Value, name: &str) -> &'a mut ciborium::Value {
    let ciborium::Value::Map(rows) = value else {
        panic!("expected a map");
    };
    &mut rows
        .iter_mut()
        .find(|(key, _)| matches!(key, ciborium::Value::Text(key) if key == name))
        .unwrap()
        .1
}

fn reframe(original: &[u8], document: &ciborium::Value) -> Vec<u8> {
    let mut payload = Vec::new();
    ciborium::ser::into_writer(document, &mut payload).unwrap();
    let length = payload.len() as u64;
    let mut bytes = original[..32].to_vec();
    bytes[8..16].copy_from_slice(&length.to_le_bytes());
    bytes[16..24].copy_from_slice(&(!length).to_le_bytes());
    bytes[24..32].copy_from_slice(&xxhash_rust::xxh3::xxh3_64(&payload).to_le_bytes());
    bytes.extend(payload);
    bytes
}

#[test]
fn retained_archive_still_validates_unselected_pool_values_after_typed_decoding() {
    let dir = tempfile::tempdir().unwrap();
    let valid = dir.path().join("valid.gga");
    fixture().save_archive(&valid).unwrap();
    let original = std::fs::read(valid).unwrap();
    let mut reordered: ciborium::Value = ciborium::de::from_reader(&original[32..]).unwrap();
    let column = field(
        field(field(&mut reordered, "pool"), "node_attributes"),
        "double",
    );
    let ciborium::Value::Array(values) = column else {
        panic!("expected column values");
    };
    for value in values {
        let ciborium::Value::Map(fields) = value else {
            panic!("expected a tagged value");
        };
        fields.reverse();
    }
    let reordered_path = dir.path().join("value_before_tag.gga");
    std::fs::write(&reordered_path, reframe(&original, &reordered)).unwrap();
    verify(Graph::load_archive(&reordered_path).unwrap());
    for (index, (bad, expected)) in [
        (
            serde_json::json!({"type":"subgraph_ref", "value":usize::MAX}),
            "dangling typed entity/group reference",
        ),
        (
            serde_json::json!({"type":"json", "value":"{\"broken\":"}),
            "Invalid stored property",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut document: ciborium::Value = ciborium::de::from_reader(&original[32..]).unwrap();
        let columns = field(field(&mut document, "pool"), "node_attributes");
        let ciborium::Value::Map(columns) = columns else {
            panic!("expected columns");
        };
        let mut encoded = Vec::new();
        ciborium::ser::into_writer(&bad, &mut encoded).unwrap();
        let bad = ciborium::de::from_reader(encoded.as_slice()).unwrap();
        // There is deliberately no selected-state mapping for this raw column.
        columns.push((
            ciborium::Value::Text("unselected_invalid".into()),
            ciborium::Value::Array(vec![bad]),
        ));
        let path = dir.path().join(format!("bad{index}.gga"));
        std::fs::write(&path, reframe(&original, &document)).unwrap();
        let error = Graph::load_archive(&path).unwrap_err().to_string();
        assert!(error.contains(expected), "unexpected rejection: {error}");
    }
}

fn frozen_source_row(document: &mut ciborium::Value) -> &mut ciborium::Value {
    let ciborium::Value::Array(groups) = field(field(document, "pool"), "groups") else {
        panic!("expected frozen groups");
    };
    let ciborium::Value::Array(entry) = &mut groups[0] else {
        panic!("expected group ID/document pair");
    };
    let ciborium::Value::Map(rows) = field(&mut entry[1], "node_attributes") else {
        panic!("expected frozen node rows");
    };
    &mut rows
        .iter_mut()
        .find(|(id, _)| *id == ciborium::Value::Integer(0.into()))
        .unwrap()
        .1
}

#[test]
fn frozen_source_decoding_preserves_field_order_independence_and_rejects_corruption() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("valid.gga");
    fixture().save_archive(&path).unwrap();
    let original = std::fs::read(path).unwrap();
    let mut reordered: ciborium::Value = ciborium::de::from_reader(&original[32..]).unwrap();
    let ciborium::Value::Map(row) = frozen_source_row(&mut reordered) else {
        panic!("expected frozen property row");
    };
    for (_, value) in row {
        let ciborium::Value::Map(fields) = value else {
            panic!("expected tagged frozen property");
        };
        fields.reverse();
    }
    let path = dir.path().join("reordered.gga");
    std::fs::write(&path, reframe(&original, &reordered)).unwrap();
    verify(Graph::load_archive(&path).unwrap());
    for (index, (bad, expected)) in [
        (
            serde_json::json!({"type":"json", "value":"{"}),
            "Invalid stored property",
        ),
        (
            serde_json::json!({"type":"subgraph_ref", "value":usize::MAX}),
            "Missing or cyclic retained group dependency",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut document: ciborium::Value = ciborium::de::from_reader(&original[32..]).unwrap();
        let mut encoded = Vec::new();
        ciborium::ser::into_writer(&bad, &mut encoded).unwrap();
        *field(frozen_source_row(&mut document), "json") =
            ciborium::de::from_reader(encoded.as_slice()).unwrap();
        let path = dir.path().join(format!("corrupt-group-{index}.gga"));
        // Keep archive framing/checksum valid, so rejection reaches the value/source validator.
        std::fs::write(&path, reframe(&original, &document)).unwrap();
        let error = Graph::load_archive(&path).unwrap_err().to_string();
        assert!(error.contains(expected), "unexpected rejection: {error}");
    }
}
