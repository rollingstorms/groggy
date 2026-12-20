//! Finite 07.4 cross-domain cases supplement the existing unset/restore/merge suites.
use groggy::types::{CalendarDate, CompactString, CompressedData, FixedDuration, UtcInstant};
use groggy::{AttrValue as V, BatchEdgeRef as E, BatchNodeRef as N, Graph, GraphBatch};
use std::collections::HashMap;

fn values(group: usize) -> Vec<V> {
    vec![
        V::Float(f32::from_bits(0x7fc0007b)),
        V::Int(i64::MAX),
        V::Text("long text".repeat(256)),
        V::FloatVec(vec![-0.0, f32::from_bits(0x7fc00001)]),
        V::IntVec(vec![i64::MIN, i64::MAX]),
        V::TextVec(vec!["λ".into(), "".into()]),
        V::BoolVec(vec![true, false]),
        V::Bool(true),
        V::CompactText(CompactString::new("compact")),
        V::SmallInt(-7),
        V::Bytes(vec![0, 255]),
        V::CompressedText(CompressedData::compress_text(&"compressed".repeat(256))),
        V::CompressedFloatVec(CompressedData::compress_float_vec(&[-0.0; 64])),
        V::Null,
        V::SubgraphRef(group),
        V::NodeArray(vec![0, 1, 0]),
        V::EdgeArray(vec![0, 0]),
        V::Json("{ \"nested\": [null,true,{\"key\":1}] }".into()),
        V::Float64(f64::from_bits(0x7ff800000000007b)),
        V::Float64Vec(vec![-0.0, f64::from_bits(0x7ff8000000000001)]),
        V::UtcInstant(UtcInstant::new(-1, 999999).unwrap()),
        V::Date(CalendarDate::new(2000, 2, 29).unwrap()),
        V::Duration(FixedDuration::new(-1, 0, 7).unwrap()),
    ]
}

fn exact(actual: V, expected: &V) {
    // Retained codecs may normalize compact/compressed physical storage, while
    // property families, textual content and floating bits remain exact.
    match (&actual, expected) {
        (
            V::Text(_) | V::CompactText(_) | V::CompressedText(_),
            V::Text(_) | V::CompactText(_) | V::CompressedText(_),
        ) => assert_eq!(actual.get_text(), expected.get_text()),
        (V::Int(_) | V::SmallInt(_), V::Int(_) | V::SmallInt(_)) => assert_eq!(&actual, expected),
        (V::Float(a), V::Float(b)) => assert_eq!(a.to_bits(), b.to_bits()),
        (V::Float64(a), V::Float64(b)) => assert_eq!(a.to_bits(), b.to_bits()),
        (V::FloatVec(_) | V::CompressedFloatVec(_), V::FloatVec(_) | V::CompressedFloatVec(_)) => {
            assert_eq!(
                actual
                    .get_float_vec()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .get_float_vec()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            )
        }
        (V::Float64Vec(a), V::Float64Vec(b)) => assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        ),
        _ => {
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(expected)
            );
            assert_eq!(&actual, expected);
        }
    }
}

fn seed() -> (Graph, Vec<V>) {
    let mut graph = Graph::new();
    graph
        .apply_batch(
            GraphBatch {
                add_nodes: 2,
                add_edges: vec![(N::Added(0), N::Added(1))],
                effective_at: Some(10),
                ..Default::default()
            },
            0,
            "seed".into(),
            "test".into(),
        )
        .unwrap();
    let group = graph
        .retain_group(&graph.read_view().unwrap(), "source".into())
        .unwrap();
    (graph, values(group))
}

fn assignment(values: &[V], shift: usize, time: i64) -> GraphBatch {
    GraphBatch {
        node_attrs: (0..values.len())
            .map(|i| {
                (
                    format!("v{i}"),
                    vec![(N::Existing(0), values[(i + shift) % values.len()].clone())],
                )
            })
            .collect(),
        edge_attrs: (0..values.len())
            .map(|i| {
                (
                    format!("v{i}"),
                    vec![(E::Existing(0), values[(i + shift) % values.len()].clone())],
                )
            })
            .collect(),
        effective_at: Some(time),
        ..Default::default()
    }
}

fn unset(values: &[V], time: i64) -> GraphBatch {
    GraphBatch {
        unset_node_attrs: (0..values.len())
            .map(|i| (format!("v{i}"), vec![N::Existing(0)]))
            .collect(),
        unset_edge_attrs: (0..values.len())
            .map(|i| (format!("v{i}"), vec![E::Existing(0)]))
            .collect(),
        effective_at: Some(time),
        ..Default::default()
    }
}

fn verify(graph: &Graph, values: &[V], states: &[(u64, i64, Option<usize>)]) {
    for &(state, time, shift) in states {
        let snapshot = graph.snapshot_at_commit(state).unwrap();
        let effective = graph.read_view_at(time, None).unwrap();
        for i in 0..values.len() {
            let name = format!("v{i}");
            for actual in [
                snapshot.node_attr(0, &name),
                snapshot.edge_attr(0, &name),
                effective.node_attr(0, &name).unwrap(),
                effective.edge_attr(0, &name).unwrap(),
            ] {
                if let Some(shift) = shift {
                    exact(actual.unwrap(), &values[(i + shift) % values.len()]);
                } else {
                    assert!(actual.is_none(), "unset must remain absent for {name}");
                }
            }
        }
    }
    graph.check_integrity().unwrap();
}

#[test]
fn all_variants_change_type_unset_and_restore_across_recorded_effective_and_archived_states() {
    let (mut graph, values) = seed();
    assert_eq!(values.len(), 23);
    let mut states = Vec::new();
    for (time, shift) in [(20, Some(0)), (30, Some(1)), (40, None), (50, Some(0))] {
        let batch = shift.map_or_else(
            || unset(&values, time),
            |shift| assignment(&values, shift, time),
        );
        let state = graph
            .apply_batch(
                batch,
                graph.current_state_id(),
                "change".into(),
                "test".into(),
            )
            .unwrap()
            .state_id;
        states.push((state, time, shift));
    }
    let pin = graph.read_view().unwrap();
    verify(&graph, &values, &states);
    graph.compact_pool_with_reclamation(true).unwrap();
    verify(&graph, &values, &states);
    for (i, value) in values.iter().enumerate() {
        exact(pin.node_attr(0, &format!("v{i}")).unwrap().unwrap(), value);
        exact(pin.edge_attr(0, &format!("v{i}")).unwrap().unwrap(), value);
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("values.gga");
    graph.save_archive(&path).unwrap();
    verify(&Graph::load_archive(&path).unwrap(), &values, &states);
}

#[cfg(unix)]
#[test]
fn all_variants_survive_journal_type_changes_unsets_backup_reopen_and_explicit_compaction() {
    use groggy::DurableGraph;
    let (graph, values) = seed();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let backup = dir.path().join("backup");
    let mut store = DurableGraph::create_from_graph(&path, &graph, None).unwrap();
    let mut states = Vec::new();
    for (time, shift) in [(20, Some(0)), (30, Some(1)), (40, None), (50, Some(0))] {
        let batch = shift.map_or_else(
            || unset(&values, time),
            |shift| assignment(&values, shift, time),
        );
        let head = store.graph().unwrap().current_state_id();
        let state = store
            .apply_batch(batch, head, "change".into(), "test".into())
            .unwrap()
            .state_id;
        states.push((state, time, shift));
    }
    verify(store.graph().unwrap(), &values, &states);
    // Verify replay of real delta records before replacing them with a baseline.
    drop(store);
    let mut store = DurableGraph::open(&path).unwrap();
    verify(store.graph().unwrap(), &values, &states);
    let head = store.graph().unwrap().current_state_id();
    store.compact_storage_with_reclamation(head, true).unwrap();
    store.backup(&backup).unwrap();
    drop(store);
    for path in [&path, &backup] {
        let mut store = DurableGraph::open(path).unwrap();
        verify(store.graph().unwrap(), &values, &states);
        store.verify_storage().unwrap();
    }
}

#[test]
fn ordinary_large_value_writes_append_until_explicit_per_column_compaction() {
    let mut graph = Graph::new();
    graph.add_nodes(2).unwrap();
    graph.add_edges(&[(0, 0), (1, 1)]).unwrap();
    let values = HashMap::from([
        ("text".to_string(), V::Text("large".repeat(4096))),
        ("bytes".to_string(), V::Bytes(vec![255; 16384])),
        ("vector".to_string(), V::Float64Vec(vec![-0.0; 4096])),
    ]);
    for _ in 0..3 {
        graph
            .set_node_attrs(
                values
                    .iter()
                    .map(|(name, v)| (name.clone(), vec![(0, v.clone()), (1, v.clone())]))
                    .collect(),
            )
            .unwrap();
        graph
            .set_edge_attrs(
                values
                    .iter()
                    .map(|(name, v)| (name.clone(), vec![(0, v.clone()), (1, v.clone())]))
                    .collect(),
            )
            .unwrap();
    }
    let state = graph.current_state_id();
    let pin = graph.read_view().unwrap();
    for name in values.keys() {
        assert_eq!(
            graph.pool().get_node_attribute_column(name).unwrap().len(),
            6
        );
        assert_eq!(
            graph.pool().get_edge_attribute_column(name).unwrap().len(),
            6
        );
    }
    graph.compact_pool().unwrap();
    assert_eq!(graph.current_state_id(), state);
    for (name, value) in &values {
        assert_eq!(
            graph.pool().get_node_attribute_column(name).unwrap().len(),
            1
        );
        assert_eq!(
            graph.pool().get_edge_attribute_column(name).unwrap().len(),
            1
        );
        exact(pin.node_attr(0, name).unwrap().unwrap(), value);
        exact(graph.get_edge_attr(1, name).unwrap().unwrap(), value);
    }
}

#[test]
fn malformed_compact_and_compressed_payloads_reject_before_writes_ids_or_identity_reservations() {
    use groggy::{EdgeUpsert, NodeUpsert};
    let compressed = |data: Vec<u8>, original_size: usize, algorithm: &str| {
        serde_json::from_value::<CompressedData>(serde_json::json!({
            "data": data, "original_size": original_size, "algorithm": algorithm
        }))
        .unwrap()
    };
    let bad = [
        V::CompactText(CompactString::Inline {
            data: [0xff; 15],
            len: 1,
        }),
        V::CompactText(CompactString::Inline {
            data: [b'x'; 15],
            len: 16,
        }),
        V::CompressedText(compressed(vec![0xff], 1, "None")),
        V::CompressedText(compressed(vec![3], 3, "RunLength")),
        V::CompressedText(compressed(vec![b'x'], 2, "None")),
        V::CompressedFloatVec(compressed(vec![0; 3], 3, "None")),
        V::CompressedFloatVec(compressed(vec![0; 4], 8, "None")),
        V::CompressedFloatVec(compressed(vec![], 0, "Basic")),
    ];
    for manual in [false, true] {
        for value in &bad {
            let mut graph = if manual {
                Graph::new_manual()
            } else {
                Graph::new()
            };
            graph.add_nodes(2).unwrap();
            graph.add_edge(0, 1).unwrap();
            graph.commit("base".into(), "test".into()).unwrap();
            let head = graph.current_state_id();
            assert!(graph
                .set_node_attr(0, "payload".into(), value.clone())
                .is_err());
            assert!(graph
                .set_edge_attrs(HashMap::from([(
                    "payload".into(),
                    vec![(0, value.clone())]
                )]))
                .is_err());
            assert!(graph
                .upsert_nodes(vec![NodeUpsert {
                    external_id: "new-node".into(),
                    attrs: HashMap::from([("payload".into(), value.clone())])
                }])
                .is_err());
            assert!(graph
                .upsert_edges(vec![EdgeUpsert {
                    external_id: "new-edge".into(),
                    source: 0,
                    target: 1,
                    attrs: HashMap::from([("payload".into(), value.clone())])
                }])
                .is_err());
            assert!(graph
                .apply_batch(
                    GraphBatch {
                        add_nodes: 1,
                        node_attrs: HashMap::from([(
                            "valid".into(),
                            vec![(N::Existing(0), V::Int(7))]
                        )]),
                        edge_attrs: HashMap::from([(
                            "payload".into(),
                            vec![(E::Existing(0), value.clone())]
                        )]),
                        ..Default::default()
                    },
                    head,
                    "reject".into(),
                    "test".into()
                )
                .is_err());
            assert_eq!(graph.current_state_id(), head);
            assert!(!graph.has_uncommitted_changes());
            assert_eq!(graph.pool().statistics().node_count, 2);
            assert_eq!(graph.pool().statistics().edge_count, 1);
            assert!(graph
                .pool()
                .get_node_attribute_column(&"payload".into())
                .is_none());
            assert!(graph
                .pool()
                .get_edge_attribute_column(&"payload".into())
                .is_none());
            assert!(graph.get_node_attr(0, &"valid".into()).unwrap().is_none());
            assert!(graph.allocated_entity_for_external_id("new-node").is_none());
            assert!(graph.allocated_entity_for_external_id("new-edge").is_none());
        }
    }
}
