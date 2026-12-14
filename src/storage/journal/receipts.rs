//! Exact typed request identity and durable original-result receipts.
use super::*;

/// Optional identity and guards for one durable batch. Receipts are graph-wide,
/// survive branch changes/reopen, and retain no graph-view or history pins.
pub struct BatchRequest<'a> {
    /// Exact nonempty caller key; no implicit normalization or expiry.
    pub id: &'a str,
    /// Owner guard on replay; full branch/head guard on first execution.
    pub coordinate: Option<&'a crate::WriteCoordinate>,
    /// Explicit additional policy, included in exact request identity.
    pub schema: Option<&'a GraphSchema>,
}
impl<'a> BatchRequest<'a> {
    /// Use an exact, nonempty caller key without additional coordinate/policy guards.
    pub fn new(id: &'a str) -> Self {
        Self {
            id,
            coordinate: None,
            schema: None,
        }
    }
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RequestReceipt {
    #[serde(with = "binary_payload")]
    pub payload: Vec<u8>,
    pub result: BatchResult,
}
pub(super) type RequestReceipts = BTreeMap<String, RequestReceipt>;

mod binary_payload {
    pub fn serialize<S: serde::Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        struct Bytes;
        impl<'de> serde::de::Visitor<'de> for Bytes {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("binary canonical request payload")
            }
            fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
                Ok(bytes.to_vec())
            }
            fn visit_byte_buf<E: serde::de::Error>(self, bytes: Vec<u8>) -> Result<Self::Value, E> {
                Ok(bytes)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut bytes = Vec::new();
                while let Some(byte) = seq.next_element::<u8>()? {
                    bytes.push(byte);
                }
                Ok(bytes)
            }
        }
        deserializer.deserialize_byte_buf(Bytes)
    }
}

pub(super) fn deserialize_catalog<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<RequestReceipts, D::Error> {
    struct Catalog;
    impl<'de> serde::de::Visitor<'de> for Catalog {
        type Value = RequestReceipts;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("unique request keys and typed receipts")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut result = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, RequestReceipt>()? {
                if result.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate request ID in baseline"));
                }
            }
            Ok(result)
        }
    }
    deserializer.deserialize_map(Catalog)
}

pub(super) fn validate_key(id: &str) -> GraphResult<()> {
    if id.is_empty() {
        return Err(invalid("request ID must not be empty"));
    }
    Ok(())
}
pub(super) fn payload(
    batch: &StoredBatch,
    message: &str,
    author: &str,
    schema: Option<&GraphSchema>,
) -> GraphResult<Vec<u8>> {
    // Stable columns and lossless value tags preserve width, signed zero/NaN bits,
    // explicit times and ordered operations. Engine clocks/head are not caller payload.
    let mut bytes = Vec::new();
    ciborium::ser::into_writer(&(1u8, batch, message, author, schema), &mut bytes)
        .map_err(invalid)?;
    Ok(bytes)
}
pub(super) fn validate_catalog(requests: &RequestReceipts, graph: &Graph) -> GraphResult<()> {
    for (id, receipt) in requests {
        validate_key(id)?;
        let mut cursor = Cursor::new(&receipt.payload);
        let (version, batch, message, author, schema): (
            u8,
            StoredBatch,
            String,
            String,
            Option<GraphSchema>,
        ) = ciborium::de::from_reader(&mut cursor).map_err(invalid)?;
        if cursor.position() != receipt.payload.len() as u64
            || version != 1
            || payload(&batch, &message, &author, schema.as_ref())? != receipt.payload
            || receipt.result.added_nodes.len() != batch.add_nodes
            || receipt.result.added_edges.len() != batch.add_edges.len()
            || receipt
                .result
                .added_nodes
                .windows(2)
                .any(|p| p[0].checked_add(1) != Some(p[1]))
            || receipt
                .result
                .added_edges
                .windows(2)
                .any(|p| p[0].checked_add(1) != Some(p[1]))
        {
            return Err(invalid("invalid request receipt"));
        }
        graph
            .validate_issued_batch_result(&receipt.result)
            .map_err(invalid)?;
        batch.decode()?;
    }
    Ok(())
}
impl DurableGraph {
    /// Publish a keyed batch once, or return its original IDs/state without a write.
    /// Expected head/branch/schema apply to first execution. Receipt reads require
    /// the same owner incarnation when a coordinate is supplied, but permit its
    /// old head/branch. Explicit per-call policy is part of request identity.
    pub fn apply_batch_request(
        &mut self,
        batch: GraphBatch,
        expected_state: StateId,
        message: String,
        author: String,
        request: BatchRequest<'_>,
    ) -> GraphResult<BatchResult> {
        self.ready()?;
        validate_key(request.id)?;
        if let Some(coordinate) = request.coordinate {
            self.graph.validate_write_coordinate_owner(coordinate)?;
        }
        let stored = StoredBatch::encode(&batch)?;
        let identity = payload(&stored, &message, &author, request.schema)?;
        if let Some(receipt) = self.requests.get(request.id) {
            if receipt.payload != identity {
                return Err(invalid("request ID reused with different contents"));
            }
            return Ok(receipt.result.clone());
        }
        if let Some(coordinate) = request.coordinate {
            self.graph.validate_write_coordinate(coordinate)?;
        }
        let prepared = self.graph.prepare_publication_with_additional_schema(
            batch,
            expected_state,
            self.schema.as_ref(),
            request.schema,
        )?;
        self.execute_prepared_batch_with_sources(
            prepared,
            (stored, Vec::new(), Some((request.id.to_owned(), identity))),
            expected_state,
            message,
            author,
            request.schema,
        )
    }

    /// Explicitly end a key's retry guarantee. Graph history is unchanged; a later
    /// reuse can execute anew. Physical old frames disappear on storage checkpoint.
    pub fn forget_request(&mut self, id: &str, expected_state: StateId) -> GraphResult<bool> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        validate_key(id)?;
        if !self.requests.contains_key(id) {
            return Ok(false);
        }
        self.append(Record::ForgetRequest { id: id.into() })?;
        self.requests.remove(id);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AttrValue, BatchNodeRef as N};
    fn batch() -> GraphBatch {
        GraphBatch {
            add_nodes: 1,
            ..Default::default()
        }
    }
    fn send(
        store: &mut DurableGraph,
        key: &str,
        batch: GraphBatch,
        head: StateId,
    ) -> GraphResult<BatchResult> {
        store.apply_batch_request(
            batch,
            head,
            "request".into(),
            "test".into(),
            BatchRequest::new(key),
        )
    }
    #[test]
    fn retries_return_original_result_after_other_writes_without_bytes_ids_or_history() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.ggj");
        let mut s = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let old = s.graph.write_coordinate();
        let first = send(&mut s, "one", batch(), 0).unwrap();
        let second = send(&mut s, "two", batch(), first.state_id).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let result = s
            .apply_batch_request(
                batch(),
                0,
                "request".into(),
                "test".into(),
                BatchRequest {
                    id: "one",
                    coordinate: Some(&old),
                    schema: None,
                },
            )
            .unwrap();
        assert_eq!(result, first);
        assert_eq!(s.graph.current_state_id(), second.state_id);
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert!(send(
            &mut s,
            "one",
            GraphBatch {
                add_nodes: 2,
                ..Default::default()
            },
            0
        )
        .is_err());
        assert!(s
            .apply_batch_request(
                batch(),
                second.state_id,
                "request".into(),
                "test".into(),
                BatchRequest {
                    id: "new",
                    coordinate: Some(&old),
                    schema: None
                }
            )
            .is_err());
        let foreign = Graph::new().write_coordinate();
        assert!(s
            .apply_batch_request(
                batch(),
                0,
                "request".into(),
                "test".into(),
                BatchRequest {
                    id: "one",
                    coordinate: Some(&foreign),
                    schema: None
                }
            )
            .is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        drop(s);
        let mut s = DurableGraph::open(&path).unwrap();
        assert_eq!(send(&mut s, "one", batch(), u64::MAX).unwrap(), first);
        let next = send(&mut s, "next", batch(), second.state_id).unwrap();
        assert_eq!(next.added_nodes, vec![2]);
    }
    #[test]
    fn identity_uses_logical_tags_float_bits_policy_and_ordered_contents() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.ggj");
        let mut s = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let mut b = batch();
        b.effective_at = Some(-7);
        b.node_attrs
            .insert("a".into(), vec![(N::Added(0), AttrValue::Float64(-0.0))]);
        b.node_attrs.insert(
            "b".into(),
            vec![(
                N::Added(0),
                AttrValue::Float64(f64::from_bits(0x7ff8000000000017)),
            )],
        );
        let first = send(&mut s, "bits", b.clone(), 0).unwrap();
        let mut reordered = b.clone();
        let mut columns: Vec<_> = b.node_attrs.iter().collect();
        columns.reverse();
        reordered.node_attrs = columns
            .into_iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(send(&mut s, "bits", reordered, 0).unwrap(), first);
        let bytes = std::fs::read(&path).unwrap();
        for value in [
            AttrValue::Float64(0.0),
            AttrValue::Float(-0.0),
            AttrValue::Null,
        ] {
            let mut changed = b.clone();
            changed
                .node_attrs
                .insert("a".into(), vec![(N::Added(0), value)]);
            assert!(send(&mut s, "bits", changed, first.state_id).is_err());
        }
        assert!(s
            .apply_batch_request(
                b.clone(),
                0,
                "changed".into(),
                "test".into(),
                BatchRequest::new("bits")
            )
            .is_err());
        assert!(s
            .apply_batch_request(
                b.clone(),
                0,
                "request".into(),
                "other".into(),
                BatchRequest::new("bits")
            )
            .is_err());
        let policy = GraphSchema::default();
        assert!(s
            .apply_batch_request(
                b,
                0,
                "request".into(),
                "test".into(),
                BatchRequest {
                    id: "bits",
                    coordinate: None,
                    schema: Some(&policy)
                }
            )
            .is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }
    #[test]
    fn failed_preparation_or_append_does_not_reserve_request_keys() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("r.ggj");
            let mut s = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert!(send(&mut s, "", batch(), 0).is_err());
            let bad = GraphBatch {
                remove_nodes: vec![N::Existing(99)],
                ..Default::default()
            };
            assert!(send(&mut s, "key", bad, 0).is_err());
            s.failure = Some(failure);
            assert!(send(&mut s, "key", batch(), 0).is_err());
            assert!(s.requests.is_empty());
            assert_eq!(s.graph.current_state_id(), 0);
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            s.failure = None;
            let r = send(
                &mut s,
                "key",
                GraphBatch {
                    add_nodes: 2,
                    ..Default::default()
                },
                0,
            )
            .unwrap();
            assert_eq!(r.added_nodes, vec![0, 1]);
        }
    }
    #[test]
    fn uncertain_synced_append_recovers_operation_and_receipt_together() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.ggj");
        let mut s = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        s.failure = Some(Failure::Rollback);
        assert!(send(&mut s, "key", batch(), 0).is_err());
        assert!(s.graph().is_err());
        drop(s);
        let mut s = DurableGraph::open(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let r = send(&mut s, "key", batch(), 0).unwrap();
        assert_eq!(r.added_nodes, vec![0]);
        assert_eq!(r.state_id, 1);
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }
    #[test]
    fn every_truncated_final_frame_recovers_neither_partial_effect_nor_receipt() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.ggj");
        let mut s = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let start = std::fs::metadata(&path).unwrap().len() as usize;
        let first = send(&mut s, "key", batch(), 0).unwrap();
        drop(s);
        let complete = std::fs::read(&path).unwrap();
        for length in [
            start,
            start + 1,
            start + HEADER_SIZE - 1,
            start + HEADER_SIZE,
            complete.len() - 1,
            complete.len(),
        ] {
            let p = dir.path().join(format!("cut-{length}.ggj"));
            std::fs::write(&p, &complete[..length]).unwrap();
            let mut s = DurableGraph::open(&p).unwrap();
            let r = send(&mut s, "key", batch(), 0).unwrap();
            assert_eq!(r, first);
            assert_eq!(s.graph.node_count(), 1);
        }
    }
    #[cfg(unix)]
    #[test]
    fn receipts_survive_checkpoint_compaction_backup_and_explicit_forget() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.ggj");
        let mut s = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let r = send(&mut s, "key", batch(), 0).unwrap();
        s.checkpoint_storage(r.state_id).unwrap();
        s.compact_storage(r.state_id).unwrap();
        s.verify_storage().unwrap();
        let backup = dir.path().join("backup.ggj");
        s.backup(&backup).unwrap();
        drop(s);
        for p in [&path, &backup] {
            let mut s = DurableGraph::open(p).unwrap();
            assert_eq!(send(&mut s, "key", batch(), 0).unwrap(), r);
            assert!(s.forget_request("key", r.state_id).unwrap());
            assert!(!s.forget_request("key", r.state_id).unwrap());
            s.checkpoint_storage(r.state_id).unwrap();
            drop(s);
            let mut s = DurableGraph::open(p).unwrap();
            let next = send(&mut s, "key", batch(), r.state_id).unwrap();
            assert_eq!(next.added_nodes, vec![1]);
        }
    }
    #[cfg(unix)]
    #[test]
    fn receipt_is_graph_wide_and_does_not_pin_deleted_branch_state_or_entities() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.ggj");
        let mut s = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        s.create_branch("dead".into(), 0).unwrap();
        s.checkout_branch("dead".into(), 0).unwrap();
        let r = send(&mut s, "key", batch(), 0).unwrap();
        s.checkout_branch("main".into(), r.state_id).unwrap();
        s.prune_branch("dead".into(), 0).unwrap();
        s.purge_unreferenced(0).unwrap();
        assert!(s.graph.snapshot_at_commit(r.state_id).is_err());
        assert_eq!(send(&mut s, "key", batch(), 0).unwrap(), r);
        assert_eq!(s.graph.current_state_id(), 0);
        drop(s);
        let mut s = DurableGraph::open(&path).unwrap();
        assert_eq!(send(&mut s, "key", batch(), 0).unwrap(), r);
    }
}

#[cfg(test)]
mod catalog_validation_tests {
    use super::*;
    #[test]
    fn duplicate_keys_noncanonical_payloads_and_unissued_result_ids_reject() {
        let mut graph = Graph::new();
        graph.add_node().unwrap();
        let batch = StoredBatch::encode(&GraphBatch {
            add_nodes: 1,
            ..Default::default()
        })
        .unwrap();
        let receipt = RequestReceipt {
            payload: payload(&batch, "m", "a", None).unwrap(),
            result: BatchResult {
                state_id: 1,
                added_nodes: vec![0],
                added_edges: vec![],
            },
        };
        let mut catalog = BTreeMap::from([("key".to_owned(), receipt.clone())]);
        assert!(validate_catalog(&catalog, &graph).is_ok());
        let one = serde_json::to_string(&receipt).unwrap();
        #[derive(Deserialize)]
        struct Catalog(#[serde(deserialize_with = "deserialize_catalog")] RequestReceipts);
        let good: Catalog = serde_json::from_str(&format!("{{\"key\":{one}}}")).unwrap();
        assert_eq!(good.0.len(), 1);
        assert!(
            serde_json::from_str::<Catalog>(&format!("{{\"key\":{one},\"key\":{one}}}")).is_err()
        );
        catalog.get_mut("key").unwrap().payload.push(0);
        assert!(validate_catalog(&catalog, &graph).is_err());
        catalog.insert("key".into(), receipt);
        catalog.get_mut("key").unwrap().result.state_id = u64::MAX;
        assert!(validate_catalog(&catalog, &graph).is_err());
        catalog.get_mut("key").unwrap().result.state_id = 1;
        catalog.get_mut("key").unwrap().result.added_nodes = vec![99];
        assert!(validate_catalog(&catalog, &graph).is_err());
    }
}

#[cfg(test)]
mod bulk_receipt_tests {
    use super::*;
    #[cfg(unix)]
    #[test]
    fn checkpoint_reopens_receipt_payload_larger_than_decoder_scratch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bulk.ggj");
        let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let mut batch = GraphBatch {
            add_nodes: 1000,
            ..Default::default()
        };
        batch.node_attrs.insert(
            "text".into(),
            (0..1000)
                .map(|i| {
                    (
                        crate::BatchNodeRef::Added(i),
                        crate::AttrValue::Text("payload".repeat(20)),
                    )
                })
                .collect(),
        );
        let result = store
            .apply_batch_request(
                batch.clone(),
                0,
                "m".into(),
                "a".into(),
                BatchRequest::new("bulk"),
            )
            .unwrap();
        assert!(store.requests["bulk"].payload.len() > 65536);
        store.checkpoint_storage(result.state_id).unwrap();
        drop(store);
        let mut store = DurableGraph::open(&path).unwrap();
        assert_eq!(
            store
                .apply_batch_request(batch, 0, "m".into(), "a".into(), BatchRequest::new("bulk"))
                .unwrap(),
            result
        );
        store.verify_storage().unwrap();
    }
}
