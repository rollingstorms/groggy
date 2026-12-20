//! Immutable group revisions and explicit portable source payloads.
use super::value_codec::{self, StoredValue};
use crate::{
    state::{GraphSnapshot, PinnedReadState},
    types::{GraphType, SubgraphId},
    AttrValue, GraphError, GraphResult, GraphView,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io::Write,
    sync::Arc,
};
#[derive(Debug, Clone)]
pub struct RetainedGroup {
    pub(crate) kind: String,
    pub(crate) view: GraphView,
    id: SubgraphId,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupDocument<T = StoredValue> {
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_id: Option<crate::SourceId>,
    kind: String,
    state_id: u64,
    graph_type: GraphType,
    read_time: Option<crate::state::effective_read::ReadTime>,
    #[serde(default)]
    aliases: BTreeMap<SubgraphId, SubgraphId>,
    nodes: Vec<usize>,
    edges: BTreeMap<usize, (usize, usize)>,
    node_attributes: BTreeMap<usize, BTreeMap<String, T>>,
    edge_attributes: BTreeMap<usize, BTreeMap<String, T>>,
}
/// Reference tags are accepted only inside formats that carry their source groups.
pub(crate) fn encode(value: &AttrValue) -> GraphResult<Value> {
    if let AttrValue::SubgraphRef(id) = value {
        return Ok(serde_json::json!({"type":"subgraph_ref","value":id}));
    }
    super::value_codec::encode(value)
}
pub(crate) fn decode(value: Value) -> GraphResult<AttrValue> {
    if value.get("type").and_then(Value::as_str) == Some("subgraph_ref") {
        if value.as_object().is_none_or(|o| o.len() != 2) {
            return Err(invalid("Malformed group reference"));
        }
        let id = value
            .get("value")
            .and_then(Value::as_u64)
            .and_then(|id| usize::try_from(id).ok())
            .ok_or_else(|| invalid("Invalid group reference ID"))?;
        return Ok(AttrValue::SubgraphRef(id));
    }
    super::value_codec::decode(value)
}
fn invalid(message: &str) -> GraphError {
    GraphError::InvalidInput(message.into())
}
pub(crate) fn references(snapshot: &GraphSnapshot) -> HashSet<SubgraphId> {
    snapshot
        .node_attributes
        .values()
        .chain(snapshot.edge_attributes.values())
        .flat_map(|row| row.values())
        .filter_map(|value| {
            if let AttrValue::SubgraphRef(id) = value {
                Some(*id)
            } else {
                None
            }
        })
        .collect()
}
type EncodedAttributes<T = StoredValue> = BTreeMap<usize, BTreeMap<String, T>>;
fn encode_attrs<T>(
    values: HashMap<usize, HashMap<String, AttrValue>>,
    encode: fn(AttrValue) -> GraphResult<T>,
) -> GraphResult<EncodedAttributes<T>> {
    values
        .into_iter()
        .map(|(id, row)| {
            let row = row
                .into_iter()
                .map(|(name, value)| Ok((name, encode(value)?)))
                .collect::<GraphResult<_>>()?;
            Ok((id, row))
        })
        .collect()
}
fn decode_attrs(
    values: EncodedAttributes,
) -> GraphResult<HashMap<usize, HashMap<String, AttrValue>>> {
    values
        .into_iter()
        .map(|(id, row)| {
            let row = row
                .into_iter()
                .map(|(name, value)| Ok((name, value_codec::restore_retained(value)?)))
                .collect::<GraphResult<_>>()?;
            Ok((id, row))
        })
        .collect()
}
/// Only the current property's legacy object is materialized. JSON object key
/// order is part of the persisted content-ID contract, including temporal parts.
struct IdentityValue(AttrValue);
impl Serialize for IdentityValue {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        encode(&self.0)
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}
struct IdentityHasher(xxhash_rust::xxh3::Xxh3);
impl Write for IdentityHasher {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl RetainedGroup {
    /// Normalize a frozen selection without retaining its full parent graph.
    pub fn new(view: GraphView, kind: String) -> GraphResult<Self> {
        let snapshot = view.to_snapshot();
        let mut groups = HashMap::new();
        for id in references(&snapshot) {
            let group =
                view.read_state().groups().get(&id).ok_or_else(|| {
                    invalid("Retained group needs frozen nested source revisions")
                })?;
            groups.insert(id, group.clone());
        }
        // Store only selected rows and directly referenced groups, without retaining
        // the full parent graph or granting writeback authority to a group revision.
        let mut state = PinnedReadState::from_snapshot(snapshot)?
            .with_groups(Arc::new(groups))
            .with_source_id(view.source_id());
        if let Some(time) = view.read_state().read_time() {
            state = state.with_read_time(time.clone());
        }
        let mut group = Self {
            kind,
            view: GraphView::all(state),
            id: 0,
        };
        // Preserve legacy JSON bytes, including property-object key ordering,
        // without retaining a whole JSON value tree or encoded byte buffer.
        let document = group.document_with(|value| Ok(IdentityValue(value)))?;
        let mut writer = IdentityHasher(xxhash_rust::xxh3::Xxh3::new());
        {
            // JSON emits many tiny tokens; bound buffering independently of source size.
            let mut buffered = std::io::BufWriter::with_capacity(8192, &mut writer);
            serde_json::to_writer(&mut buffered, &document)
                .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
            buffered
                .flush()
                .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
        }
        group.id = usize::try_from(writer.0.digest())
            .map_err(|_| invalid("Group reference exceeds platform ID width"))?;
        Ok(group)
    }
    /// Freeze a source for first-class evidence. Opaque legacy sources require
    /// explicit owner qualification, including any nested source revisions.
    pub fn for_evidence(view: GraphView) -> GraphResult<Self> {
        let source = Self::new(view, "evidence".into())?;
        source.validate_qualified_sources()?;
        Ok(source)
    }
    pub(crate) fn validate_qualified_sources(&self) -> GraphResult<()> {
        let mut pending = vec![self];
        let mut seen = HashSet::new();
        while let Some(source) = pending.pop() {
            if !seen.insert(source.id()) {
                continue;
            }
            if source.view.source_id().is_none() {
                return Err(invalid(
                    "Evidence creation requires qualified source revisions",
                ));
            }
            pending.extend(source.view.read_state().groups().values());
        }
        Ok(())
    }
    /// Content-addressed revision ID.
    pub fn id(&self) -> SubgraphId {
        self.id
    }
    pub(crate) fn same_content(&self, other: &Self) -> GraphResult<bool> {
        Ok(self.document()? == other.document()?)
    }
    pub(crate) fn document(&self) -> GraphResult<GroupDocument> {
        self.document_with(|value| value_codec::capture_retained(&value))
    }
    fn document_with<T>(
        &self,
        encode: fn(AttrValue) -> GraphResult<T>,
    ) -> GraphResult<GroupDocument<T>> {
        let snapshot = self.view.to_snapshot();
        Ok(GroupDocument {
            version: if self.view.source_id().is_some() {
                2
            } else {
                1
            },
            source_id: self.view.source_id(),
            kind: self.kind.clone(),
            state_id: snapshot.state_id,
            graph_type: snapshot.graph_type,
            read_time: self.view.read_state().read_time().cloned(),
            aliases: self
                .view
                .read_state()
                .groups()
                .iter()
                .filter_map(|(&id, group)| (id != group.id()).then_some((id, group.id())))
                .collect(),
            nodes: snapshot.active_nodes,
            edges: snapshot.edges.into_iter().collect(),
            node_attributes: encode_attrs(snapshot.node_attributes, encode)?,
            edge_attributes: encode_attrs(snapshot.edge_attributes, encode)?,
        })
    }
}
impl GroupDocument {
    pub(crate) fn has_source_identity(&self) -> bool {
        self.source_id.is_some()
    }

    pub(crate) fn restore(
        self,
        available: &HashMap<SubgraphId, RetainedGroup>,
    ) -> GraphResult<RetainedGroup> {
        if !matches!(self.version, 1 | 2)
            || (self.version == 1 && self.source_id.is_some())
            || (self.version == 2 && self.source_id.is_none())
        {
            return Err(invalid("Unsupported retained group format version"));
        }
        let snapshot = GraphSnapshot {
            graph_type: self.graph_type,
            state_id: self.state_id,
            active_nodes: self.nodes,
            edges: self.edges.into_iter().collect(),
            node_attributes: decode_attrs(self.node_attributes)?,
            edge_attributes: decode_attrs(self.edge_attributes)?,
        };
        let node_ids: HashSet<_> = snapshot.active_nodes.iter().copied().collect();
        if snapshot
            .node_attributes
            .keys()
            .any(|id| !node_ids.contains(id))
            || snapshot
                .edge_attributes
                .keys()
                .any(|id| !snapshot.edges.contains_key(id))
        {
            return Err(invalid("Group attributes contain out-of-scope IDs"));
        }
        let refs = references(&snapshot);
        if self.aliases.keys().any(|id| !refs.contains(id)) {
            return Err(invalid("Unused legacy group source alias"));
        }
        let groups = refs
            .into_iter()
            .map(|id| {
                let canonical = self.aliases.get(&id).copied().unwrap_or(id);
                available
                    .get(&canonical)
                    .cloned()
                    .map(|group| (id, group))
                    .ok_or_else(|| invalid("Missing or cyclic retained group dependency"))
            })
            .collect::<GraphResult<_>>()?;
        let mut state = PinnedReadState::from_snapshot(snapshot)?
            .with_groups(Arc::new(groups))
            .with_source_id(self.source_id);
        if let Some(time) = self.read_time {
            state = state.with_read_time(time);
        }
        RetainedGroup::new(GraphView::all(state), self.kind)
    }
}
/// Dependency order, without recursion or duplicate group payloads.
pub(crate) fn documents(root: &RetainedGroup) -> GraphResult<Vec<(SubgraphId, GroupDocument)>> {
    documents_for_roots(std::iter::once(root))
}
/// Collect a shared dependency closure once, preserving the supplied root order.
pub(crate) fn documents_for_roots<'a>(
    roots: impl IntoIterator<Item = &'a RetainedGroup>,
) -> GraphResult<Vec<(SubgraphId, GroupDocument)>> {
    let mut done = HashSet::new();
    let mut output = Vec::new();
    for root in roots {
        let mut stack = vec![(root.clone(), false)];
        let mut visiting = HashSet::new();
        while let Some((group, expanded)) = stack.pop() {
            let id = group.id();
            if done.contains(&id) {
                continue;
            }
            if expanded {
                visiting.remove(&id);
                done.insert(id);
                output.push((id, group.document()?));
                continue;
            }
            if !visiting.insert(id) {
                return Err(invalid("Cyclic retained group dependency"));
            }
            stack.push((group.clone(), true));
            let mut dependencies: Vec<_> =
                group.view.read_state().groups().values().cloned().collect();
            dependencies.sort_by_key(RetainedGroup::id);
            for child in dependencies.into_iter().rev() {
                if !done.contains(&child.id()) {
                    stack.push((child, false));
                }
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod identity_encoding_tests {
    use super::*;
    use crate::types::{CalendarDate, FixedDuration, UtcInstant};

    #[test]
    fn streamed_identity_matches_legacy_json_bytes_and_one_shot_hash() {
        let mut graph = crate::Graph::new_directed();
        graph.try_add_node().unwrap();
        for (name, value) in [
            ("large", AttrValue::Text("quoted\"\0λ".repeat(64 * 1024))),
            (
                "date",
                AttrValue::Date(CalendarDate::new(2024, 2, 29).unwrap()),
            ),
            (
                "instant",
                AttrValue::UtcInstant(UtcInstant::new(-1, 999_999).unwrap()),
            ),
            (
                "duration",
                AttrValue::Duration(FixedDuration::new(-1, 86_399, 999_999).unwrap()),
            ),
            (
                "vector",
                AttrValue::Float64Vec(vec![-0.0, f64::from_bits(0x7ff8_0000_0000_007b)]),
            ),
        ] {
            graph.set_node_attr(0, name.into(), value).unwrap();
        }
        graph
            .set_node_attr(
                0,
                "vector".into(),
                AttrValue::Float64Vec(
                    (0..8192)
                        .map(|i| f64::from_bits(0x7ff8_0000_0000_0000 + i))
                        .collect(),
                ),
            )
            .unwrap();
        let group = RetainedGroup::new(
            graph.read_view_at(i64::MAX, None).unwrap(),
            "identity".into(),
        )
        .unwrap();
        let legacy = group.document_with(|value| encode(&value)).unwrap();
        let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
        let streamed = group
            .document_with(|value| Ok(IdentityValue(value)))
            .unwrap();
        assert_eq!(serde_json::to_vec(&streamed).unwrap(), legacy_bytes);
        assert_eq!(group.id() as u64, xxhash_rust::xxh3::xxh3_64(&legacy_bytes));
        let mut writer = IdentityHasher(xxhash_rust::xxh3::Xxh3::new());
        for chunk in legacy_bytes.chunks(7) {
            writer.write_all(chunk).unwrap();
        }
        assert_eq!(writer.0.digest(), group.id() as u64);
    }
}

#[cfg(test)]
mod collection_tests {
    use super::*;

    #[test]
    fn shared_sources_emit_once_in_dependency_order_across_roots() {
        let mut leaf_graph = crate::Graph::new();
        leaf_graph.try_add_node().unwrap();
        leaf_graph
            .set_node_attr(0, "value".into(), AttrValue::Text("shared\0λ".into()))
            .unwrap();
        let mut owner = crate::Graph::new();
        let leaf = owner
            .retain_group(&leaf_graph.read_view().unwrap(), "leaf".into())
            .unwrap();
        let mut parents = Vec::new();
        for kind in ["left", "right"] {
            let meta = owner.create_meta_node(leaf).unwrap();
            let view = owner.read_view().unwrap().select_nodes(&[meta]).unwrap();
            parents.push(owner.retain_group(&view, kind.into()).unwrap());
        }
        let top: Vec<_> = parents
            .iter()
            .map(|&id| owner.create_meta_node(id).unwrap())
            .collect();
        let view = owner.read_view().unwrap().select_nodes(&top).unwrap();
        let root = owner.retain_group(&view, "root".into()).unwrap();
        let capture = owner.read_view().unwrap();
        let groups = capture.read_state().groups();
        let roots: Vec<_> = [root, parents[1], leaf, parents[0], root]
            .iter()
            .map(|id| groups.get(id).unwrap())
            .collect();
        let output = documents_for_roots(roots.iter().copied()).unwrap();
        let ids: Vec<_> = output.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids.len(), 4);
        let position = |id| ids.iter().position(|&candidate| candidate == id).unwrap();
        for parent in parents {
            assert!(position(leaf) < position(parent));
            assert!(position(parent) < position(root));
        }
        // Preserve the previous archive collector's first-occurrence ordering
        // and exact document values, even when roots overlap or repeat.
        let mut legacy = Vec::new();
        let mut seen = HashSet::new();
        for group in roots {
            for (id, document) in documents(group).unwrap() {
                if seen.insert(id) {
                    legacy.push((id, document));
                }
            }
        }
        assert_eq!(output, legacy);
        assert!(documents_for_roots(std::iter::empty()).unwrap().is_empty());
    }
}
