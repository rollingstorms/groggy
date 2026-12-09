//! Persistent logical source identity, separate from physical write authority.
use super::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// Persistent namespace for allocation identities. Full retained restoration keeps
/// it; a newly materialized graph receives a new namespace. It grants no writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceId([u8; 16]);
impl SourceId {
    pub(crate) fn new() -> Self {
        Self(*uuid::Uuid::new_v4().as_bytes())
    }
    /// Parse a non-nil UUID, normalizing its textual representation.
    pub fn parse(value: &str) -> GraphResult<Self> {
        let id = uuid::Uuid::parse_str(value)
            .map_err(|_| GraphError::InvalidInput("Invalid source UUID".into()))?;
        if id.is_nil() {
            return Err(GraphError::InvalidInput(
                "Source UUID must not be nil".into(),
            ));
        }
        Ok(Self(*id.as_bytes()))
    }
}
impl fmt::Display for SourceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        uuid::Uuid::from_bytes(self.0).fmt(f)
    }
}
impl Serialize for SourceId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}
impl<'de> Deserialize<'de> for SourceId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

/// Stable allocated fact identity, independent of display names and version pins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactIdentity {
    pub source: SourceId,
    pub entity: ExternalEntityRef,
}
impl Graph {
    /// Logical source namespace; None denotes legacy unqualified storage.
    pub fn source_id(&self) -> Option<SourceId> {
        self.identities.source_id
    }
    /// Explicitly qualify a legacy owner. Existing identity is never replaced.
    /// This metadata change creates no graph delta or checkpoint.
    pub fn initialize_source_identity(&mut self) -> SourceId {
        if let Some(id) = self.source_id() {
            return id;
        }
        let id = SourceId::new();
        self.install_source_identity(Some(id));
        id
    }
    pub(crate) fn install_source_identity(&mut self, source: Option<SourceId>) {
        self.identities.source_id = source;
        self.space.invalidate_current_read();
    }
    /// Resolve retained allocation identity, including inactive entities. Values
    /// still require a selected historical view; purged/unallocated IDs reject.
    pub fn fact_identity(&self, entity: ExternalEntityRef) -> GraphResult<FactIdentity> {
        let pool = self.pool.borrow();
        let allocated = match entity {
            ExternalEntityRef::Node(id) => pool.is_node_allocated(id),
            ExternalEntityRef::Edge(id) => pool.is_edge_allocated(id),
        };
        if !allocated {
            return Err(GraphError::InvalidInput(
                "Fact ID is not allocated in this source".into(),
            ));
        }
        qualified(self.source_id(), entity)
    }
}
fn qualified(source: Option<SourceId>, entity: ExternalEntityRef) -> GraphResult<FactIdentity> {
    Ok(FactIdentity {
        source: source.ok_or_else(|| {
            GraphError::InvalidInput(
                "Source identity is unqualified; initialize it explicitly on its graph owner"
                    .into(),
            )
        })?,
        entity,
    })
}
impl crate::GraphView {
    /// Namespace of this exact immutable source, not its destination owner.
    pub fn source_id(&self) -> Option<SourceId> {
        self.read_state().source_id()
    }
    /// Resolve identity only within this view's selected membership. This does
    /// not consult a live owner, infer legacy identity or grant write authority.
    pub fn fact_identity(&self, entity: ExternalEntityRef) -> GraphResult<FactIdentity> {
        let contains = match entity {
            ExternalEntityRef::Node(id) => self.nodes().contains(&id),
            ExternalEntityRef::Edge(id) => self.edges().contains(&id),
        };
        if !contains {
            return Err(GraphError::InvalidInput(
                "Fact ID is outside this source selection".into(),
            ));
        }
        qualified(self.source_id(), entity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_snapshot_and_malformed_serialized_source_cannot_infer_identity() {
        let mut snapshot = crate::state::GraphSnapshot::empty(0);
        snapshot.active_nodes = vec![0];
        let state = crate::state::PinnedReadState::from_snapshot(snapshot).unwrap();
        let view = crate::GraphView::all(state);
        assert_eq!(view.source_id(), None);
        assert!(view.fact_identity(ExternalEntityRef::Node(0)).is_err());
        for value in [
            "null",
            "7",
            "\"bad\"",
            "\"00000000-0000-0000-0000-000000000000\"",
        ] {
            assert!(serde_json::from_str::<SourceId>(value).is_err());
        }
        let id = SourceId::new();
        assert_eq!(
            serde_json::from_str::<SourceId>(&serde_json::to_string(&id).unwrap()).unwrap(),
            id
        );
    }
}
