//! Explicit owned storage capture, separate from ordinary immutable read pins.
use super::*;
use crate::state::PinnedReadState;

#[derive(Debug)]
pub(crate) struct SnapshotMaterialization {
    config: GraphConfig,
    allocation: (usize, usize),
    owned: Option<OwnedContents>,
}
#[derive(Debug)]
struct OwnedContents {
    pool: GraphPool,
    history: HistoryForest,
    identities: ExternalIdentityIndex,
    branch: String,
    automatic_publication: bool,
}
impl SnapshotMaterialization {
    pub(crate) fn is_owned(&self) -> bool {
        self.owned.is_some()
    }
    pub(crate) fn configuration(&self) -> &GraphConfig {
        &self.config
    }

    pub(crate) fn materialize_selection(&self, state: &PinnedReadState) -> GraphResult<Graph> {
        let mut graph = Graph::with_config_manual(self.config.clone())?;
        {
            let mut pool = graph.pool.borrow_mut();
            pool.install_snapshot_groups(state.groups().clone());
            pool.preserve_allocation(self.allocation.0, self.allocation.1);
        }
        // This preserves the legacy manual selection container contract. Full
        // original history/raw storage and publishing require an owned capture.
        graph.reset_to_snapshot(state.snapshot().clone())?;
        graph.seed_selected_import()?;
        Ok(graph)
    }

    pub(crate) fn restore_owned(&self, state: &PinnedReadState) -> GraphResult<Graph> {
        let owned = self.owned.as_ref().ok_or_else(|| {
            GraphError::InvalidInput(
                "to_graph requires an owned snapshot; capture with owned=True".into(),
            )
        })?;
        let mut graph = Graph::with_config_manual(self.config.clone())?;
        graph.pool = Arc::new(OwnerCell::new(owned.pool.clone()));
        graph.history = owned.history.detached_copy();
        graph.identities = owned.identities.clone();
        graph.current_branch = owned.branch.clone();
        graph.current_commit = state.snapshot().state_id;
        // Selecting an older state retargets only the copy's selected branch.
        // Other branches, all retained versions and allocation reservations survive.
        graph
            .history
            .update_branch_head(&graph.current_branch, graph.current_commit)?;
        graph.install_recorded_snapshot(state.snapshot().clone())?;
        graph.automatic_publication = owned.automatic_publication;
        Ok(graph)
    }
}
impl Graph {
    pub(super) fn snapshot_materialization(&self, owned: bool) -> Arc<SnapshotMaterialization> {
        let pool = self.pool.borrow();
        let stats = pool.statistics();
        Arc::new(SnapshotMaterialization {
            config: self.config.clone(),
            allocation: (stats.node_count, stats.edge_count),
            owned: owned.then(|| OwnedContents {
                pool: pool.clone(),
                history: self.history.detached_copy(),
                identities: self.identities.clone(),
                branch: self.current_branch.clone(),
                automatic_publication: self.automatic_publication,
            }),
        })
    }

    /// Capture a recorded state plus all currently retained backing storage,
    /// history, configuration and allocation/identity reservations. Explicitly
    /// copies the pool; ordinary read snapshots never pay this cost.
    pub fn owned_snapshot_at_commit(&self, state: StateId) -> GraphResult<TemporalSnapshot> {
        self.validate_write_head(self.current_state_id())?;
        Ok(self
            .snapshot_at_commit(state)?
            .with_materialization(self.snapshot_materialization(true)))
    }

    /// Full owned capture selected by recorded timestamp (Unix seconds).
    pub fn owned_snapshot_at_timestamp(&self, timestamp: u64) -> GraphResult<TemporalSnapshot> {
        self.validate_write_head(self.current_state_id())?;
        Ok(self
            .snapshot_at_timestamp(timestamp)?
            .with_materialization(self.snapshot_materialization(true)))
    }
}

/// Captured accepted history and ordinary snapshot materialization authority.
/// This contains no writable graph, raw pool copy or mutable history registry.
#[derive(Debug)]
pub(crate) struct RetainedTemporalRead {
    records: crate::state::history::RetainedRecords,
    head: StateId,
    groups: Arc<
        std::collections::HashMap<
            crate::types::SubgraphId,
            crate::storage::retained_group::RetainedGroup,
        >,
    >,
    materialization: Arc<SnapshotMaterialization>,
    source_id: Option<SourceId>,
}
impl RetainedTemporalRead {
    pub(crate) fn head(&self) -> StateId {
        self.head
    }
    pub(crate) fn snapshot(&self, state: StateId) -> GraphResult<TemporalSnapshot> {
        let commit = self.records.get(state)?;
        Ok(TemporalSnapshot::from_components(
            commit,
            self.records.prepare(state)?.execute()?,
            self.records.identity.clone(),
        )?
        .with_groups(self.groups.clone())
        .with_source_id(self.source_id)
        .with_materialization(self.materialization.clone()))
    }
    pub(crate) fn at_timestamp(&self, timestamp: u64) -> GraphResult<TemporalSnapshot> {
        let plan = self.records.prepare(self.head)?;
        let state = plan
            .commits()
            .iter()
            .filter(|c| c.timestamp <= timestamp)
            .max_by_key(|c| (c.timestamp, c.id))
            .map(|c| c.id)
            .ok_or_else(|| {
                GraphError::InvalidInput(format!(
                    "No commit found at or before timestamp {timestamp} on the selected lineage"
                ))
            })?;
        self.snapshot(state)
    }
    pub(crate) fn owns_snapshot(&self, snapshot: &TemporalSnapshot) -> bool {
        snapshot.belongs_to_identity(&self.records.identity)
    }
    pub(crate) fn owns_index(&self, index: &crate::temporal::TemporalIndex, head: StateId) -> bool {
        index.matches_identity(&self.records.identity, head)
    }
    pub(crate) fn index(
        &self,
        head: StateId,
        cancelled: impl Fn() -> bool,
    ) -> GraphResult<crate::temporal::TemporalIndex> {
        crate::temporal::TemporalIndex::from_records(&self.records, head, cancelled)
    }
}
impl Graph {
    pub(crate) fn capture_temporal_read(&self) -> RetainedTemporalRead {
        RetainedTemporalRead {
            records: self.history.capture_retained_records(),
            head: self.current_state_id(),
            groups: self.pool.borrow().retained_groups(),
            materialization: self.snapshot_materialization(false),
            source_id: self.source_id(),
        }
    }
}

#[cfg(test)]
mod retained_temporal_tests {
    use super::*;
    #[test]
    fn detached_recorded_capture_preserves_groups_configuration_and_materialization() {
        let mut graph = Graph::new_manual();
        graph.add_nodes(2).unwrap();
        let edge = graph.add_edge(0, 1).unwrap();
        graph.commit("source".into(), "test".into()).unwrap();
        let source = graph.read_view().unwrap();
        let group = graph.retain_group(&source, "group".into()).unwrap();
        assert_eq!(source.edge_ids(), vec![edge]);
        let meta = graph.create_meta_node(group).unwrap();
        let first = graph.commit("group".into(), "test".into()).unwrap();
        let expected = graph.snapshot_at_commit(first).unwrap();
        let captured = graph.capture_temporal_read();
        let foreign = graph.history.detached_copy();
        let foreign_snapshot = TemporalSnapshot::at_commit(&foreign, first).unwrap();
        assert!(!captured.owns_snapshot(&foreign_snapshot));
        drop(graph);
        let snapshot = std::thread::spawn(move || captured.snapshot(first))
            .join()
            .unwrap()
            .unwrap();
        assert!(snapshot.same_history(&expected));
        assert!(!snapshot.is_owned());
        assert_eq!(
            serde_json::to_value(snapshot.configuration()).unwrap(),
            serde_json::to_value(expected.configuration()).unwrap()
        );
        assert!(snapshot.to_graph().is_err());
        assert_eq!(
            snapshot.node_attr(meta, &"contains_subgraph".into()),
            Some(AttrValue::SubgraphRef(group))
        );
        let materialized = snapshot.as_subgraph().unwrap();
        assert_eq!(
            materialized
                .graph()
                .borrow()
                .pool()
                .get_subgraph(group)
                .unwrap()
                .0,
            [0, 1].into()
        );
    }

    #[test]
    fn detached_timestamp_selection_stays_on_captured_owner_head_not_new_sibling() {
        let mut graph = Graph::new();
        graph.insert_nodes(1).unwrap();
        let root = graph.current_state_id();
        graph.create_branch("side".into()).unwrap();
        graph
            .set_node_attr(0, "value".into(), AttrValue::Int(2))
            .unwrap();
        let main = graph.current_state_id();
        graph.checkout_branch("side".into()).unwrap();
        graph
            .set_node_attr(0, "value".into(), AttrValue::Int(3))
            .unwrap();
        let side = graph.current_state_id();
        graph.checkout_branch("main".into()).unwrap();
        let captured = graph.capture_temporal_read();
        assert_eq!(
            captured.at_timestamp(u64::MAX).unwrap().lineage().commit_id,
            main
        );
        assert_eq!(
            captured
                .snapshot(side)
                .unwrap()
                .node_attr(0, &"value".into()),
            Some(AttrValue::Int(3))
        );
        let index = captured.index(main, || false).unwrap();
        assert!(index.validate_state(root).is_ok());
        assert!(index.validate_state(side).is_err());
        assert!(captured.owns_index(&index, main));
        assert!(!captured.owns_index(&index, side));
        assert!(!captured.owns_index(&Graph::new().build_temporal_index().unwrap(), main));
        assert!(captured.index(main, || true).is_err());
    }
}
