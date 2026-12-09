//! Publication policy for fallible ordinary operations and compatibility imports.
#![doc = include_str!("../../../docs/api/native-mutation-defaults.md")]
use super::*;

impl Graph {
    /// Store an already validated edge batch without repeating endpoint checks.
    /// Callers must validate all endpoints (including any prepared new nodes)
    /// before mutation and must have ordinary publication dispatch disabled.
    pub(super) fn store_validated_edges(&mut self, edges: &[(NodeId, NodeId)]) -> Vec<EdgeId> {
        debug_assert!(!self.automatic_publication);
        if edges.is_empty() {
            return Vec::new();
        }

        // Use optimized bulk pool operation
        let edge_ids = self.pool.borrow_mut().add_edges(edges);

        // Use optimized bulk space activation
        self.space.activate_edges(edge_ids.clone());

        // Prepare data for change tracking
        let change_data: Vec<_> = edge_ids
            .iter()
            .zip(edges.iter())
            .map(|(&edge_id, &(source, target))| (edge_id, source, target))
            .collect();

        // Single bulk change tracking update
        self.change_tracker.record_edges_addition(&change_data);

        edge_ids
    }

    /// Explicit alias for the ordinary checked publishing constructor.
    pub fn new_publishing() -> Self {
        Self::new()
    }

    /// Change the policy for fallible ordinary operations. Use new_manual for
    /// deferred construction; add_node/add_nodes always return visible errors.
    /// Changing policy requires a clean state, preventing silent mixed writers.
    pub fn set_automatic_publication(&mut self, enabled: bool) -> GraphResult<()> {
        self.validate_write_head(self.current_state_id())?;
        self.automatic_publication = enabled;
        Ok(())
    }
    /// Whether fallible ordinary mutations publish through the checked coordinator.
    pub fn automatic_publication(&self) -> bool {
        self.automatic_publication
    }

    /// Fallible node-count constructor respecting this graph's publication policy.
    pub fn insert_nodes(&mut self, count: usize) -> GraphResult<Vec<NodeId>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if self.automatic_publication {
            self.try_add_nodes(count)
        } else {
            self.stage_manual_batch(GraphBatch {
                add_nodes: count,
                ..Default::default()
            })
            .map(|(nodes, _)| nodes)
        }
    }

    /// Add nodes with properties, validating all rows before allocating IDs.
    /// Rows preserve input order; manual construction stages one prepared batch.
    pub fn add_nodes_with_attrs(
        &mut self,
        rows: Vec<HashMap<AttrName, AttrValue>>,
    ) -> GraphResult<Vec<NodeId>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if self.automatic_publication {
            return self.writer("groggy").add_nodes_with_attrs(rows);
        }
        self.validate_new_node_attrs(&rows)?;
        self.stage_manual_batch(GraphBatch::from_node_rows(rows))
            .map(|(nodes, _)| nodes)
    }

    /// Create edges with all initial properties in one checked operation.
    pub fn add_edges_with_attrs(
        &mut self,
        rows: Vec<(NodeId, NodeId, HashMap<AttrName, AttrValue>)>,
    ) -> GraphResult<Vec<EdgeId>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_new_edge_attr_rows(rows.iter().map(|(_, _, attrs)| attrs))?;
        if self.automatic_publication {
            return self.writer("groggy").add_edges_with_attrs(rows);
        }
        self.stage_manual_batch(GraphBatch::from_edge_rows(rows))
            .map(|(_, edges)| edges)
    }

    /// Prepare the whole ordinary manual operation before executing storage effects.
    /// Existing pending work stays pending; this does not allocate a version or clock.
    fn stage_manual_batch(&mut self, batch: GraphBatch) -> GraphResult<(Vec<NodeId>, Vec<EdgeId>)> {
        if self.automatic_publication {
            return Err(GraphError::InvalidInput(
                "Manual staging requires a manual graph".into(),
            ));
        }
        let allocated = self.pool.borrow().statistics();
        let prepared = batch.prepare(
            |id| self.has_node(id),
            |id| self.has_edge(id),
            |id| self.pool.borrow().get_edge_endpoints(id),
            allocated.node_count,
            allocated.edge_count,
        )?;
        self.execute_prepared_mutation(prepared)
    }

    /// Load an active export as one newly published imported state. This creates
    /// new acceptance clocks; it does not recover the source graph's history.
    pub fn load_publishing_from_path(path: &Path) -> GraphResult<Self> {
        Self::load_from_path(path)?.into_publishing()
    }

    /// Adopt a privately assembled graph as publishing, accepting its pending
    /// import as one state. This is an explicit conversion, not history recovery.
    pub fn into_publishing(mut self) -> GraphResult<Self> {
        let graph = &mut self;
        if graph.current_state_id() == 0 && !graph.is_empty() {
            graph.seed_selected_import()?;
        }
        if graph.has_uncommitted_changes() {
            let now = crate::state::publication::now_micros()?;
            graph.commit_internal(
                "import active graph".into(),
                "groggy".into(),
                Some(crate::PublicationMetadata {
                    recorded_at: now,
                    effective_at: now,
                    change_times: Default::default(),
                }),
            )?;
        }
        graph.set_automatic_publication(true)?;
        Ok(self)
    }

    /// Stage the complete selected base before accepting an unrecorded graph.
    /// Reuses retained indices; a first property edit must not become a history
    /// root that silently omits the materialized topology and untouched values.
    pub(super) fn seed_selected_import(&mut self) -> GraphResult<()> {
        let mut pending = ChangeTracker::new();
        pending.record_nodes_addition(&self.node_ids());
        let pool = self.pool.borrow();
        for edge in self.edge_ids() {
            let (a, b) = pool.get_edge_endpoints(edge).ok_or_else(|| {
                GraphError::InvalidInput(
                    "Cannot import an active edge without retained endpoints".into(),
                )
            })?;
            if !self.has_node(a) || !self.has_node(b) {
                return Err(GraphError::InvalidInput(
                    "Cannot import an edge with inactive endpoints".into(),
                ));
            }
            pending.record_edge_addition(edge, a, b);
        }
        for is_node in [true, false] {
            let mut changes = Vec::new();
            for (id, name, index) in self.space.active_attr_indices(is_node) {
                if pool.get_attr_by_index(name, index, is_node).is_none() {
                    return Err(GraphError::InvalidInput(format!(
                        "Cannot import missing retained property {id}.{name}"
                    )));
                }
                changes.push((id, name.clone(), None, index));
            }
            pending.record_attr_changes(&changes, is_node);
        }
        self.change_tracker = pending;
        Ok(())
    }

    pub(super) fn copy_graph_active(&mut self, other: &Graph) -> GraphResult<()> {
        // Validate every active index and endpoint before allocating destination
        // IDs. Unlike permissive legacy row readers, this cannot drop corruption.
        let snapshot = other
            .space
            .capture_read_snapshot(&other.pool.borrow(), other.current_state_id())?;
        let mut nodes = snapshot.active_nodes;
        nodes.sort_unstable();
        if nodes.is_empty() {
            return Ok(());
        }
        let mut edges: Vec<_> = snapshot.edges.into_iter().collect();
        edges.sort_unstable_by_key(|&(id, _)| id);
        let counts = self.pool.borrow().statistics();
        if counts.node_count.checked_add(nodes.len()).is_none()
            || counts.edge_count.checked_add(edges.len()).is_none()
        {
            return Err(GraphError::InvalidInput(
                "Graph copy ID allocation would overflow".into(),
            ));
        }
        let node_ids: HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, counts.node_count + i))
            .collect();
        let edge_ids: HashMap<_, _> = edges
            .iter()
            .enumerate()
            .map(|(i, &(id, _))| (id, counts.edge_count + i))
            .collect();
        let mapped = |ids: &HashMap<usize, usize>, id: usize| {
            ids.get(&id).copied().ok_or_else(|| {
                GraphError::InvalidInput(format!("Graph copy lost active entity {id}"))
            })
        };
        let mut batch = GraphBatch {
            add_nodes: nodes.len(),
            ..Default::default()
        };
        for &(_, (source, target)) in &edges {
            // capture_read_snapshot already verified both active endpoints.
            batch.add_edges.push((
                crate::BatchNodeRef::Added(mapped(&node_ids, source)? - counts.node_count),
                crate::BatchNodeRef::Added(mapped(&node_ids, target)? - counts.node_count),
            ));
        }
        for (is_node, attributes) in [
            (true, snapshot.node_attributes),
            (false, snapshot.edge_attributes),
        ] {
            for (id, attrs) in attributes {
                for (name, value) in attrs {
                    if name == EXTERNAL_ID {
                        return Err(GraphError::InvalidInput(
                            "add_graph cannot copy managed external IDs; use explicit upserts"
                                .into(),
                        ));
                    }
                    if is_node && name == "entity_type" {
                        if value.get_text().as_deref() != Some("base") {
                            return Err(GraphError::InvalidInput(
                                "add_graph requires explicit copying of pooled/meta references"
                                    .into(),
                            ));
                        }
                        continue;
                    }
                    if name == "contains_subgraph" && !matches!(value, AttrValue::Null) {
                        return Err(GraphError::InvalidInput(
                            "add_graph requires explicit copying of pooled/meta references".into(),
                        ));
                    }
                    let value = crate::storage::value_references::remap(
                        value,
                        &node_ids,
                        &edge_ids,
                        "copied active graph",
                    )
                    .map_err(|error| {
                        GraphError::InvalidInput(format!(
                            "add_graph {} {id}.{name}: {error}",
                            if is_node { "node" } else { "edge" },
                        ))
                    })?;
                    if is_node {
                        batch.node_attrs.entry(name).or_default().push((
                            crate::BatchNodeRef::Added(mapped(&node_ids, id)? - counts.node_count),
                            value,
                        ));
                    } else {
                        batch.edge_attrs.entry(name).or_default().push((
                            crate::BatchEdgeRef::Added(mapped(&edge_ids, id)? - counts.edge_count),
                            value,
                        ));
                    }
                }
            }
        }
        if self.automatic_publication {
            self.apply_batch(
                batch,
                self.current_state_id(),
                "add_graph".into(),
                "groggy".into(),
            )
            .map(|_| ())
        } else {
            let prepared = batch.prepare(
                |id| self.has_node(id),
                |id| self.has_edge(id),
                |id| self.pool.borrow().get_edge_endpoints(id),
                counts.node_count,
                counts.edge_count,
            )?;
            self.execute_prepared_mutation(prepared).map(|_| ())
        }
    }

    pub(super) fn create_meta_node_prepared(
        &mut self,
        subgraph_id: SubgraphId,
    ) -> GraphResult<NodeId> {
        self.create_meta_node_at(subgraph_id, None)
    }

    /// Create a meta-node with an explicit effective time, publishing it even
    /// when ordinary mutations use manual compatibility mode.
    pub fn create_meta_node_at(
        &mut self,
        subgraph_id: SubgraphId,
        effective_at: Option<i64>,
    ) -> GraphResult<NodeId> {
        self.create_meta_node_with_attrs(subgraph_id, HashMap::new(), effective_at)
    }

    /// Create a meta-node and its initial user properties in one checked batch.
    /// The retained source must already exist; system identity/reference fields
    /// cannot be supplied as user properties. Manual/time rules match creation.
    pub fn create_meta_node_with_attrs(
        &mut self,
        subgraph_id: SubgraphId,
        attrs: HashMap<AttrName, AttrValue>,
        effective_at: Option<i64>,
    ) -> GraphResult<NodeId> {
        let batch = self.prepare_meta_node_creation(subgraph_id, attrs, effective_at)?;
        let counts = self.pool.borrow().statistics();
        let node = counts.node_count;
        let kind = vec![(node, AttrValue::Text("meta".into()))];
        // Trusted system metadata is installed after user-input preparation;
        // user GraphBatch assignments still cannot change entity_type.
        if self.automatic_publication || effective_at.is_some() {
            let mut prepared = self.prepare_publication(batch, self.current_state_id(), None)?;
            prepared.batch.node_attrs.insert("entity_type".into(), kind);
            self.execute_publication(prepared, "create_meta_node".into(), "groggy".into())?;
        } else {
            let mut prepared = batch.prepare(
                |id| self.has_node(id),
                |id| self.has_edge(id),
                |id| self.pool.borrow().get_edge_endpoints(id),
                counts.node_count,
                counts.edge_count,
            )?;
            prepared.node_attrs.insert("entity_type".into(), kind);
            self.execute_prepared_mutation(prepared)?;
        }
        Ok(node)
    }

    /// Shared user-property and source validation for memory/durable meta creation.
    pub(crate) fn prepare_meta_node_creation(
        &self,
        subgraph_id: SubgraphId,
        attrs: HashMap<AttrName, AttrValue>,
        effective_at: Option<i64>,
    ) -> GraphResult<GraphBatch> {
        self.pool.borrow().validate_stored_subgraph(subgraph_id)?;
        self.meta_node_creation_batch(subgraph_id, attrs, effective_at)
    }
    /// Validate user fields while allowing a separately prepared managed source.
    pub(crate) fn meta_node_creation_batch(
        &self,
        subgraph_id: SubgraphId,
        attrs: HashMap<AttrName, AttrValue>,
        effective_at: Option<i64>,
    ) -> GraphResult<GraphBatch> {
        self.validate_new_node_attrs(std::slice::from_ref(&attrs))?;
        if attrs.contains_key("contains_subgraph") {
            return Err(GraphError::InvalidInput(
                "contains_subgraph is managed by meta-node creation".into(),
            ));
        }
        let pool = self.pool.borrow();
        for value in attrs.values() {
            if let AttrValue::SubgraphRef(id) = value {
                pool.validate_stored_subgraph(*id)?;
            }
        }
        drop(pool);
        let mut batch = GraphBatch {
            add_nodes: 1,
            effective_at,
            ..Default::default()
        };
        for (name, value) in attrs {
            batch
                .node_attrs
                .entry(name)
                .or_default()
                .push((crate::BatchNodeRef::Added(0), value));
        }
        batch.node_attrs.insert(
            "contains_subgraph".into(),
            vec![(
                crate::BatchNodeRef::Added(0),
                AttrValue::SubgraphRef(subgraph_id),
            )],
        );
        Ok(batch)
    }
}
