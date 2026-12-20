//! Selected pending read materialization from an already checked immutable base.
//! Live-owner lookup/coordinate validation belongs to capture_scoped; this kernel
//! cannot borrow or mutate a Graph. It preserves pending capture authority and
//! accepted-history separation without creating a writable scratch owner.
use super::*;

impl PropertyBatch {
    /// The adapter must supply this batch's checked accepted root. Membership is
    /// explicit so fixed children and dynamic roots reuse the identical kernel.
    pub(crate) fn capture_membership(
        &mut self,
        base: &crate::GraphView,
        selected_nodes: &HashSet<NodeId>,
        selected_edges: &HashSet<EdgeId>,
        fixed: bool,
    ) -> GraphResult<crate::GraphView> {
        let topology = self.pending_topology(base)?;
        let (nodes, edges) = if let Some(frame) = self.active_frame.filter(|_| fixed) {
            let (mut nodes, mut edges) = self.frame_membership(frame);
            nodes.retain(|id| topology.nodes.contains(id));
            edges.retain(|id| {
                topology
                    .edges
                    .get(id)
                    .is_some_and(|(a, b)| nodes.contains(a) && nodes.contains(b))
            });
            (nodes, edges)
        } else if fixed {
            for id in selected_nodes {
                if !topology.nodes.contains(id) {
                    return Err(crate::GraphError::InvalidInput(format!(
                        "Execution frame node {id} is outside the pending selection"
                    )));
                }
            }
            for id in selected_edges {
                let &(source, target) = topology.edges.get(id).ok_or_else(|| {
                    crate::GraphError::InvalidInput(format!(
                        "Execution frame edge {id} is outside the pending selection"
                    ))
                })?;
                if !selected_nodes.contains(&source) || !selected_nodes.contains(&target) {
                    return Err(crate::GraphError::InvalidInput(format!(
                        "Execution frame edge {id} endpoint is outside its node selection"
                    )));
                }
            }
            (selected_nodes.clone(), selected_edges.clone())
        } else {
            let (added_nodes, added_edges) = self.added_ids();
            if selected_nodes
                .iter()
                .any(|id| !base.nodes().contains(id) && !self.is_added_node(*id))
                || selected_edges
                    .iter()
                    .any(|id| !base.edges().contains(id) && !self.is_added_edge(*id))
            {
                return Err(crate::GraphError::InvalidInput(
                    "Execution selection expands outside its original batch root".into(),
                ));
            }
            let nodes: HashSet<_> = selected_nodes
                .iter()
                .copied()
                .chain(added_nodes)
                .filter(|id| topology.nodes.contains(id))
                .collect();
            let edges = selected_edges
                .iter()
                .copied()
                .chain(added_edges)
                .filter(|id| {
                    topology.edges.get(id).is_some_and(|(source, target)| {
                        nodes.contains(source) && nodes.contains(target)
                    })
                })
                .collect();
            (nodes, edges)
        };
        let original = base.read_state().snapshot();
        let mut snapshot = crate::state::state::GraphSnapshot::empty_with_type(
            original.state_id,
            original.graph_type,
        );
        snapshot.active_nodes = nodes.into_iter().collect();
        snapshot.active_nodes.sort_unstable();
        for &id in &snapshot.active_nodes {
            if let Some(attrs) = original.node_attributes.get(&id) {
                snapshot
                    .node_attributes
                    .insert(id, copy_unstaged_attributes(id, attrs, &self.nodes));
            }
            if self.is_added_node(id) {
                snapshot
                    .node_attributes
                    .entry(id)
                    .or_default()
                    .insert("entity_type".into(), AttrValue::Text("base".into()));
            }
        }
        for id in edges {
            let endpoints = topology.edges.get(&id).ok_or_else(|| {
                crate::GraphError::InvalidInput("Missing prepared frame endpoints".into())
            })?;
            snapshot.edges.insert(id, *endpoints);
            if let Some(attrs) = original.edge_attributes.get(&id) {
                snapshot
                    .edge_attributes
                    .insert(id, copy_unstaged_attributes(id, attrs, &self.edges));
            }
        }
        // Column-first staged storage remains authoritative. Read only selected
        // rows, rather than cloning every sibling's accumulated values.
        for (name, column) in &self.nodes {
            for &id in &snapshot.active_nodes {
                if let Some(value) = column.get(&id) {
                    snapshot
                        .node_attributes
                        .entry(id)
                        .or_default()
                        .insert(name.clone(), value.clone());
                }
            }
        }
        for (name, column) in &self.edges {
            for &id in snapshot.edges.keys() {
                if let Some(value) = column.get(&id) {
                    snapshot
                        .edge_attributes
                        .entry(id)
                        .or_default()
                        .insert(name.clone(), value.clone());
                }
            }
        }
        let state = crate::state::read_state::PinnedReadState::from_snapshot(snapshot)?
            .with_groups(base.read_state().groups().clone());
        self.register_capture(&state);
        Ok(crate::GraphView::all(state))
    }

    // Structural plans append only. Their lengths identify geometry revisions;
    // property-only assignments do not invalidate prepared membership/endpoints.
    fn topology_stamp(&self) -> TopologyStamp {
        (
            self.add_nodes,
            self.add_edges.len(),
            self.remove_nodes.len(),
            self.remove_edges.len(),
            self.edge_endpoints.len(),
        )
    }
    pub(super) fn pending_topology(
        &mut self,
        base: &crate::GraphView,
    ) -> GraphResult<Arc<PendingTopology>> {
        let stamp = self.topology_stamp();
        if let Some(topology) = self.append_topology(base, stamp)? {
            return Ok(topology);
        }
        let cached = self
            .topology_cache
            .as_ref()
            .filter(|cached| cached.matches(base, stamp))
            .map(|cached| cached.topology.clone());
        let reused = cached.is_some();
        let topology = if let Some(topology) = cached {
            topology
        } else {
            let mut revisions = HashMap::with_capacity(self.edge_endpoints.len());
            for &(edge, source, target) in &self.edge_endpoints {
                let (BatchNodeRef::Existing(source), BatchNodeRef::Existing(target)) =
                    (source, target)
                else {
                    return Err(crate::GraphError::InvalidInput(
                        "Unsupported staged added endpoint".into(),
                    ));
                };
                if revisions.insert(edge, (source, target)).is_some() {
                    return Err(crate::GraphError::InvalidInput(format!(
                        "Duplicate staged endpoint revision for edge {edge}"
                    )));
                }
            }
            let mut removed_nodes = HashSet::with_capacity(self.remove_nodes.len());
            for reference in &self.remove_nodes {
                let BatchNodeRef::Existing(id) = reference else {
                    return Err(crate::GraphError::InvalidInput(
                        "Unsupported staged added node removal".into(),
                    ));
                };
                removed_nodes.insert(*id);
            }
            let mut removed_edges = HashSet::with_capacity(self.remove_edges.len());
            for reference in &self.remove_edges {
                let BatchEdgeRef::Existing(id) = reference else {
                    return Err(crate::GraphError::InvalidInput(
                        "Unsupported staged added edge removal".into(),
                    ));
                };
                removed_edges.insert(*id);
            }
            let (added_nodes, added_edges) = self.added_ids();
            let nodes: HashSet<_> = base
                .nodes()
                .iter()
                .copied()
                .chain(added_nodes.iter().copied())
                .filter(|id| !removed_nodes.contains(id))
                .collect();
            let mut edges = HashMap::new();
            for (&id, &(source, target)) in added_edges.iter().zip(&self.add_edges) {
                let resolve = |reference| match reference {
                    BatchNodeRef::Existing(id) => id,
                    BatchNodeRef::Added(position) => added_nodes[position],
                };
                let (source, target) = revisions
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| (resolve(source), resolve(target)));
                if !removed_edges.contains(&id)
                    && nodes.contains(&source)
                    && nodes.contains(&target)
                {
                    edges.insert(id, (source, target));
                }
            }
            for &id in base.edges() {
                let (source, target) = revisions
                    .get(&id)
                    .copied()
                    .map(Ok)
                    .unwrap_or_else(|| base.edge_endpoints(id))?;
                if !removed_edges.contains(&id)
                    && nodes.contains(&source)
                    && nodes.contains(&target)
                {
                    edges.insert(id, (source, target));
                }
            }
            Arc::new(PendingTopology { nodes, edges })
        };
        let validate = |node, id| {
            if if node {
                topology.nodes.contains(&id)
            } else {
                topology.edges.contains_key(&id)
            } {
                Ok(())
            } else {
                Err(crate::GraphError::InvalidInput(format!(
                    "Staged {} property target {id} is outside the resulting selection",
                    if node { "node" } else { "edge" }
                )))
            }
        };
        if reused {
            for &(node, id) in &self.dirty_targets {
                validate(node, id)?;
            }
        } else {
            for column in self.nodes.values() {
                for &id in column.keys() {
                    validate(true, id)?;
                }
            }
            for column in self.edges.values() {
                for &id in column.keys() {
                    validate(false, id)?;
                }
            }
        }
        if !reused {
            self.topology_cache = Some(CachedTopology::new(stamp, base, topology.clone()));
        }
        self.dirty_targets.clear();
        Ok(topology)
    }

    /// Extend an exact-source append-only geometry. Validate before changing
    /// the cache, and preserve any earlier reader through Arc copy-on-write.
    fn append_topology(
        &mut self,
        base: &crate::GraphView,
        stamp: TopologyStamp,
    ) -> GraphResult<Option<Arc<PendingTopology>>> {
        let Some(cached) = self.topology_cache.as_ref().filter(|cached| {
            cached.matches_source(base)
                && stamp.2 == 0
                && stamp.3 == 0
                && stamp.4 == 0
                && cached.stamp.2 == 0
                && cached.stamp.3 == 0
                && cached.stamp.4 == 0
                && cached.stamp.0 <= stamp.0
                && cached.stamp.1 <= stamp.1
                && cached.stamp != stamp
        }) else {
            return Ok(None);
        };
        let Some((node_base, edge_base)) = self.allocation_base else {
            return Ok(None);
        };
        let new_nodes = node_base + cached.stamp.0..node_base + stamp.0;
        let contains_node =
            |id: usize| cached.topology.nodes.contains(&id) || new_nodes.contains(&id);
        let resolve = |reference| match reference {
            BatchNodeRef::Existing(id) => id,
            BatchNodeRef::Added(position) => node_base + position,
        };
        let new_edges: HashMap<_, _> = self.add_edges[cached.stamp.1..stamp.1]
            .iter()
            .enumerate()
            .filter_map(|(index, &(a, b))| {
                let endpoints = (resolve(a), resolve(b));
                (contains_node(endpoints.0) && contains_node(endpoints.1))
                    .then_some((edge_base + cached.stamp.1 + index, endpoints))
            })
            .collect();
        for &(node, id) in &self.dirty_targets {
            let valid = if node {
                contains_node(id)
            } else {
                cached.topology.edges.contains_key(&id) || new_edges.contains_key(&id)
            };
            if !valid {
                return Err(crate::GraphError::InvalidInput(format!(
                    "Staged {} property target {id} is outside the resulting selection",
                    if node { "node" } else { "edge" }
                )));
            }
        }
        let cached = self
            .topology_cache
            .as_mut()
            .ok_or_else(|| crate::GraphError::InvalidInput("Missing append geometry".into()))?;
        let topology = Arc::make_mut(&mut cached.topology);
        topology.nodes.extend(new_nodes);
        topology.edges.extend(new_edges);
        cached.stamp = stamp;
        self.dirty_targets.clear();
        Ok(Some(cached.topology.clone()))
    }

    /// Membership derivatives retain the same issued capture identity.
    pub(crate) fn owns_capture(&self, source: &crate::GraphView) -> bool {
        self.captures
            .get(&source.read_state().capture_key())
            .and_then(|(_, capture)| capture.upgrade())
            .is_some_and(|issued| issued.shares_capture(source.read_state()))
    }

    fn register_capture(&mut self, state: &crate::state::read_state::PinnedReadState) {
        if self.captures.len() >= self.capture_sweep_at {
            self.captures
                .retain(|_, (_, capture)| capture.upgrade().is_some());
            let retained = self.captures.len().saturating_mul(2).max(64);
            if self.captures.capacity() > retained.saturating_mul(2) {
                self.captures.shrink_to(retained);
            }
            self.capture_sweep_at = retained;
        }
        self.captures.insert(
            state.capture_key(),
            (self.read_revision, state.downgrade_capture()),
        );
    }
}

/// Copy accepted values only when the pending column has no replacement for
/// this row. The overlay below copies the final assignment exactly once, including
/// explicit Null; unrelated rows of a staged column retain their accepted values.
fn copy_unstaged_attributes(
    id: usize,
    attrs: &HashMap<AttrName, AttrValue>,
    staged: &BTreeMap<AttrName, BTreeMap<usize, AttrValue>>,
) -> HashMap<AttrName, AttrValue> {
    if staged.is_empty() {
        return attrs.clone();
    }
    let mut result = HashMap::with_capacity(attrs.len());
    for (name, value) in attrs {
        if !staged
            .get(name)
            .is_some_and(|column| column.contains_key(&id))
        {
            result.insert(name.clone(), value.clone());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Graph {
        let mut graph = Graph::new_directed();
        graph
            .apply_batch(
                GraphBatch {
                    add_nodes: 3,
                    add_edges: vec![
                        (BatchNodeRef::Added(0), BatchNodeRef::Added(1)),
                        (BatchNodeRef::Added(1), BatchNodeRef::Added(2)),
                    ],
                    effective_at: Some(0),
                    ..Default::default()
                },
                0,
                "fixture".into(),
                "test".into(),
            )
            .unwrap();
        graph
    }

    #[test]
    fn immutable_pending_materialization_needs_no_live_or_writable_owner() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("read-source.ggj");
        let store = crate::DurableGraph::create_from_graph(&path, &fixture(), None).unwrap();
        let graph = store.graph().unwrap();
        let base = graph.read_view().unwrap();
        graph.validate_bound_source(&base, true).unwrap();
        let head = graph.current_state_id();
        let mut pending = PropertyBatch::new(graph.write_coordinate());
        pending
            .stage_nodes(graph, 1, &HashMap::new(), Some(10))
            .unwrap();
        pending.stage_endpoint_revisions(vec![(0, 0, 3)], Some(20));
        pending.stage_removals(true, vec![1], Some(30));
        pending
            .stage(
                true,
                HashMap::from([("score".into(), vec![(3, AttrValue::Float64(1.0000000001))])]),
            )
            .unwrap();
        pending
            .stage(
                false,
                HashMap::from([("weight".into(), vec![(0, AttrValue::Int(7))])]),
            )
            .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        drop(store);
        // The only input is a checked immutable pin. No Subgraph, Arc<Graph>,
        // mutable owner borrow or durable file handle survives into this call.
        let view = pending
            .capture_membership(&base, base.nodes(), base.edges(), false)
            .unwrap();
        assert_eq!(view.node_ids(), [0, 2, 3]);
        assert_eq!(view.edge_ids(), [0]);
        assert_eq!(view.edge_endpoints(0).unwrap(), (0, 3));
        assert_eq!(
            view.node_attr(3, &"score".into()).unwrap(),
            Some(AttrValue::Float64(1.0000000001))
        );
        assert_eq!(
            view.edge_attr(0, &"weight".into()).unwrap(),
            Some(AttrValue::Int(7))
        );
        assert_eq!(view.write_state_id(), None);
        assert_eq!(
            crate::algorithms::AlgorithmRead::new(view.clone())
                .unwrap()
                .bfs_distances(0, None)
                .unwrap(),
            [(0, 0), (3, 1)]
        );
        assert_eq!(base.edge_endpoints(0).unwrap(), (0, 1));
        let reopened = crate::DurableGraph::open(&path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(reopened.graph().unwrap().current_state_id(), head);
        assert_eq!(reopened.graph().unwrap().node_count(), 3);
        assert_eq!(reopened.graph().unwrap().edge_endpoints(0).unwrap(), (0, 1));
        // Reopening establishes a different owner. Matching numeric IDs/head do
        // not authorize publication of the old prepared operation.
        assert!(reopened
            .graph()
            .unwrap()
            .validate_write_coordinate(&pending.coordinate)
            .is_err());
    }

    #[test]
    fn immutable_source_frames_keep_exact_membership_and_endpoint_closure() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        graph.validate_bound_source(&base, true).unwrap();
        let mut pending = PropertyBatch::new(graph.write_coordinate());
        pending
            .stage_nodes(&graph, 1, &HashMap::new(), None)
            .unwrap();
        pending.stage_endpoint_revisions(vec![(0, 0, 3)], None);
        let nodes = HashSet::from([0, 3]);
        let edges = HashSet::from([0]);
        let child = pending
            .capture_membership(&base, &nodes, &edges, true)
            .unwrap();
        assert_eq!(child.node_ids(), [0, 3]);
        assert_eq!(child.edge_ids(), [0]);
        assert!(pending
            .capture_membership(&base, &HashSet::from([0]), &edges, true)
            .is_err());
        assert!(pending
            .capture_membership(&base, &HashSet::from([99]), &HashSet::new(), false)
            .is_err());
        pending.stage_removals(true, vec![0], None);
        assert!(pending
            .capture_membership(&base, &nodes, &edges, true)
            .is_err());
        assert_eq!(child.node_ids(), [0, 3]);
        assert_eq!(child.edge_endpoints(0).unwrap(), (0, 3));
        assert_eq!(graph.current_state_id(), 1);
        assert_eq!(graph.pool().statistics().node_count, 3);
    }

    #[test]
    fn immutable_frame_validation_cannot_hide_foreign_staged_property_targets() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut pending = PropertyBatch::new(graph.write_coordinate());
        pending
            .stage(
                true,
                HashMap::from([("value".into(), vec![(2, AttrValue::Int(4))])]),
            )
            .unwrap();
        let child = HashSet::from([0]);
        assert!(pending
            .capture_membership(&base, &child, &HashSet::new(), true)
            .is_ok());
        pending.stage_removals(true, vec![2], None);
        let error = pending
            .capture_membership(&base, &child, &HashSet::new(), true)
            .unwrap_err();
        assert!(error.to_string().contains("target 2"));
        assert_eq!(graph.current_state_id(), 1);
        assert!(graph.has_node(2));
    }
}

#[cfg(test)]
mod topology_cache_tests {
    use super::*;

    fn fixture() -> Graph {
        let mut graph = Graph::new_directed();
        graph
            .apply_batch(
                GraphBatch {
                    add_nodes: 3,
                    add_edges: vec![(BatchNodeRef::Added(0), BatchNodeRef::Added(1))],
                    effective_at: Some(0),
                    ..Default::default()
                },
                0,
                "fixture".into(),
                "test".into(),
            )
            .unwrap();
        graph
    }

    #[test]
    fn detached_frames_reuse_geometry_but_capture_fresh_selected_properties() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        let topology = batch.pending_topology(&base).unwrap();
        let first = batch
            .capture_membership(&base, &HashSet::from([0]), &HashSet::new(), true)
            .unwrap();
        batch
            .stage(
                true,
                HashMap::from([("value".into(), vec![(0, AttrValue::Int(7))])]),
            )
            .unwrap();
        let updated = batch
            .capture_membership(&base, &HashSet::from([0]), &HashSet::new(), true)
            .unwrap();
        let sibling = batch
            .capture_membership(&base, &HashSet::from([1]), &HashSet::new(), true)
            .unwrap();
        assert!(Arc::ptr_eq(
            &topology,
            &batch.pending_topology(&base).unwrap()
        ));
        assert_eq!(first.node_attr(0, &"value".into()).unwrap(), None);
        assert_eq!(
            updated.node_attr(0, &"value".into()).unwrap(),
            Some(AttrValue::Int(7))
        );
        assert_eq!(sibling.node_ids(), vec![1]);
        assert_eq!(sibling.node_attr(1, &"value".into()).unwrap(), None);
        assert!(batch.dirty_targets.is_empty());
        batch
            .stage(
                true,
                HashMap::from([("invalid".into(), vec![(99, AttrValue::Int(1))])]),
            )
            .unwrap();
        assert!(batch.pending_topology(&base).is_err());
        assert!(batch.dirty_targets.contains(&(true, 99)));
    }

    #[test]
    fn root_membership_changes_rebuild_and_revalidate_all_staged_targets() {
        let graph = fixture();
        let all = graph.read_view().unwrap();
        let left = all.select_nodes(&[0]).unwrap();
        let right = all.select_nodes(&[1]).unwrap();
        assert!(left.read_state().shares_capture(right.read_state()));
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        let left_topology = batch.pending_topology(&left).unwrap();
        let right_topology = batch.pending_topology(&right).unwrap();
        assert!(!Arc::ptr_eq(&left_topology, &right_topology));
        assert_eq!(right_topology.nodes, HashSet::from([1]));
        batch
            .stage(
                true,
                HashMap::from([("value".into(), vec![(0, AttrValue::Int(7))])]),
            )
            .unwrap();
        let left_topology = batch.pending_topology(&left).unwrap();
        assert!(batch.dirty_targets.is_empty());
        // The same capture token with a different selected root must revalidate
        // old targets too, even though there are no newly dirty rows.
        assert!(batch.pending_topology(&right).is_err());
        assert!(Arc::ptr_eq(
            &left_topology,
            &batch.pending_topology(&left).unwrap()
        ));
    }

    #[test]
    fn different_captures_never_reuse_geometry_or_retain_source_payloads() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        let original = batch.pending_topology(&base).unwrap();
        // Independent captures can share payload/membership allocations. Their
        // distinct logical tokens must still prevent accidental cache reuse.
        let independent = graph.read_view().unwrap();
        let (nodes, _) = base.shared_membership();
        let (same_nodes, _) = independent.shared_membership();
        assert!(Arc::ptr_eq(&nodes, &same_nodes));
        assert!(!base.read_state().shares_capture(independent.read_state()));
        assert!(!Arc::ptr_eq(
            &original,
            &batch.pending_topology(&independent).unwrap()
        ));
        let mut other = Graph::new_directed();
        other
            .apply_batch(
                GraphBatch {
                    add_nodes: 3,
                    add_edges: vec![(BatchNodeRef::Added(1), BatchNodeRef::Added(0))],
                    effective_at: Some(0),
                    ..Default::default()
                },
                0,
                "fixture".into(),
                "test".into(),
            )
            .unwrap();
        let foreign = other.read_view().unwrap();
        let changed = batch.pending_topology(&foreign).unwrap();
        assert!(!Arc::ptr_eq(&original, &changed));
        assert_eq!(changed.edges[&0], (1, 0));
        let weak = foreign.read_state().downgrade_capture();
        drop(foreign);
        assert!(weak.upgrade().is_none());
        assert!(batch
            .topology_cache
            .as_ref()
            .unwrap()
            .source
            .upgrade()
            .is_none());
        assert_eq!(changed.edges[&0], (1, 0));
    }

    #[test]
    fn topology_changes_invalidate_cached_geometry_and_preserve_prior_results() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        let original = batch.pending_topology(&base).unwrap();
        batch.stage_endpoint_revisions(vec![(0, 0, 0)], Some(10));
        let rewired = batch.pending_topology(&base).unwrap();
        assert!(!Arc::ptr_eq(&original, &rewired));
        assert_eq!(original.edges[&0], (0, 1));
        assert_eq!(rewired.edges[&0], (0, 0));
        batch
            .stage_nodes(&graph, 1, &HashMap::new(), Some(10))
            .unwrap();
        let expanded = batch.pending_topology(&base).unwrap();
        assert!(!Arc::ptr_eq(&rewired, &expanded));
        assert!(expanded.nodes.contains(&3));
        assert!(!rewired.nodes.contains(&3));
        batch.stage_removals(true, vec![1], Some(10));
        let removed = batch.pending_topology(&base).unwrap();
        assert!(!removed.nodes.contains(&1));
        assert!(expanded.nodes.contains(&1));
    }
    #[test]
    fn append_only_geometry_extends_unique_cache_but_preserves_retained_readers() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        let first = batch.pending_topology(&base).unwrap();
        let address = Arc::as_ptr(&first);
        drop(first);
        batch
            .stage_nodes(&graph, 1, &HashMap::new(), Some(10))
            .unwrap();
        let added = batch.pending_topology(&base).unwrap();
        assert_eq!(Arc::as_ptr(&added), address);
        assert!(added.nodes.contains(&3));
        batch
            .stage_edges_in_view(
                (3, 1),
                &base,
                &base,
                &[(BatchNodeRef::Existing(0), BatchNodeRef::Added(0))],
                &HashMap::new(),
                Some(10),
            )
            .unwrap();
        let expanded = batch.pending_topology(&base).unwrap();
        assert!(!Arc::ptr_eq(&added, &expanded));
        assert_eq!(added.edges.len(), 1);
        assert_eq!(expanded.edges[&1], (0, 3));
        batch.stage_endpoint_revisions(vec![(0, 2, 0)], Some(20));
        let revised = batch.pending_topology(&base).unwrap();
        assert_eq!(revised.edges[&0], (2, 0));
        assert_eq!(expanded.edges[&0], (0, 1));
    }

    #[test]
    fn failed_append_validation_does_not_advance_or_mutate_the_cache() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        let original = batch.pending_topology(&base).unwrap();
        let stamp = batch.topology_cache.as_ref().unwrap().stamp;
        batch
            .stage_nodes(&graph, 1, &HashMap::new(), Some(10))
            .unwrap();
        batch
            .stage(
                true,
                HashMap::from([("bad".into(), vec![(99, AttrValue::Int(1))])]),
            )
            .unwrap();
        assert!(batch.pending_topology(&base).is_err());
        let cached = batch.topology_cache.as_ref().unwrap();
        assert_eq!(cached.stamp, stamp);
        assert!(Arc::ptr_eq(&original, &cached.topology));
        assert!(!cached.topology.nodes.contains(&3));
        assert!(batch.dirty_targets.contains(&(true, 99)));
    }
}
