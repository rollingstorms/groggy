//! Invocation-local working authority. Read captures never become frame owners.
use super::*;

#[derive(Debug)]
pub(super) struct WorkingFrame {
    parent: Option<usize>,
    nodes: Arc<HashSet<NodeId>>,
    edges: Arc<HashSet<EdgeId>>,
    node_runs: Vec<std::ops::Range<usize>>,
    edge_runs: Vec<std::ops::Range<usize>>,
}

impl PropertyBatch {
    pub(crate) fn active_frame(&self) -> Option<usize> {
        self.active_frame
    }
    pub(crate) fn replace_frame(&mut self, frame: Option<usize>) -> Option<usize> {
        std::mem::replace(&mut self.active_frame, frame)
    }

    /// Validate required inputs now, after earlier siblings have staged changes.
    pub(crate) fn begin_child_frame(
        &mut self,
        base: &crate::GraphView,
        nodes: Arc<HashSet<NodeId>>,
        edges: Arc<HashSet<EdgeId>>,
    ) -> GraphResult<usize> {
        let topology = self.pending_topology(base)?;
        for node in nodes.iter() {
            if !topology.nodes.contains(node) {
                return Err(crate::GraphError::InvalidInput(format!(
                    "Required child frame node {node} is no longer in the pending selection"
                )));
            }
        }
        for edge in edges.iter() {
            let valid = topology
                .edges
                .get(edge)
                .is_some_and(|(a, b)| nodes.contains(a) && nodes.contains(b));
            if !valid {
                return Err(crate::GraphError::InvalidInput(format!(
                    "Required child frame edge {edge} is no longer in its selected topology"
                )));
            }
        }
        let id = self.frames.len();
        self.frames.push(WorkingFrame {
            parent: self.active_frame,
            nodes,
            edges,
            node_runs: Vec::new(),
            edge_runs: Vec::new(),
        });
        Ok(id)
    }

    pub(crate) fn capture_child_frame(
        &mut self,
        base: &crate::GraphView,
        frame: usize,
    ) -> GraphResult<crate::GraphView> {
        let nodes = self.frames[frame].nodes.clone();
        let edges = self.frames[frame].edges.clone();
        let prior = self.replace_frame(Some(frame));
        let result = self.capture_membership(base, &nodes, &edges, true);
        self.replace_frame(prior);
        result
    }

    /// Record one creation range on the invocation and enclosing frames. No
    /// per-entity owner vector or metadata is allocated for ordinary root writes.
    pub(super) fn record_creations(&mut self, nodes: bool, range: std::ops::Range<usize>) {
        if range.is_empty() {
            return;
        }
        let mut current = self.active_frame;
        while let Some(id) = current {
            let frame = &mut self.frames[id];
            let runs = if nodes {
                &mut frame.node_runs
            } else {
                &mut frame.edge_runs
            };
            if let Some(last) = runs.last_mut().filter(|last| last.end == range.start) {
                last.end = range.end;
            } else {
                runs.push(range.clone());
            }
            current = frame.parent;
        }
    }

    /// Authority includes original inputs and this invocation's subtree creations.
    /// Liveness is applied separately so earlier emitted read pins stay valid.
    pub(crate) fn frame_membership(&self, frame: usize) -> (HashSet<NodeId>, HashSet<EdgeId>) {
        let frame = &self.frames[frame];
        let mut nodes = frame.nodes.as_ref().clone();
        let mut edges = frame.edges.as_ref().clone();
        if let Some((node_base, edge_base)) = self.allocation_base {
            nodes.extend(
                frame
                    .node_runs
                    .iter()
                    .flat_map(|run| run.clone().map(|i| node_base + i)),
            );
            edges.extend(
                frame
                    .edge_runs
                    .iter()
                    .flat_map(|run| run.clone().map(|i| edge_base + i)),
            );
        }
        (nodes, edges)
    }

    pub(crate) fn finish_child_frame(&mut self, frame: usize) {
        debug_assert_eq!(self.frames.len(), frame + 1);
        self.frames.truncate(frame);
    }

    /// Original accepted edges remain authorized for an explicit cascade rescue.
    /// Later children still validate their required inputs before entering.
    pub(crate) fn frame_authorizes_accepted_edge(&self, edge: EdgeId) -> bool {
        self.active_frame
            .is_some_and(|frame| self.frames[frame].edges.contains(&edge))
    }

    pub(super) fn frame_allows_added_node(&self, id: NodeId, position: usize) -> bool {
        self.active_frame.is_none_or(|frame| {
            let frame = &self.frames[frame];
            let index = frame.node_runs.partition_point(|run| run.end <= position);
            frame.nodes.contains(&id)
                || frame
                    .node_runs
                    .get(index)
                    .is_some_and(|run| run.contains(&position))
        })
    }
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
                    add_edges: vec![(BatchNodeRef::Added(0), BatchNodeRef::Added(1))],
                    effective_at: Some(0),
                    ..Default::default()
                },
                0,
                "frame fixture".into(),
                "test".into(),
            )
            .unwrap();
        graph
    }
    fn child(batch: &mut PropertyBatch, base: &crate::GraphView, nodes: &[usize]) -> usize {
        batch
            .begin_child_frame(
                base,
                Arc::new(nodes.iter().copied().collect()),
                Arc::new(HashSet::new()),
            )
            .unwrap()
    }
    #[test]
    fn subtree_ranges_do_not_import_siblings_and_expire_after_child_completion() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        batch
            .stage_nodes(&graph, 1, &HashMap::new(), Some(10))
            .unwrap();
        assert!(batch.frames.is_empty());
        let outer = child(&mut batch, &base, &[0]);
        batch.replace_frame(Some(outer));
        batch
            .stage_nodes(&graph, 2, &HashMap::new(), Some(10))
            .unwrap();
        let first = child(&mut batch, &base, &[0]);
        batch.replace_frame(Some(first));
        batch
            .stage_nodes(&graph, 2, &HashMap::new(), Some(10))
            .unwrap();
        let frozen = batch.capture_child_frame(&base, first).unwrap();
        assert_eq!(batch.frame_membership(first).0, HashSet::from([0, 6, 7]));
        batch.replace_frame(Some(outer));
        batch.finish_child_frame(first);
        let sibling = child(&mut batch, &base, &[0]);
        batch.replace_frame(Some(sibling));
        assert!(batch
            .resolve_node_in_view(&base, &base, BatchNodeRef::Added(3))
            .is_err());
        batch
            .stage_nodes(&graph, 1, &HashMap::new(), Some(10))
            .unwrap();
        assert_eq!(batch.frame_membership(sibling).0, HashSet::from([0, 8]));
        batch.replace_frame(Some(outer));
        batch.finish_child_frame(sibling);
        assert_eq!(
            batch.frame_membership(outer).0,
            HashSet::from([0, 4, 5, 6, 7, 8])
        );
        assert_eq!(batch.frames[outer].node_runs, vec![1..6]);
        batch.replace_frame(None);
        batch.finish_child_frame(outer);
        assert!(batch.frames.is_empty());
        assert_eq!(frozen.node_ids(), vec![0, 6, 7]);
    }
    #[test]
    fn own_removal_refreshes_working_membership_but_later_required_inputs_fail() {
        let graph = fixture();
        let base = graph.read_view().unwrap();
        let mut batch = PropertyBatch::new(graph.write_coordinate());
        let frame = child(&mut batch, &base, &[0, 1]);
        let before = batch.capture_child_frame(&base, frame).unwrap();
        batch.replace_frame(Some(frame));
        batch.stage_removals(true, vec![0], Some(10));
        let after = batch.capture_child_frame(&base, frame).unwrap();
        assert_eq!(before.node_ids(), vec![0, 1]);
        assert_eq!(after.node_ids(), vec![1]);
        batch.replace_frame(None);
        batch.finish_child_frame(frame);
        assert!(batch
            .begin_child_frame(
                &base,
                Arc::new(HashSet::from([0])),
                Arc::new(HashSet::new())
            )
            .is_err());
        assert_eq!(before.node_ids(), vec![0, 1]);
    }
}
