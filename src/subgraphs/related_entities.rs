//! GraphEntity compatibility over canonical captured entities and explicit live selections.
use super::{GraphViewEntity, Subgraph};
use crate::{
    entities::EntityNode, ownership::OwnerCell, traits::GraphEntity, types::EntityId, AttrName,
    AttrValue, BatchNodeRef, Graph, GraphBatch, GraphError, GraphResult, NodeId,
};
use std::{collections::HashMap, sync::Arc};

/// The canonical read adapter owns all property/topology logic. This bridge only
/// retains the legacy owner interface and routes explicit writes through provenance.
#[derive(Debug)]
struct CapturedRelatedNode {
    node: GraphViewEntity,
    owner: Arc<OwnerCell<Graph>>,
}

impl GraphEntity for CapturedRelatedNode {
    fn entity_id(&self) -> EntityId {
        EntityId::Node(self.node.id())
    }

    fn entity_type(&self) -> &'static str {
        "node"
    }

    fn graph_ref(&self) -> Arc<OwnerCell<Graph>> {
        self.owner.clone()
    }

    fn captured_view(&self) -> Option<&crate::GraphView> {
        Some(self.node.graph_view())
    }

    fn get_attribute(&self, name: &AttrName) -> GraphResult<Option<AttrValue>> {
        Ok(self.node.get(name))
    }

    fn set_attribute(&self, name: AttrName, value: AttrValue) -> GraphResult<()> {
        let batch = GraphBatch {
            node_attrs: HashMap::from([(
                name,
                vec![(BatchNodeRef::Existing(self.node.id()), value)],
            )]),
            ..Default::default()
        };
        self.owner.borrow_mut().apply_view_batch(
            self.node.graph_view(),
            batch,
            "related node attribute".into(),
            "system".into(),
        )?;
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.node.graph_view().contains_node(self.node.id())
    }

    fn related_entities(&self) -> GraphResult<Vec<Box<dyn GraphEntity>>> {
        self.node
            .neighbors()?
            .into_iter()
            .map(|id| {
                Ok(Box::new(Self {
                    node: self.node.graph_view().node(id)?,
                    owner: self.owner.clone(),
                }) as Box<dyn GraphEntity>)
            })
            .collect()
    }

    fn summary(&self) -> String {
        format!("CapturedNode(id={})", self.node.id())
    }
}

impl Subgraph {
    /// Convert the requested selected IDs without losing their frozen/live source.
    /// Callers choose order; neighborhood centers intentionally retain duplicates.
    pub(crate) fn related_node_entities(
        &self,
        ids: &[NodeId],
    ) -> GraphResult<Vec<Box<dyn GraphEntity>>> {
        self.validate_selected_read()?;
        if ids.iter().any(|id| !self.nodes().contains(id)) {
            return Err(GraphError::InvalidInput(
                "Related node lies outside the selection".into(),
            ));
        }
        let owner = self.graph();
        ids.iter()
            .map(|&id| {
                if let Some(view) = self.frozen_view() {
                    Ok(Box::new(CapturedRelatedNode {
                        node: view.node(id)?,
                        owner: owner.clone(),
                    }) as Box<dyn GraphEntity>)
                } else {
                    Ok(Box::new(EntityNode::new(id, owner.clone())) as Box<dyn GraphEntity>)
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_related_identity_uses_history_without_inventing_a_namespace() {
        let mut graph = Graph::new();
        graph.add_node().unwrap();
        graph.install_source_identity(None);
        let owner = graph.into_shared();
        let first = Subgraph::full_view(owner.clone()).unwrap();
        let node = crate::entities::Node::new(0, owner.clone()).unwrap();
        assert!(first.contains_entity(&node));
        owner
            .borrow_mut()
            .set_node_attr(0, "score".into(), AttrValue::Int(1))
            .unwrap();
        let second = Subgraph::full_view(owner.clone()).unwrap();
        let other = second.related_entities().unwrap().remove(0);
        assert!(first.contains_entity(other.as_ref()));
        assert_eq!(other.captured_view().unwrap().source_id(), None);
        assert_eq!(owner.borrow().source_id(), None);
        owner.borrow_mut().initialize_source_identity();
        assert!(first.contains_entity(&node));
        assert_eq!(other.captured_view().unwrap().source_id(), None);
    }
}
