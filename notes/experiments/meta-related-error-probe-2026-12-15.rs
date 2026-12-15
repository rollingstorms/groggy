//! Diagnostic of composite versus direct expansion; no storage or user data is used.
use groggy::{
    entities::MetaNode,
    traits::{GraphEntity, MetaNodeOperations},
    AttrValue, Graph,
};
fn main() -> groggy::GraphResult<()> {
    let mut graph = Graph::new_manual();
    graph.add_nodes(2)?;
    graph.commit("base".into(), "probe".into())?;
    let source = graph.view()?.select_nodes(&[0])?;
    let group = graph.retain_group(&source, "probe".into())?;
    let id = graph.create_meta_node(group)?;
    graph.add_edge(id, 1)?;
    assert!(graph.is_meta_node(id));
    graph.set_node_attr(id, "contains_subgraph".into(), AttrValue::Int(i64::MAX))?;
    let owner = graph.into_shared();
    let node = MetaNode::new(id, owner)?;
    println!("direct_expansion_rejected={}", node.subgraph().is_err());
    println!(
        "composite_related_result={:?}",
        node.related_entities().map(|nodes| nodes.len())
    );
    Ok(())
}
