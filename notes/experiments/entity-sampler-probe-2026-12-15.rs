use groggy::{traits::SubgraphOperations, AttrValue, Graph};
fn main() -> groggy::GraphResult<()> {
    let mut g = Graph::new_directed_manual();
    let ids = g.add_nodes(2)?;
    g.add_edge(ids[0], ids[1])?;
    g.set_node_attr(ids[0], "score".into(), AttrValue::Int(7))?;
    for method in ["single", "multi", "k_hop", "unified"] {
        let result = match method {
            "single" => g.neighborhood(ids[0])?,
            "multi" => g.multi_neighborhood(&[ids[0]])?.neighborhoods.remove(0),
            "k_hop" => g.k_hop_neighborhood(ids[0], 0)?,
            _ => g.unified_neighborhood(&[ids[0]], 0)?,
        };
        println!(
            "active {method}: nodes={} frozen={} selected_score={:?}",
            result.node_count(),
            result.frozen_view().is_some(),
            result.get_node_attribute(ids[0], &"score".into())
        );
    }
    for method in ["single", "multi", "k_hop", "unified"] {
        let result = match method {
            "single" => g.neighborhood(usize::MAX),
            "multi" => g
                .multi_neighborhood(&[usize::MAX])
                .map(|mut r| r.neighborhoods.remove(0)),
            "k_hop" => g.k_hop_neighborhood(usize::MAX, 0),
            _ => g.unified_neighborhood(&[usize::MAX], 0),
        };
        println!(
            "unknown {method}: admitted={}",
            result
                .map(|r| r.node_set().contains(&usize::MAX))
                .unwrap_or(false)
        );
    }
    Ok(())
}
