//! Actual compatibility-handle cost against canonical owned captured handles.
use groggy::{traits::GraphEntity, types::EntityId, AttrValue, Graph};
use serde_json::json;
use std::{collections::HashMap, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for count in [128usize, 4_096] {
        let mut graph = Graph::new_directed_manual();
        let nodes = graph.add_nodes(count)?;
        graph.add_edges(&nodes.windows(2).map(|p| (p[0], p[1])).collect::<Vec<_>>())?;
        graph.set_node_attrs(HashMap::from([(
            "score".into(),
            nodes
                .iter()
                .map(|&id| (id, AttrValue::Float64(id as f64 + 0.25)))
                .collect(),
        )]))?;
        let owner = graph.into_shared();
        let scope = groggy::subgraphs::Subgraph::full_view(owner.clone())?;
        let view = scope.frozen_view().expect("captured fixture");
        let key = "score".into();
        let expected = count as f64 * (count - 1) as f64 / 2.0 + count as f64 * 0.25;
        let canonical = view.node_accessor();
        // Warm and retain both membership ordering caches before timing.
        assert_eq!(scope.related_entities()?.len(), count);
        assert_eq!(canonical.iter().count(), count);
        let mut samples = Vec::new();
        for repeat in 0..7 {
            for step in 0..2 {
                let bridge = (repeat + step) % 2 == 1;
                if bridge {
                    let start = Instant::now();
                    let result = scope.related_entities()?;
                    let construction = start.elapsed().as_secs_f64();
                    let start = Instant::now();
                    let values: Vec<_> = result
                        .iter()
                        .map(|node| node.get_attribute(&key))
                        .collect::<groggy::GraphResult<_>>()?;
                    let scan = start.elapsed().as_secs_f64();
                    assert_eq!(result.len(), count);
                    let total: f64 = values
                        .iter()
                        .map(|value| match value {
                            Some(AttrValue::Float64(value)) => *value,
                            _ => panic!("unexpected value"),
                        })
                        .sum();
                    assert_eq!(total, expected);
                    for ((node, value), &id) in result.iter().zip(&values).zip(&nodes) {
                        assert_eq!(node.entity_id(), EntityId::Node(id));
                        assert_eq!(*value, Some(AttrValue::Float64(id as f64 + 0.25)));
                        let captured = node.captured_view().expect("captured bridge source");
                        assert_eq!(captured.source_id(), view.source_id());
                        assert_eq!(captured.write_state_id(), view.write_state_id());
                    }
                    samples.push(json!({"path":"graph_entity_bridge","construction_seconds":construction,"scan_seconds":scan}));
                    drop((result, values));
                } else {
                    let start = Instant::now();
                    let result: Vec<_> = canonical.iter().collect();
                    let construction = start.elapsed().as_secs_f64();
                    let start = Instant::now();
                    let values: Vec<_> = result.iter().map(|node| node.get(&key)).collect();
                    let scan = start.elapsed().as_secs_f64();
                    assert_eq!(result.len(), count);
                    let total: f64 = values
                        .iter()
                        .map(|value| match value {
                            Some(AttrValue::Float64(value)) => *value,
                            _ => panic!("unexpected value"),
                        })
                        .sum();
                    assert_eq!(total, expected);
                    for ((node, value), &id) in result.iter().zip(&values).zip(&nodes) {
                        assert_eq!(node.id(), id);
                        assert_eq!(*value, Some(AttrValue::Float64(id as f64 + 0.25)));
                    }
                    samples.push(json!({"path":"canonical_handles","construction_seconds":construction,"scan_seconds":scan}));
                    drop((result, values));
                }
            }
        }
        cases.push(json!({"nodes":count,"samples":samples}));
    }
    println!(
        "{}",
        json!({"scope":"Current correct frozen handles versus GraphEntity compatibility boxes. Two directed chain sizes, seven observations/path alternating. Construction includes owned handle vectors; scan includes owned value vectors. Capture,fixture,warmup,verification and final destruction excluded. Different interfaces include real boxing/validation/dynamic dispatch; no old broken-empty baseline,allocation/RSS/peak or production budget claim.","cases":cases})
    );
    Ok(())
}
