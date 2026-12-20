//! Bounded history-capture cost, separated from snapshot/index reconstruction.
//! Setup, journal I/O and publication are excluded from measured operations.
use groggy::{
    algorithms::{global_registry, Context, Pipeline, PipelineBuilder},
    AttrValue, DurableGraph, Graph,
};
use serde_json::{json, Value};
use std::{hint::black_box, time::Instant};
fn program(steps: Value) -> anyhow::Result<Pipeline> {
    PipelineBuilder::new()
        .with_algorithm("builder.step_pipeline", |p| {
            p.set_text("steps", json!({"atomic":true,"steps":steps}).to_string());
        })
        .build(global_registry())
}
fn main() -> anyhow::Result<()> {
    let mut cases = Vec::new();
    for versions in [1, 100, 1000, 10000] {
        let mut g = Graph::new();
        g.insert_nodes(1)?;
        for value in 1..versions {
            g.set_node_attr(0, "value".into(), AttrValue::Int(value as i64))?;
        }
        let directory = tempfile::tempdir()?;
        let mut store =
            DurableGraph::create_from_graph(&directory.path().join("history.journal"), &g, None)?;
        let selected = store.read_view()?;
        let ordinary =
            program(json!([{"id":"core.init_nodes","params":{"value":1,"target":"values"}}]))?;
        let temporal = program(json!([
            {"id":"temporal.snapshot_at","params":{"state_id":versions,"output":"saved"}},
            {"id":"temporal.window_aggregate","params":{"attr":"value","function":"count","start":0,"end":versions,"output":"count"}}
        ]))?;
        let mut samples = Vec::new();
        for sample in 0..12 {
            let started = Instant::now();
            let plain = ordinary.prepare_durable(&store, &selected)?;
            let ordinary_prepare = started.elapsed().as_nanos();
            black_box(&plain);
            drop(plain);
            let started = Instant::now();
            let plan = temporal.prepare_durable(&store, &selected)?;
            let history_prepare = started.elapsed().as_nanos();
            let started = Instant::now();
            let prepared = plan.execute(&mut Context::new())?;
            let history_execute = started.elapsed().as_nanos();
            // Read-only acceptance must not add a version or journal record.
            let bytes = std::fs::metadata(directory.path().join("history.journal"))?.len();
            prepared.accept(&mut store)?;
            assert_eq!(store.graph()?.current_state_id(), versions);
            assert_eq!(
                std::fs::metadata(directory.path().join("history.journal"))?.len(),
                bytes
            );
            if sample >= 3 {
                samples.push(json!({"ordinary_prepare_ns":ordinary_prepare,"history_prepare_ns":history_prepare,"history_execute_ns":history_execute}));
            }
        }
        let mut medians = serde_json::Map::new();
        for key in [
            "ordinary_prepare_ns",
            "history_prepare_ns",
            "history_execute_ns",
        ] {
            let mut values: Vec<_> = samples
                .iter()
                .map(|s| s[key].as_u64().expect("duration"))
                .collect();
            values.sort_unstable();
            medians.insert(key.into(), json!(values[values.len() / 2]));
        }
        cases.push(
            json!({"accepted_versions":versions,"nodes":1,"samples":samples,"medians":medians}),
        );
    }
    let path = std::env::var("GROGGY_TEMPORAL_PROFILE")
        .unwrap_or_else(|_| "retained-temporal-baseline.json".into());
    anyhow::ensure!(
        !std::path::Path::new(&path).exists(),
        "output already exists"
    );
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&json!({
            "scope":"One-node first-parent histories. Nine measurements after three warmups. Setup, pipeline compilation, journal initialization, acceptance and metadata checks excluded from timings. Preparation includes source validation. Temporal execution includes one full snapshot and one count index. No historical speedup, RSS/allocation, production budget or scale guarantee.",
            "capture":"Only programs requiring retained history capture accepted commit references; O(retained states) preparation metadata, shared delta values and frozen source groups. No raw pool/history writer transfer.",
            "cases":cases
        }))?,
    )?;
    println!("Wrote {path}");
    Ok(())
}
