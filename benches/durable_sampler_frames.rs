//! Matched durable foreach timing and requested-allocation observations.
//! Journal setup and acceptance are outside the measured native execution.
use groggy::{
    algorithms::{builder::StepSamplePipeline, AlgorithmParams, AlgorithmSpec, Context},
    AttrValue, BatchNodeRef, DurableGraph, Graph, GraphBatch,
};
use serde_json::json;
use std::time::Instant;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
fn allocate(size: usize) {
    let live = LIVE.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(live, Relaxed);
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(size, Relaxed);
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            allocate(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if !p.is_null() {
            allocate(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout);
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, old: Layout, size: usize) -> *mut u8 {
        let p = System.realloc(p, old, size);
        if !p.is_null() {
            LIVE.fetch_sub(old.size(), Relaxed);
            allocate(size);
        }
        p
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn main() -> anyhow::Result<()> {
    let mut cases = Vec::new();
    for count in [100, 1000, 5000] {
        for writes in [false, true] {
            let mut body =
                vec![json!({"id":"core.init_nodes","params":{"value":1,"target":"value"}})];
            if writes {
                body.push(json!({"id":"core.attach_node_attr","params":{"source":"value","attr":"counter","effective_at":20}}));
            }
            let mut params = AlgorithmParams::new();
            params.set_text("steps",json!({"atomic":true,"steps":[
                {"id":"sample.iterate_nodes","params":{"target":"seeds"}},
                {"id":"sample.for_each","params":{"source":"seeds","target":"__sample_output__","body":body}}
            ]}).to_string());
            let sampler = StepSamplePipeline::try_from_spec(&AlgorithmSpec {
                id: "builder.sample_pipeline".into(),
                params,
            })?;
            let mut samples = Vec::new();
            for sample in 0..7 {
                let mut graph = Graph::new();
                graph.apply_batch(
                    GraphBatch {
                        add_nodes: count,
                        node_attrs: [(
                            "counter".into(),
                            (0..count)
                                .map(|i| (BatchNodeRef::Added(i), AttrValue::Int(0)))
                                .collect(),
                        )]
                        .into(),
                        effective_at: Some(0),
                        ..Default::default()
                    },
                    0,
                    "fixture".into(),
                    "bench".into(),
                )?;
                let directory = tempfile::tempdir()?;
                let path = directory.path().join("graph");
                let mut store = DurableGraph::create_from_graph(&path, &graph, None)?;
                let selected = store.read_view()?;
                let plan = sampler.prepare_durable(&store, &selected)?;
                let mut ctx = Context::new();
                let baseline = LIVE.load(Relaxed);
                PEAK.store(baseline, Relaxed);
                CALLS.store(0, Relaxed);
                BYTES.store(0, Relaxed);
                let started = Instant::now();
                let prepared = plan.execute(&mut ctx)?;
                let elapsed = started.elapsed().as_nanos();
                let calls = CALLS.load(Relaxed);
                let bytes = BYTES.load(Relaxed);
                let peak = PEAK.load(Relaxed).saturating_sub(baseline);
                let remaining = LIVE.load(Relaxed).saturating_sub(baseline);
                let results = prepared.accept(&mut store)?;
                assert_eq!(results.len(), count);
                let mut checksum = 0usize;
                for (id, result) in results.iter().enumerate() {
                    assert_eq!(result.node_ids(), vec![id]);
                    assert_eq!(
                        result.node_attr(id, &"counter".into())?,
                        Some(AttrValue::Int(0))
                    );
                    checksum += id;
                }
                assert_eq!(checksum, count * (count - 1) / 2);
                assert_eq!(
                    store.read_view()?.node_attr(0, &"counter".into())?,
                    Some(AttrValue::Int(i64::from(writes)))
                );
                if sample >= 2 {
                    samples.push(json!({"execute_ns":elapsed,"allocation_calls":calls,"requested_bytes":bytes,"peak_additional_requested_bytes":peak,"end_additional_requested_bytes":remaining,"checksum":checksum}));
                }
            }
            let mut medians = serde_json::Map::new();
            for key in [
                "execute_ns",
                "allocation_calls",
                "requested_bytes",
                "peak_additional_requested_bytes",
                "end_additional_requested_bytes",
            ] {
                let mut values: Vec<_> = samples
                    .iter()
                    .map(|s| s[key].as_u64().expect("measurement fits u64"))
                    .collect();
                values.sort_unstable();
                medians.insert(key.into(), json!(values[values.len() / 2]));
            }
            cases.push(json!({"nodes":count,"edges":0,"writes":writes,"samples":samples,"medians":medians}));
        }
    }
    let path = std::env::var("GROGGY_SAMPLER_PROFILE")
        .unwrap_or_else(|_| "durable-sampler-frames.json".into());
    anyhow::ensure!(
        !std::path::Path::new(&path).exists(),
        "output already exists"
    );
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(
            &json!({"scope":"Isolated-node singleton foreach on durable sampler native execution. Five samples after two warmups, fresh equal source for each. Setup, plan capture, acceptance, correctness checks and journal I/O excluded from timing/counters. System allocator requested-byte counters include instrumentation overhead; exclude allocator overhead/RSS. No production budget or broad scale guarantee.","cases":cases}),
        )?,
    )?;
    println!("Wrote {path}");
    Ok(())
}
