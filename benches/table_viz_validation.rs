//! Matched requested-allocation and instrumented timing controls for native exports.
use groggy::{
    storage::{
        array::BaseArray,
        table::{BaseTable, EdgesTable, GraphTable, NodesTable},
    },
    viz::streaming::DataSource,
    AttrValue,
};
use serde_json::json;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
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
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            allocate(layout.size());
        }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() {
            allocate(layout.size());
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, old: Layout, size: usize) -> *mut u8 {
        let ptr = System.realloc(ptr, old, size);
        if !ptr.is_null() {
            LIVE.fetch_sub(old.size(), Relaxed);
            allocate(size);
        }
        ptr
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for nodes in [1_000usize, 10_000] {
        for width in [0, 256] {
            let node_table = NodesTable::from_base_table(BaseTable::from_columns(
                std::collections::HashMap::from([
                    (
                        "node_id".into(),
                        BaseArray::from_attr_values(
                            (0..nodes).map(|id| AttrValue::Int(id as i64)).collect(),
                        ),
                    ),
                    (
                        "payload".into(),
                        BaseArray::from_attr_values(
                            (0..nodes)
                                .map(|_| AttrValue::Float64Vec(vec![0.25; width]))
                                .collect(),
                        ),
                    ),
                ]),
            )?)?;
            let edges = EdgesTable::new((1..nodes).map(|id| (id - 1, id - 1, id)).collect());
            let table = GraphTable::new(node_table, edges);
            let inputs: [(&str, &dyn DataSource); 3] = [
                ("nodes", table.nodes()),
                ("edges", table.edges()),
                ("graph", &table),
            ];
            for (mode, source) in inputs {
                let mut samples = Vec::new();
                for observation in 0..7 {
                    let baseline = LIVE.load(Relaxed);
                    PEAK.store(baseline, Relaxed);
                    CALLS.store(0, Relaxed);
                    BYTES.store(0, Relaxed);
                    let start = Instant::now();
                    std::hint::black_box(source).validate()?;
                    let seconds = start.elapsed().as_secs_f64();
                    let peak = PEAK.load(Relaxed).saturating_sub(baseline);
                    let calls = CALLS.load(Relaxed);
                    let bytes = BYTES.load(Relaxed);
                    if observation >= 2 {
                        samples.push(json!({"seconds":seconds,"allocation_calls":calls,"requested_bytes":bytes,"peak_additional_requested_bytes":peak}));
                    }
                }
                cases.push(json!({"nodes":nodes,"edges":nodes-1,"vector_width":width,"mode":mode,"samples":samples}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "scope":"Native structural-only validation: node/edge/graph tables, 1k/10k chain, 0/256-wide node vector properties; two warmups/five measured calls. Fixture construction and sample serialization excluded. Requested Rust allocator bytes/calls and instrumented timings; no RSS/allocator overhead, historical speedup, payload export, render/server/Python or production budget claim.","cases":cases
        }))?
    );
    Ok(())
}
