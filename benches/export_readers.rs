//! Matched requested-allocation and instrumented timing controls for native exports.
use groggy::{subgraphs::Subgraph, types::GraphType, AttrValue, Graph};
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
            let mut graph = Graph::new_with_type_manual(GraphType::Directed);
            graph.add_nodes(nodes)?;
            for i in 1..nodes {
                graph.add_edge(i - 1, i)?;
            }
            graph.set_node_attrs(std::collections::HashMap::from([(
                "payload".into(),
                (0..nodes)
                    .map(|id| (id, AttrValue::Float64Vec(vec![0.25; width])))
                    .collect(),
            )]))?;
            let owner = graph.into_shared();
            let live = Subgraph::from_nodes(owner.clone(), (0..nodes).collect(), "fixture".into())?;
            let frozen =
                Subgraph::from_frozen_view(owner.clone(), live.pin_view()?, "fixture".into());
            let head = owner.borrow().current_state_id();
            for mode in ["live_graph", "live_subgraph", "frozen_subgraph"] {
                let mut samples = Vec::new();
                for iteration in 0..7 {
                    let baseline = LIVE.load(Relaxed);
                    PEAK.store(baseline, Relaxed);
                    CALLS.store(0, Relaxed);
                    BYTES.store(0, Relaxed);
                    let start = Instant::now();
                    let result = match mode {
                        "live_graph" => owner.borrow().to_networkx()?,
                        "live_subgraph" => live.to_networkx()?,
                        _ => frozen.to_networkx()?,
                    };
                    let seconds = start.elapsed().as_secs_f64();
                    let peak = PEAK.load(Relaxed).saturating_sub(baseline);
                    let calls = CALLS.load(Relaxed);
                    let bytes = BYTES.load(Relaxed);
                    assert_eq!(result.nodes.len(), nodes);
                    assert_eq!(result.edges.len(), nodes - 1);
                    assert!(result.directed);
                    assert!(result
                        .nodes
                        .iter()
                        .all(|node| node.attributes.contains_key("payload")));
                    assert_eq!(owner.borrow().current_state_id(), head);
                    drop(result);
                    if iteration >= 2 {
                        samples.push(json!({"seconds":seconds,"allocation_calls":calls,
                        "requested_bytes":bytes,"peak_additional_requested_bytes":peak}));
                    }
                }
                cases.push(json!({"nodes":nodes,"edges":nodes-1,"vector_width":width,"mode":mode,"samples":samples}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "scope":"Directed chains, selected full membership; two warmups and five measured calls. Setup/capture/assertions/drops outside measurement. Process-wide requested Rust allocations, not RSS or allocator overhead. Counter instrumentation affects timings; compare only matched instrumented binaries. No Python/NetworkX execution is timed.",
            "cases":cases
        }))?
    );
    Ok(())
}
