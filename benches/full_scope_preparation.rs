//! Same-binary allocation control for the full immutable algorithm-input factory.
use groggy::{ownership::OwnerCell, subgraphs::Subgraph, Graph};
use serde_json::json;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::Instant,
};
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
fn allocated(size: usize) {
    let live = LIVE.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(live, Relaxed);
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(size, Relaxed);
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let next = System.realloc(ptr, layout, size);
        if !next.is_null() {
            LIVE.fetch_sub(layout.size(), Relaxed);
            allocated(size);
        }
        next
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn legacy(owner: Arc<OwnerCell<Graph>>) -> groggy::GraphResult<Subgraph> {
    let graph = owner.borrow();
    let nodes = graph.node_ids_set();
    let edges = graph.edge_ids_set();
    drop(graph);
    Subgraph::new_with_simple_id(owner, nodes, edges, "full_graph_view".into(), 0).freeze()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for n in [1_000usize, 10_000] {
        for held in [false, true] {
            let mut graph = Graph::new();
            graph.add_nodes(n)?;
            graph.add_edges(
                &(0..n)
                    .flat_map(|i| [(i, (i + 1) % n), (i, (i + 7) % n)])
                    .collect::<Vec<_>>(),
            )?;
            let owner = Arc::new(OwnerCell::new(graph));
            let head = owner.borrow().current_state_id();
            let pin = if held {
                Some(owner.borrow().view()?)
            } else {
                None
            };
            for repeat in 0..5 {
                let order = if repeat % 2 == 0 {
                    ["legacy", "shared"]
                } else {
                    ["shared", "legacy"]
                };
                for method in order {
                    let baseline = LIVE.load(Relaxed);
                    PEAK.store(baseline, Relaxed);
                    CALLS.store(0, Relaxed);
                    BYTES.store(0, Relaxed);
                    let start = Instant::now();
                    let result = if method == "legacy" {
                        legacy(owner.clone())?
                    } else {
                        Subgraph::full_view(owner.clone())?
                    };
                    let seconds = start.elapsed().as_secs_f64();
                    let calls = CALLS.load(Relaxed);
                    let bytes = BYTES.load(Relaxed);
                    let peak = PEAK.load(Relaxed).saturating_sub(baseline);
                    assert_eq!(result.node_count(), n);
                    assert_eq!(result.edge_count(), 2 * n);
                    assert_eq!(owner.borrow().current_state_id(), head);
                    if let Some(pin) = &pin {
                        assert!(std::ptr::eq(
                            result
                                .frozen_view()
                                .expect("frozen")
                                .read_state()
                                .snapshot(),
                            pin.read_state().snapshot(),
                        ));
                    }
                    black_box(&result);
                    drop(result);
                    cases.push(
                        json!({"nodes":n,"edges":2*n,"held_capture":held,"repeat":repeat,
                        "method":method,"seconds":seconds,"allocation_calls":calls,
                        "requested_bytes":bytes,"peak_additional_requested_bytes":peak}),
                    );
                }
            }
            drop(pin);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "scope":"Native release, same-binary old/new full-scope preparation; ring+chords, automatic accepted fixture. Includes current capture if not held; excludes fixture, assertions, result destruction and compilation. Timings include allocator instrumentation and concurrent machine-load effects; requested allocation bytes are not RSS or allocator overhead. No mutation/publication by preparation.",
            "cases":cases
        }))?
    );
    Ok(())
}
