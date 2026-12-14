//! Captured input, first-use read indexes and complete native algorithm allocations.
use groggy::{
    algorithms::{
        centrality::PageRank,
        community::{ComponentMode, ConnectedComponents},
        Algorithm, AlgorithmOutput, Context,
    },
    ownership::OwnerCell,
    state::PinnedReadState,
    subgraphs::Subgraph,
    Graph,
};
use serde_json::{json, Value};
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

fn measured<T>(call: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<(T, Value)> {
    let baseline = LIVE.load(Relaxed);
    PEAK.store(baseline, Relaxed);
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    let start = Instant::now();
    let result = call()?;
    let seconds = start.elapsed().as_secs_f64();
    let calls = CALLS.load(Relaxed);
    let bytes = BYTES.load(Relaxed);
    let peak = PEAK.load(Relaxed).saturating_sub(baseline);
    Ok((
        result,
        json!({"seconds":seconds,"allocation_calls":calls,
        "requested_bytes":bytes,"peak_additional_requested_bytes":peak}),
    ))
}
fn visit(pin: &PinnedReadState, n: usize, neighbors: bool, incident: bool) -> usize {
    let mut count = 0;
    for id in 0..n {
        if neighbors {
            count += pin.neighbors(id).expect("active node").len();
            black_box(pin.neighbor_edges(id).expect("active node"));
        }
        if incident {
            count += pin.incident_edges(id).expect("active node").len();
        }
    }
    black_box(count)
}
fn main() -> anyhow::Result<()> {
    let mut cases = Vec::new();
    for n in [1_000usize, 10_000, 100_000] {
        let mut graph = Graph::new();
        graph.add_nodes(n)?;
        let half = n / 2;
        graph.add_edges(
            &(0..n)
                .flat_map(|i| {
                    let base = (i / half) * half;
                    let row = i % half;
                    [
                        (i, base + (row + 1) % half),
                        (i, base + (row / 2 + 7) % half),
                    ]
                })
                .collect::<Vec<_>>(),
        )?;
        let owner = Arc::new(OwnerCell::new(graph));
        let head = owner.borrow().current_state_id();
        let phases = [
            "capture",
            "capture_neighbors",
            "capture_incident",
            "capture_both",
            "first_neighbors",
            "first_incident",
            "repeat_both",
            "pagerank",
            "components",
        ];
        for repeat in 0..5 {
            let order: Vec<_> = if repeat % 2 == 0 {
                phases.to_vec()
            } else {
                phases.iter().rev().copied().collect()
            };
            for phase in order {
                let mut metrics = match phase {
                    "pagerank" | "components" => {
                        let algo: Box<dyn Algorithm> = if phase == "pagerank" {
                            Box::new(PageRank::new(0.85, 100, 1e-8, None, "out".into())?)
                        } else {
                            Box::new(ConnectedComponents::new(ComponentMode::Weak, "out".into()))
                        };
                        let ((result, outputs), metrics) = measured(|| {
                            let scope = Subgraph::full_view(owner.clone())?;
                            let mut ctx = Context::new();
                            ctx.set_persist_results(false);
                            let result = algo.execute(&mut ctx, scope)?.freeze()?;
                            Ok((result, ctx.take_outputs()))
                        })?;
                        assert_eq!(result.node_count(), n);
                        if phase == "pagerank" {
                            let AlgorithmOutput::NodeScores(scores) =
                                &outputs["centrality.pagerank.scores"]
                            else {
                                panic!("scores")
                            };
                            assert_eq!(scores.len(), n);
                            assert!(scores.iter().all(|(_, s)| s.is_finite() && *s >= 0.));
                            assert!(
                                (scores.iter().map(|(_, s)| s).sum::<f64>() - 1.).abs() < 1e-10
                            );
                        } else {
                            let AlgorithmOutput::Components(groups) =
                                &outputs["community.connected_components.components"]
                            else {
                                panic!("components")
                            };
                            assert_eq!(groups.len(), 2);
                            let mut ids: Vec<_> = groups.iter().flatten().copied().collect();
                            ids.sort_unstable();
                            assert_eq!(ids, (0..n).collect::<Vec<_>>());
                        }
                        drop((result, outputs));
                        metrics
                    }
                    "first_neighbors" | "first_incident" | "repeat_both" => {
                        let pin = owner.borrow().pin_current_state()?;
                        if phase == "repeat_both" {
                            visit(&pin, n, true, true);
                        }
                        let (_, metrics) = measured(|| {
                            Ok(visit(
                                &pin,
                                n,
                                phase != "first_incident",
                                phase != "first_neighbors",
                            ))
                        })?;
                        metrics
                    }
                    _ => {
                        let (pin, metrics) = measured(|| {
                            let pin = owner.borrow().pin_current_state()?;
                            visit(
                                &pin,
                                n,
                                phase == "capture_neighbors" || phase == "capture_both",
                                phase == "capture_incident" || phase == "capture_both",
                            );
                            Ok(pin)
                        })?;
                        assert_eq!(pin.existence().nodes().len(), n);
                        drop(pin);
                        metrics
                    }
                };
                assert_eq!(owner.borrow().current_state_id(), head);
                assert!(!owner.borrow().has_uncommitted_changes());
                metrics["nodes"] = json!(n);
                metrics["edges"] = json!(2 * n);
                metrics["repeat"] = json!(repeat);
                metrics["phase"] = json!(phase);
                cases.push(metrics);
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"cases":cases,
        "scope":"Single-process release allocator controls; two undirected ring/chord components, 2N edge instances, no user properties. Capture phases include current state and optional full traversal. First-index phases exclude capture; repeat_both excludes capture and first uses. Kernels include fresh full capture, Context, native unweighted execution, outputs and frozen continuation; exclude fixture, assertions, destruction and Python/FFI. Allocator instrumentation affects times. Requested allocation/peak bytes are not RSS or allocator overhead; external machine load continues. Five repetitions, alternating phase order; no mutation/publication."}))?
    );
    Ok(())
}
