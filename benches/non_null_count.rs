//! Same-result value-count timing/allocation controls; fixture creation is excluded.
use groggy::{storage::array::BaseArray, subgraphs::hierarchical::AggregationFunction, AttrValue};
use serde_json::json;
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct Allocator;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(size, Ordering::Relaxed);
        System.realloc(ptr, layout, size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

// Retained former algorithm for same-binary matched controls, not a production path.
fn former_numeric_summary(values: &[AttrValue]) -> HashMap<String, f64> {
    let numbers: Vec<f64> = values
        .iter()
        .filter_map(|value| match value {
            AttrValue::Int(value) => Some(*value as f64),
            AttrValue::Float(value) => Some(f64::from(*value)),
            AttrValue::Float64(value) => Some(*value),
            _ => None,
        })
        .collect();
    if numbers.is_empty() {
        return HashMap::new();
    }
    let mut output = HashMap::new();
    let count = numbers.len() as f64;
    let sum: f64 = numbers.iter().sum();
    output.insert("count".into(), count);
    output.insert("sum".into(), sum);
    output.insert("mean".into(), sum / count);
    output.insert(
        "min".into(),
        numbers.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
    );
    output.insert(
        "max".into(),
        numbers.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
    );
    output
}

fn main() {
    let mut cases = Vec::new();
    for size in [0, 1, 1_000, 100_000, 1_000_000] {
        for null_period in [1, 3, usize::MAX] {
            let values: Vec<_> = (0..size)
                .map(|i| {
                    if null_period != usize::MAX && i % null_period == 0 {
                        AttrValue::Null
                    } else {
                        AttrValue::Text("non-numeric observation".into())
                    }
                })
                .collect();
            let expected = if null_period == usize::MAX {
                size
            } else {
                size - size.div_ceil(null_period)
            };
            let array = BaseArray::new(values.clone());
            for operation in ["array", "aggregation"] {
                let evaluate = || match operation {
                    "array" => black_box(&array).count(),
                    _ => match AggregationFunction::Count.aggregate(black_box(&values)) {
                        Ok(AttrValue::Int(value)) => value as usize,
                        value => panic!("unexpected count result: {value:?}"),
                    },
                };
                assert_eq!(evaluate(), expected);
                let mut times = Vec::with_capacity(7);
                for _ in 0..7 {
                    let calls = CALLS.load(Ordering::Relaxed);
                    let bytes = BYTES.load(Ordering::Relaxed);
                    let start = Instant::now();
                    let result = black_box(evaluate());
                    let elapsed = start.elapsed();
                    assert_eq!(CALLS.load(Ordering::Relaxed) - calls, 0);
                    assert_eq!(BYTES.load(Ordering::Relaxed) - bytes, 0);
                    assert_eq!(result, expected);
                    times.push(elapsed.as_secs_f64());
                }
                cases.push(json!({
                    "slots": size, "null_period": if null_period == usize::MAX { None } else { Some(null_period) },
                    "operation": operation, "count": expected, "seconds": times,
                    "allocation_calls": 0, "requested_bytes": 0,
                }));
            }
        }
    }
    let mut summary_cases = Vec::new();
    for size in [0usize, 1_000, 100_000, 1_000_000] {
        for fractional in [false, true] {
            let values: Vec<_> = (0..size)
                .map(|i| {
                    if fractional {
                        AttrValue::Float64((i % 97) as f64 + 0.5)
                    } else {
                        AttrValue::Int((i % 97) as i64)
                    }
                })
                .collect();
            let input = groggy::storage::array::base::BaseArray::from_attr_values(values);
            let expected = former_numeric_summary(input.data());
            assert_eq!(input.describe(), expected);
            for operation in ["former", "shared"] {
                let evaluate = || {
                    if operation == "former" {
                        former_numeric_summary(black_box(input.data()))
                    } else {
                        black_box(&input).describe()
                    }
                };
                assert_eq!(evaluate(), expected);
                let mut samples = Vec::with_capacity(7);
                for _ in 0..7 {
                    let calls = CALLS.load(Ordering::Relaxed);
                    let bytes = BYTES.load(Ordering::Relaxed);
                    let start = Instant::now();
                    let output = black_box(evaluate());
                    let seconds = start.elapsed().as_secs_f64();
                    let allocations = CALLS.load(Ordering::Relaxed) - calls;
                    let requested = BYTES.load(Ordering::Relaxed) - bytes;
                    assert_eq!(output, expected);
                    samples.push(json!({"seconds": seconds, "allocation_calls": allocations, "requested_bytes": requested}));
                }
                summary_cases.push(json!({"slots":size,"fractional":fractional,"operation":operation,"samples":samples}));
            }
        }
    }
    println!(
        "{}",
        json!({
            "scope": "Same-binary corrected non-null counts on numeric-independent text/Null inputs; 7 observations/case after warmup, fixture excluded. System allocation calls/requested bytes are not RSS. Not a before/after speedup or latency budget; the previous incorrect meta count used O(1) length instead of scanning values.",
            "cases": cases,
            "numeric_summary_scope": "Same-binary former projection/naive algorithm versus current public numeric summary. Bounded integral/half-integral fixtures have identical outputs; seven observations after warmup, construction excluded. Correctness corrections for compact integers/cancellation/IEEE are separate regression cases. Allocation calls/volume include result maps, not RSS or peak heap. No universal speed guarantee.",
            "numeric_summaries": summary_cases,
        })
    );
}
