//! Matched bulk versus repeated-concatenation controls; not a placeholder baseline.
use groggy::storage::{matrix::collection::MatrixArray, GraphMatrix};
use serde_json::json;
use std::alloc::{GlobalAlloc, Layout, System};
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

fn repeated(input: &MatrixArray) -> groggy::GraphResult<GraphMatrix> {
    let mut result = input.as_slice()[0].materialize()?;
    for matrix in input.as_slice().iter().skip(1) {
        result = result.concatenate(matrix, 0)?;
    }
    Ok(result)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for sparse in [false, true] {
        for count in [1, 10, 100] {
            let mut matrices = Vec::new();
            for index in 0..count {
                let matrix = if sparse {
                    let values = (0..32).map(|r| ((r + index) % 17 + 1) as f64).collect();
                    let columns = (0..32).map(|r| r % 32).collect();
                    GraphMatrix::from_csr(32, 32, values, columns, (0..=32).collect())?
                } else {
                    GraphMatrix::from_row_major_data(
                        (0..1024).map(|v| ((v + index) % 97) as f64).collect(),
                        32,
                        32,
                        None,
                    )?
                };
                matrices.push(matrix);
            }
            let input = MatrixArray::new(matrices);
            let bulk = input.stack()?;
            let control = repeated(&input)?;
            assert_eq!(bulk.to_vec()?, control.to_vec()?);
            let checksum = bulk.sum()?;
            let mut samples = Vec::new();
            for repeat in 0..7 {
                for algorithm in if repeat % 2 == 0 {
                    ["bulk", "repeated"]
                } else {
                    ["repeated", "bulk"]
                } {
                    let calls = CALLS.load(Ordering::Relaxed);
                    let bytes = BYTES.load(Ordering::Relaxed);
                    let start = Instant::now();
                    let output = if algorithm == "bulk" {
                        black_box(&input).stack()?
                    } else {
                        repeated(black_box(&input))?
                    };
                    let seconds = start.elapsed().as_secs_f64();
                    let allocation_calls = CALLS.load(Ordering::Relaxed) - calls;
                    let requested_bytes = BYTES.load(Ordering::Relaxed) - bytes;
                    assert_eq!(output.shape(), (count * 32, 32));
                    assert_eq!(output.is_sparse(), sparse);
                    assert_eq!(output.sum()?, checksum);
                    samples.push(json!({"algorithm":algorithm,"seconds":seconds,"allocation_calls":allocation_calls,"requested_bytes":requested_bytes,"checksum":checksum}));
                }
            }
            cases.push(
                json!({"matrices":count,"input_shape":[32,32],"sparse":sparse,"samples":samples}),
            );
        }
    }
    println!(
        "{}",
        json!({"scope":"Same-binary bulk native MatrixArray.stack versus repeated correct native concatenate. Seven observations per algorithm, alternating order; owned output/metadata construction timed, fixture/warmup/checks/drop excluded. Requested allocation calls/bytes are not RSS or peak memory. No Python/GIL or universal speed claim; former placeholder returned one input and is not a valid baseline.","cases":cases})
    );
    Ok(())
}
