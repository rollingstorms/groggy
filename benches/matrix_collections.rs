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
    if std::env::args().any(|arg| arg == "--callbacks") {
        return callback_cases();
    }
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

// Correct per-cell control for callback preparation, including shape/labels that
// the former Python implementation lost. This is not a broken-output baseline.
fn callback_reference(input: &GraphMatrix) -> groggy::GraphResult<GraphMatrix> {
    use groggy::storage::array::NumArray;
    let (rows, cols) = input.shape();
    let mut columns = Vec::with_capacity(cols);
    for col in 0..cols {
        let mut values = Vec::with_capacity(rows);
        for row in 0..rows {
            values.push(input.get_checked(row, col)? + 1.0);
        }
        columns.push(NumArray::new(values));
    }
    let mut output = if cols == 0 {
        GraphMatrix::<f64>::try_zeros(rows, cols)?
    } else {
        GraphMatrix::from_arrays(columns)?
    };
    output.set_column_names(input.column_names().to_vec());
    output.set_row_labels(input.row_labels().map(<[String]>::to_vec));
    Ok(output)
}
fn callback_bulk(input: &GraphMatrix) -> groggy::GraphResult<GraphMatrix> {
    let data = input.callback_data()?;
    let values = data.values().iter().map(|v| v + 1.0).collect();
    data.apply(values)
}
fn callback_wire(input: &GraphMatrix) -> groggy::GraphResult<GraphMatrix> {
    let prepared = input.numerical_data()?.into_matrix()?;
    callback_bulk(&prepared)?.numerical_data()?.into_matrix()
}
fn callback_direct_wire(input: &GraphMatrix) -> groggy::GraphResult<GraphMatrix> {
    let data = input.callback_snapshot()?.into_callback_data()?;
    let values = data.values().iter().map(|v| v + 1.0).collect();
    data.apply_data(values)?.into_matrix()
}
fn callback_cases() -> Result<(), Box<dyn std::error::Error>> {
    let algorithms = [
        "bulk_payload",
        "correct_per_cell",
        "owned_wire",
        "direct_wire",
    ];
    let execute = |algorithm: &str, input: &GraphMatrix| match algorithm {
        "bulk_payload" => callback_bulk(input),
        "correct_per_cell" => callback_reference(input),
        "owned_wire" => callback_wire(input),
        _ => callback_direct_wire(input),
    };
    let mut cases = Vec::new();
    for sparse in [false, true] {
        for (rows, cols) in [(0, 32), (32, 0), (32, 32), (512, 32)] {
            let mut input = GraphMatrix::<f64>::try_zeros(rows, cols)?;
            for row in 0..rows {
                if cols != 0 {
                    input.set(row, row % cols, (row % 7 + 1) as f64)?;
                }
            }
            input.set_column_names((0..cols).map(|i| format!("c{}", i % 3)).collect());
            input.set_row_labels(Some((0..rows).map(|i| format!("r{i}")).collect()));
            if sparse {
                input = input.to_csr()?;
            }
            let expected: Vec<_> = input.to_vec()?.into_iter().map(|v| v + 1.0).collect();
            let verify = |output: &GraphMatrix| -> groggy::GraphResult<()> {
                assert_eq!(output.shape(), (rows, cols));
                assert_eq!(output.column_names(), input.column_names());
                assert_eq!(output.row_labels(), input.row_labels());
                assert!(!output.is_sparse());
                assert_eq!(output.to_vec()?, expected);
                Ok(())
            };
            for algorithm in algorithms {
                verify(&execute(algorithm, &input)?)?;
            }
            let mut samples = Vec::new();
            for repeat in 0..7 {
                for step in 0..algorithms.len() {
                    let algorithm = algorithms[(repeat + step) % algorithms.len()];
                    let calls = CALLS.load(Ordering::Relaxed);
                    let bytes = BYTES.load(Ordering::Relaxed);
                    let start = Instant::now();
                    let output = execute(algorithm, black_box(&input))?;
                    let seconds = start.elapsed().as_secs_f64();
                    let allocation_calls = CALLS.load(Ordering::Relaxed) - calls;
                    let requested_bytes = BYTES.load(Ordering::Relaxed) - bytes;
                    verify(&output)?;
                    samples.push(json!({"algorithm":algorithm,"seconds":seconds,"allocation_calls":allocation_calls,"requested_bytes":requested_bytes}));
                }
            }
            cases.push(json!({"shape":[rows,cols],"sparse":sparse,"samples":samples}));
        }
    }
    println!(
        "{}",
        json!({"scope":"Same-binary native affine callback controls. Seven observations per algorithm in rotating order; every output's full values, shape, dense storage and duplicate column/row labels checked outside measurement. Correct per-cell reference repairs former shape/metadata loss. bulk_payload measures native callback capture/result construction; owned_wire is the reconstruct-and-capture control using current kernels; direct_wire mirrors the current native input/output transfers used by Python without intermediate owners. Neither includes Python callback calls, GIL or thread scheduling. This is not a byte-identical previous-runtime control. Input fixtures, warmups, verification and output destruction excluded. Requested allocation bytes/calls are not RSS or peak heap; dense output intentionally includes transformed implicit zeros. No Python speedup or universal performance claim.","cases":cases})
    );
    Ok(())
}
