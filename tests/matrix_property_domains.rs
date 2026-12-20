use groggy::storage::{
    matrix::{matrix_core::MatrixProperties, unified_matrix::MatrixStorage, UnifiedMatrix},
    GraphMatrix,
};

#[test]
fn symmetry_matches_property_metadata_and_handles_nonfinite_values() {
    for sparse in [false, true] {
        let empty = if sparse {
            GraphMatrix::<f64>::from_csr(0, 0, vec![], vec![], vec![0]).unwrap()
        } else {
            GraphMatrix::<f64>::zeros(0, 0)
        };
        assert!(empty.is_symmetric());
        assert!(MatrixProperties::analyze(&empty).is_symmetric);
    }
    for (data, expected) in [
        (vec![f64::NAN], false),
        (vec![f64::INFINITY], true),
        (vec![0., f64::INFINITY, f64::INFINITY, 0.], true),
        (vec![0., f64::INFINITY, f64::NEG_INFINITY, 0.], false),
        (vec![0., 1., 1. + 1e-11, 0.], true),
        (vec![0., 1., 1. + 1e-9, 0.], false),
    ] {
        let n = if data.len() == 1 { 1 } else { 2 };
        let source = GraphMatrix::from_storage(UnifiedMatrix::from_data(data, n, n).unwrap());
        assert_eq!(source.is_symmetric(), expected);
        assert_eq!(MatrixProperties::analyze(&source).is_symmetric, expected);
    }
    assert!(!GraphMatrix::<f64>::zeros(2, 3).is_symmetric());
}

#[test]
fn failed_reads_and_malformed_sparse_storage_are_not_symmetric() {
    let mut dense = UnifiedMatrix::from_data(vec![1., 0., 0., 1.], 2, 2).unwrap();
    dense.strides.row_stride = usize::MAX;
    let matrix = GraphMatrix::from_storage(dense);
    assert!(!matrix.is_symmetric());
    assert!(!MatrixProperties::analyze(&matrix).is_symmetric);
    let mut raw = UnifiedMatrix::<f64>::from_csr(0, 0, vec![], vec![], vec![0]).unwrap();
    if let MatrixStorage::Sparse(sparse) = &mut raw.storage {
        sparse.row_pointers.push(0);
    }
    let matrix = GraphMatrix::from_storage(raw);
    assert!(!matrix.is_symmetric());
    assert!(!MatrixProperties::analyze(&matrix).is_symmetric);
}

#[test]
fn empty_sparse_extrema_and_trace_validate_storage_before_returning_identities() {
    for (rows, cols) in [(0, 0), (0, 2), (2, 0)] {
        let raw =
            UnifiedMatrix::<f64>::from_csr(rows, cols, vec![], vec![], vec![0; rows + 1]).unwrap();
        let good = GraphMatrix::from_storage(raw.clone());
        assert_eq!(good.min().unwrap(), None);
        assert_eq!(good.max().unwrap(), None);
        if rows == cols {
            assert_eq!(good.trace().unwrap(), 0.);
        }
        let mut broken = raw;
        if let MatrixStorage::Sparse(sparse) = &mut broken.storage {
            sparse.row_pointers.push(0);
        }
        let bad = GraphMatrix::from_storage(broken);
        assert!(bad.min().is_err());
        assert!(bad.max().is_err());
        assert!(bad.trace().is_err());
    }
}
