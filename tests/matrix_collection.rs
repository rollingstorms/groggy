use groggy::storage::table::traits::Table;
use groggy::storage::{
    matrix::{collection::MatrixArray, MatrixLayout, UnifiedMatrix},
    GraphMatrix,
};
fn matrix(values: Vec<f64>, rows: usize, cols: usize) -> GraphMatrix {
    GraphMatrix::from_row_major_data(values, rows, cols, None).unwrap()
}
#[test]
fn vertical_stack_uses_every_matrix_and_preserves_positional_labels() {
    let mut a = matrix(vec![1., 2., 3., 4.], 2, 2);
    a.set_column_names(vec!["left".into(), "right".into()]);
    a.set_row_labels(Some(vec!["a".into(), "b".into()]));
    let mut b = matrix(vec![5., 6.], 1, 2);
    b.set_row_labels(Some(vec!["c".into()]));
    let input = MatrixArray::new(vec![a, b]);
    let output = input.stack().unwrap();
    assert_eq!(output.shape(), (3, 2));
    assert_eq!(output.to_vec().unwrap(), [1., 2., 3., 4., 5., 6.]);
    assert_eq!(output.column_names(), ["left", "right"]);
    assert_eq!(output.row_labels().unwrap(), ["a", "b", "c"]);
    assert_eq!(input.get(0).unwrap().shape(), (2, 2));
}
#[test]
fn all_sparse_stack_does_not_expand_the_logical_grid() {
    let make = |value| {
        let mut pointers = vec![1; 6001];
        pointers[0] = 0;
        GraphMatrix::from_csr(6000, 6000, vec![value], vec![5], pointers).unwrap()
    };
    let output = MatrixArray::new(vec![make(2.), make(7.)]).stack().unwrap();
    assert!(output.is_sparse());
    assert_eq!(output.shape(), (12000, 6000));
    assert_eq!(output.get(0, 5), Some(2.));
    assert_eq!(output.get(6000, 5), Some(7.));
    assert_eq!(output.sum().unwrap(), 9.);
}
#[test]
fn stack_checks_layout_empty_shape_and_failure_domains() {
    let mut source = UnifiedMatrix::new_with_layout(1, 2, MatrixLayout::ColumnMajor).unwrap();
    source.set(0, 0, 8.).unwrap();
    source.set(0, 1, 9.).unwrap();
    let output = MatrixArray::new(vec![
        GraphMatrix::from_storage(source),
        matrix(vec![], 0, 2),
    ])
    .stack()
    .unwrap();
    assert_eq!(output.to_vec().unwrap(), [8., 9.]);
    assert_eq!(
        MatrixArray::new(vec![matrix(vec![], 2, 0), matrix(vec![], 3, 0)])
            .stack()
            .unwrap()
            .shape(),
        (5, 0)
    );
    assert!(MatrixArray::new(vec![]).stack().is_err());
    assert!(
        MatrixArray::new(vec![matrix(vec![1.], 1, 1), matrix(vec![1., 2.], 1, 2)])
            .stack()
            .is_err()
    );
    assert!(
        MatrixArray::new(vec![matrix(vec![1.], 1, 1).requires_grad(true)])
            .stack()
            .is_err()
    );
}
#[test]
fn pairwise_products_are_hadamard_and_reject_shape_or_length_mismatch() {
    let a = MatrixArray::new(vec![matrix(vec![1., 2., 3., 4.], 2, 2)]);
    let b = MatrixArray::new(vec![matrix(vec![2., 0., 0., 3.], 2, 2)]);
    assert_eq!(
        a.multiply(&b).unwrap().get(0).unwrap().to_vec().unwrap(),
        [2., 0., 0., 12.]
    );
    assert!(a.multiply(&MatrixArray::new(vec![])).is_err());
    assert!(a
        .multiply(&MatrixArray::new(vec![matrix(vec![1., 2.], 1, 2)]))
        .is_err());
    assert_eq!(a.get(0).unwrap().to_vec().unwrap(), [1., 2., 3., 4.]);
}
#[test]
fn actual_eigenvalues_and_mean_use_spectra_rather_than_dimensions() {
    let input = MatrixArray::new(vec![
        matrix(vec![10., 0., 0., 6.], 2, 2),
        matrix(vec![2.], 1, 1),
    ]);
    assert_eq!(input.eigenvalues().unwrap(), [10., 6., 2.]);
    assert_eq!(input.mean_eigenvalue().unwrap(), 6.);
    assert_eq!(MatrixArray::new(vec![]).mean_eigenvalue().unwrap(), 0.);
    assert!(MatrixArray::new(vec![matrix(vec![0., 1., 0., 0.], 2, 2)])
        .eigenvalues()
        .is_err());
    assert!(MatrixArray::new(vec![matrix(vec![1., 2.], 1, 2)])
        .eigenvalues()
        .is_err());
}
#[test]
fn unary_dispatch_transforms_values_and_rejects_unknown_operations_even_when_empty() {
    let source = MatrixArray::new(vec![matrix(vec![4., 9.], 1, 2)]);
    assert_eq!(
        source
            .transform("sqrt")
            .unwrap()
            .get(0)
            .unwrap()
            .to_vec()
            .unwrap(),
        [2., 3.]
    );
    assert_eq!(
        source
            .transform("transpose")
            .unwrap()
            .get(0)
            .unwrap()
            .shape(),
        (2, 1)
    );
    assert!(source.transform("invented").is_err());
    assert!(MatrixArray::new(vec![]).transform("invented").is_err());
    let tracked = MatrixArray::new(vec![matrix(vec![2.], 1, 1).requires_grad(true)]);
    assert!(tracked
        .transform("transpose")
        .unwrap()
        .get(0)
        .unwrap()
        .requires_grad_enabled());
}
#[test]
fn metadata_selection_and_extreme_indices_have_checked_behavior() {
    let input = MatrixArray::new(vec![matrix(vec![0.; 4], 2, 2), matrix(vec![0.; 2], 1, 2)]);
    assert_eq!(input.dimension_stats().unwrap().mean, Some(1.5));
    assert_eq!(input.size_stats().unwrap().unwrap().mean, Some(3.));
    assert_eq!(input.total_elements().unwrap(), 6);
    assert_eq!(input.filter_by_size(3).unwrap().len(), 1);
    assert_eq!(input.get(-1).unwrap().shape(), (1, 2));
    assert!(input.get(isize::MIN).is_err());
    assert!(input.get(isize::MAX).is_err());
    assert!(input.select(&[2]).is_err());
    assert_eq!(input.select(&[1, 0, 1]).unwrap().len(), 3);
    assert!(MatrixArray::new(vec![]).dimension_stats().is_none());
    let mut bad = UnifiedMatrix::<f64>::new(0, 0).unwrap();
    bad.shape.rows = usize::MAX;
    bad.shape.cols = 2;
    let bad = MatrixArray::new(vec![GraphMatrix::from_storage(bad)]);
    assert!(bad.total_elements().is_err());
    assert!(bad.filter_by_size(1).is_err());
}

#[test]
fn coordinate_capture_rejects_malformed_storage_instead_of_substituting_nulls() {
    let mut bad = UnifiedMatrix::from_data(vec![1., 2.], 1, 2).unwrap();
    bad.strides.col_stride = usize::MAX;
    let bad = GraphMatrix::from_storage(bad);
    assert!(bad.coordinate_data().is_err());
    assert!(MatrixArray::new(vec![matrix(vec![1.], 1, 1), bad])
        .table_data()
        .is_err());
    let data = matrix(vec![1.0000000000000002, 0.], 1, 2)
        .coordinate_data()
        .unwrap();
    let table = data.into_table().unwrap();
    assert_eq!(table.nrows(), 2);
}

#[test]
fn pairwise_correlations_are_symmetric_and_use_positions_not_shape_proxies() {
    let input = MatrixArray::new(vec![
        matrix(vec![1., 2.], 1, 2),
        matrix(vec![2., 1.], 1, 2),
        matrix(vec![5., 5.], 1, 2),
    ]);
    let result = input.correlation_matrix().unwrap();
    assert_eq!(result.shape(), (3, 3));
    for (row, col, expected) in [(0, 0, 1.), (0, 1, -1.), (1, 0, -1.)] {
        assert!((result.get(row, col).unwrap() - expected).abs() <= 2. * f64::EPSILON);
    }
    assert!(result.get(2, 2).unwrap().is_nan());
    assert!(result.get(0, 2).unwrap().is_nan());
    assert_eq!(
        result.row_labels().unwrap(),
        ["matrix_0", "matrix_1", "matrix_2"]
    );
    assert_eq!(result.column_names(), result.row_labels().unwrap());
    assert_eq!(
        MatrixArray::new(vec![])
            .correlation_matrix()
            .unwrap()
            .shape(),
        (0, 0)
    );
    assert!(
        MatrixArray::new(vec![matrix(vec![1., 2.], 1, 2), matrix(vec![1., 2.], 2, 1)])
            .correlation_matrix()
            .is_err()
    );
}
#[test]
fn undefined_correlations_and_sparse_expansion_have_explicit_domains() {
    for cells in [vec![1.], vec![f64::NAN], vec![f64::INFINITY]] {
        assert!(MatrixArray::new(vec![matrix(cells, 1, 1)])
            .correlation_matrix()
            .unwrap()
            .get(0, 0)
            .unwrap()
            .is_nan());
    }
    let empty = MatrixArray::new(vec![matrix(vec![], 0, 2), matrix(vec![], 0, 2)])
        .correlation_matrix()
        .unwrap();
    assert!(empty.to_vec().unwrap().iter().all(|x| x.is_nan()));
    assert!(
        MatrixArray::new(vec![matrix(vec![1., 2.], 1, 2).requires_grad(true)])
            .correlation_matrix()
            .is_err()
    );
    let rows = GraphMatrix::<f64>::IMPLICIT_DENSE_ELEMENT_LIMIT / 512 + 1;
    let wide = GraphMatrix::from_csr(rows, 512, vec![], vec![], vec![0; rows + 1]).unwrap();
    assert!(MatrixArray::new(vec![wide]).correlation_matrix().is_err());
}
