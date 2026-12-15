use groggy::storage::{
    matrix::{MatrixLayout, UnifiedMatrix},
    GraphMatrix,
};
fn labelled() -> GraphMatrix {
    let mut raw = UnifiedMatrix::new_with_layout(2, 3, MatrixLayout::ColumnMajor).unwrap();
    for r in 0..2 {
        for c in 0..3 {
            raw.set(r, c, (r * 3 + c + 1) as f64).unwrap();
        }
    }
    let mut m = GraphMatrix::from_storage(raw);
    m.set_column_names(vec!["z".into(), "a".into(), "a".into()]);
    m.set_row_labels(Some(vec!["first".into(), "last".into()]));
    m
}
#[test]
fn callback_payload_preserves_column_first_order_and_positional_identity() {
    let source = labelled();
    let data = source.callback_data().unwrap();
    assert_eq!(data.values(), [1., 4., 2., 5., 3., 6.]);
    let mapped = data.values().iter().map(|v| v * 2.).collect();
    let mut result = data.apply(mapped).unwrap();
    assert_eq!(result.to_vec().unwrap(), [2., 4., 6., 8., 10., 12.]);
    assert_eq!(result.column_names(), source.column_names());
    assert_eq!(result.row_labels(), source.row_labels());
    result.set(0, 0, 99.).unwrap();
    assert_eq!(source.get(0, 0), Some(1.));
    let kept = source
        .callback_data()
        .unwrap()
        .filter(&[true, false, true, false, false, true])
        .unwrap();
    assert_eq!(kept.to_vec().unwrap(), [1., 2., 0., 0., 0., 6.]);
    assert_eq!(kept.row_labels(), source.row_labels());
}
#[test]
fn callback_result_and_mask_keep_all_empty_dimensions() {
    for (r, c) in [(0, 0), (0, 3), (3, 0)] {
        let source = GraphMatrix::<f64>::try_zeros(r, c).unwrap();
        assert_eq!(
            source
                .callback_data()
                .unwrap()
                .apply(vec![])
                .unwrap()
                .shape(),
            (r, c)
        );
        assert_eq!(
            source.callback_data().unwrap().filter(&[]).unwrap().shape(),
            (r, c)
        );
    }
}
#[test]
fn callback_payloads_include_implicit_zeros_and_create_owned_dense_outputs() {
    let source = GraphMatrix::from_csr(2, 2, vec![3.], vec![1], vec![0, 1, 1]).unwrap();
    let data = source.callback_data().unwrap();
    assert_eq!(data.values(), [0., 0., 3., 0.]);
    let mapped = data.values().iter().map(|v| v + 1.).collect();
    let out = data.apply(mapped).unwrap();
    assert!(!out.is_sparse());
    assert_eq!(out.to_vec().unwrap(), [1., 4., 1., 1.]);
}
#[test]
fn callback_domains_reject_bad_lengths_tracking_labels_and_storage() {
    let source = labelled();
    assert!(source.callback_data().unwrap().apply(vec![1.]).is_err());
    assert!(source.callback_data().unwrap().filter(&[true]).is_err());
    assert!(labelled().requires_grad(true).callback_data().is_err());
    let mut labels = labelled();
    labels.set_row_labels(Some(vec!["bad".into()]));
    assert!(labels.callback_data().is_err());
    let mut raw = UnifiedMatrix::from_data(vec![1., 2.], 1, 2).unwrap();
    raw.strides.col_stride = usize::MAX;
    assert!(GraphMatrix::from_storage(raw).callback_data().is_err());
}
