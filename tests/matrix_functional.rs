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

#[test]
fn callback_wire_moves_values_and_metadata_across_threads_without_an_owner() {
    for sparse in [false, true] {
        let mut source = labelled();
        source
            .set(0, 0, f64::from_bits(0x7ff8_0000_0000_1234))
            .unwrap();
        source.set(1, 1, f64::INFINITY).unwrap();
        if sparse {
            source = source.to_csr().unwrap();
        }
        let expected: Vec<_> = source
            .to_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let snapshot = source.callback_snapshot().unwrap();
        source.set(1, 2, 99.).unwrap();
        drop(source);
        let result = std::thread::spawn(move || {
            let data = snapshot.into_callback_data().unwrap();
            let values = data.values().to_vec();
            let address = values.as_ptr() as usize;
            let output = data.apply_data(values).unwrap();
            let data = output.into_callback_data().unwrap();
            assert_eq!(data.values().as_ptr() as usize, address);
            data.filter_data(&[true; 6]).unwrap()
        })
        .join()
        .unwrap()
        .into_matrix()
        .unwrap();
        assert_eq!(
            result
                .to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(result.column_names(), ["z", "a", "a"]);
        assert_eq!(result.row_labels().unwrap(), ["first", "last"]);
        assert!(!result.requires_grad_enabled());
        assert!(!result.is_sparse());
    }
}

#[test]
fn owned_callback_wire_keeps_empty_axes_and_rejects_wrong_result_lengths() {
    for (r, c) in [(0, 0), (0, 3), (3, 0)] {
        for sparse in [false, true] {
            let a = GraphMatrix::<f64>::zeros(r, c);
            let a = if sparse { a.to_csr().unwrap() } else { a };
            let data = a.callback_snapshot().unwrap().into_callback_data().unwrap();
            assert_eq!(
                data.apply_data(vec![])
                    .unwrap()
                    .into_matrix()
                    .unwrap()
                    .shape(),
                (r, c)
            );
            assert!(a.callback_data().unwrap().apply_data(vec![1.]).is_err());
            assert!(a.callback_data().unwrap().filter_data(&[true]).is_err());
        }
    }
}

#[test]
fn physical_data_constructor_checks_layout_shape_and_logical_coordinates() {
    for (layout, values) in [
        (MatrixLayout::RowMajor, vec![1., 2., 3., 4., 5., 6.]),
        (MatrixLayout::ColumnMajor, vec![1., 4., 2., 5., 3., 6.]),
    ] {
        let a = UnifiedMatrix::from_data_with_layout(values, 2, 3, layout).unwrap();
        assert_eq!(a.to_vec().unwrap(), [1., 2., 3., 4., 5., 6.]);
        assert_eq!(a.layout(), layout);
        assert!(
            UnifiedMatrix::<f64>::from_data_with_layout(vec![], usize::MAX, 2, layout).is_err()
        );
        assert!(UnifiedMatrix::from_data_with_layout(vec![1.], 2, 3, layout).is_err());
    }
    assert!(
        UnifiedMatrix::<f64>::from_data_with_layout(vec![], 0, 0, MatrixLayout::Blocked).is_err()
    );
}
