//! Legacy numeric summaries preserve output shape while using accurate shared arithmetic.
use groggy::{storage::array::base::BaseArray, AttrValue as V};

#[test]
fn compact_integers_and_cancellation_survive_numeric_summary_projection() {
    let array = BaseArray::from_attr_values(vec![
        V::SmallInt(2),
        V::Int(i64::MAX),
        V::Int(1),
        V::Int(-i64::MAX),
        V::Null,
    ]);
    let summary = array.describe();
    assert_eq!(summary.len(), 5);
    assert_eq!(summary["count"], 4.0);
    assert_eq!(summary["sum"], 3.0);
    assert_eq!(summary["mean"], 0.75);
    assert_eq!(summary["min"], -i64::MAX as f64);
    assert_eq!(summary["max"], i64::MAX as f64);
    assert_eq!(array.sum().unwrap(), V::Int(3));
}

#[test]
fn mixed_integer_float_residuals_and_large_finite_means_remain_representable() {
    let array = BaseArray::from_attr_values(vec![V::Int(i64::MAX), V::Float64(-(2f64).powi(63))]);
    assert_eq!(array.describe()["sum"], -1.0);
    assert_eq!(array.describe()["mean"], -0.5);
    let large = BaseArray::from_attr_values(vec![V::Float64(f64::MAX); 2]).describe();
    assert_eq!(large["sum"], f64::INFINITY);
    assert_eq!(large["mean"], f64::MAX);
    let wide = BaseArray::from_attr_values(vec![V::Int(i64::MAX); 2]);
    assert!(wide.sum().is_err());
    assert_eq!(wide.describe()["sum"], 2.0 * i64::MAX as f64);
}

#[test]
fn summary_skips_nonnumeric_properties_and_does_not_mutate_owned_columns() {
    let mut array = BaseArray::from_attr_values(vec![
        V::Bool(true),
        V::Text("4".into()),
        V::IntVec(vec![5]),
        V::Null,
    ]);
    assert!(array.describe().is_empty());
    array
        .data_mut()
        .extend([V::SmallInt(-2), V::Float(1.5), V::Float64(0.5)]);
    let shared = array.as_column().clone();
    let before = format!("{:?}", array.data());
    let summary = array.describe();
    assert_eq!(summary["count"], 3.0);
    assert_eq!(summary["sum"], 0.0);
    assert_eq!(summary["mean"], 0.0);
    assert_eq!(summary["min"], -2.0);
    assert_eq!(summary["max"], 1.5);
    assert_eq!(format!("{:?}", shared.data()), before);
    assert!(BaseArray::from_attr_values(vec![]).describe().is_empty());
}

#[test]
fn ieee_inputs_propagate_nan_and_infinite_extrema_without_false_sentinels() {
    for values in [
        vec![V::Float64(f64::NAN)],
        vec![V::Int(1), V::Float64(f64::NAN)],
    ] {
        let summary = BaseArray::from_attr_values(values).describe();
        for name in ["sum", "mean", "min", "max"] {
            assert!(summary[name].is_nan(), "{name}");
        }
    }
    let summary = BaseArray::from_attr_values(vec![
        V::Float64(f64::INFINITY),
        V::Float64(f64::NEG_INFINITY),
    ])
    .describe();
    assert!(summary["sum"].is_nan());
    assert!(summary["mean"].is_nan());
    assert_eq!(summary["min"], f64::NEG_INFINITY);
    assert_eq!(summary["max"], f64::INFINITY);
    for zero in [-0.0, 0.0] {
        let summary =
            BaseArray::from_attr_values(vec![V::Float64(zero), V::Float64(-zero)]).describe();
        assert_eq!(summary["min"].to_bits(), zero.to_bits());
        assert_eq!(summary["max"].to_bits(), zero.to_bits());
    }
}

#[test]
fn native_property_summary_and_distinct_values_preserve_logical_identity_and_null_policy() {
    use groggy::storage::array::BaseArray as Column;
    let values = vec![
        V::Null,
        V::Int(2),
        V::Int(2),
        V::Bool(false),
        V::Text("".into()),
        V::Null,
    ];
    let array = Column::new(values.clone());
    let summary = array.metadata_summary();
    assert_eq!(
        (
            summary.count,
            summary.non_null,
            summary.null,
            summary.unique
        ),
        (6, 4, 2, 4)
    );
    let expected = vec![V::Null, V::Int(2), V::Bool(false), V::Text("".into())];
    assert_eq!(array.unique_values().unwrap(), expected);
    assert_eq!(
        BaseArray::from_attr_values(values.clone()).unique().data(),
        &expected
    );
    assert_eq!(array.data(), &values);
    assert_eq!(array.nunique(), 3);
    let empty = Column::new(vec![]).metadata_summary();
    assert_eq!(
        (empty.count, empty.non_null, empty.null, empty.unique),
        (0, 0, 0, 0)
    );
}
