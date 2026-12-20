//! Boolean vector operators reject invalid shapes rather than masquerading as empty masks.
use groggy::storage::array::BoolArray;

#[test]
fn owned_borrowed_and_checked_boolean_operations_agree_on_truth_tables() {
    let left = BoolArray::new(vec![false, false, true, true]);
    let right = BoolArray::new(vec![false, true, false, true]);
    let and = vec![false, false, false, true];
    let or = vec![false, true, true, true];
    assert_eq!(left.checked_and(&right).unwrap().to_vec(), and);
    assert_eq!((&left & &right).unwrap().to_vec(), and);
    assert_eq!((left.clone() & right.clone()).unwrap().to_vec(), and);
    assert_eq!(left.checked_or(&right).unwrap().to_vec(), or);
    assert_eq!((&left | &right).unwrap().to_vec(), or);
    assert_eq!((left.clone() | right.clone()).unwrap().to_vec(), or);
    assert_eq!((!&left).to_vec(), vec![true, true, false, false]);
    assert_eq!(left.to_vec(), vec![false, false, true, true]);
    assert_eq!(right.to_vec(), vec![false, true, false, true]);
}

#[test]
fn invalid_boolean_shapes_fail_explicitly_and_preserve_inputs() {
    for (left, right) in [(0, 1), (1, 0), (1, 2), (2, 1)] {
        let a = BoolArray::new(vec![true; left]);
        let b = BoolArray::new(vec![false; right]);
        for result in [
            a.checked_and(&b),
            (&a & &b),
            (a.clone() & b.clone()),
            a.checked_or(&b),
            (&a | &b),
            (a.clone() | b.clone()),
        ] {
            let message = result.unwrap_err().to_string();
            assert!(message.contains("length mismatch"), "{message}");
            assert!(
                message.contains(&format!("left {left}, right {right}")),
                "{message}"
            );
        }
        assert_eq!(a.to_vec(), vec![true; left]);
        assert_eq!(b.to_vec(), vec![false; right]);
    }
}

#[test]
fn empty_matching_masks_remain_valid_and_results_apply_to_exact_domains() {
    let empty = BoolArray::new(vec![]);
    assert!((&empty & &empty).unwrap().is_empty());
    assert!((&empty | &empty).unwrap().is_empty());
    assert!((empty.clone() & empty.clone()).unwrap().is_empty());
    assert!((empty.clone() | empty).unwrap().is_empty());
    let a = BoolArray::new(vec![true, false, true]);
    let b = BoolArray::new(vec![false, true, true]);
    let mask = (&a & &b).unwrap();
    assert_eq!(mask.apply_mask(&[10, 20, 30]).unwrap(), vec![30]);
    assert!(mask.apply_mask(&[10, 20]).is_err());
    // Native BoolArray.count is a true-count, not the property-value count.
    assert_eq!(mask.count(), 1);
    assert_eq!(mask.count_false(), 2);
}
