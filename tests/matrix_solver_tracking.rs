use groggy::storage::GraphMatrix;

fn matrix(sparse: bool, empty: bool) -> GraphMatrix {
    let source = if empty {
        GraphMatrix::<f64>::zeros(0, 0)
    } else {
        GraphMatrix::<f64>::eye(2)
    };
    if sparse {
        source.to_csr().unwrap()
    } else {
        source
    }
}

#[test]
fn matrix_valued_solvers_reject_tracking_on_either_operand_without_losing_the_tape() {
    for sparse in [false, true] {
        for empty in [false, true] {
            for (track_a, track_b) in [(true, false), (false, true), (true, true)] {
                let a = matrix(sparse, empty).requires_grad(track_a);
                let b = matrix(sparse, empty).requires_grad(track_b);
                for result in [
                    a.solve(&b).map(|_| ()),
                    a.solve_refined(&b, 2).map(|_| ()),
                    a.least_squares(&b, None).map(|_| ()),
                ] {
                    let error = result.unwrap_err().to_string();
                    assert!(
                        error.contains("gradients") && error.contains("detach"),
                        "{error}"
                    );
                }
                assert_eq!(a.requires_grad_enabled(), track_a);
                assert_eq!(b.requires_grad_enabled(), track_b);
                assert!(a.grad().is_none());
                assert!(b.grad().is_none());
                if track_a {
                    assert!(a.inverse().unwrap_err().to_string().contains("detach"));
                }
                let detached_a = a.requires_grad(false);
                let detached_b = b.requires_grad(false);
                assert_eq!(
                    detached_a.solve(&detached_b).unwrap().shape(),
                    detached_a.shape()
                );
                assert_eq!(detached_a.inverse().unwrap().shape(), detached_a.shape());
                assert_eq!(
                    detached_a.least_squares(&detached_b, None).unwrap().shape(),
                    detached_a.shape()
                );
            }
        }
    }
}

#[test]
fn solver_tracking_rejects_before_inverse_allocation_and_tolerance_validation() {
    let a = GraphMatrix::<f32>::eye(1).requires_grad(true);
    let b = GraphMatrix::<f32>::eye(1);
    a.scalar_multiply(3.).unwrap().backward().unwrap();
    let before = a.grad().unwrap().to_vec().unwrap();
    assert!(a.inverse().unwrap_err().to_string().contains("detach"));
    assert_eq!(a.grad().unwrap().to_vec().unwrap(), before);
    assert!(a
        .least_squares(&b, Some(f64::NAN))
        .unwrap_err()
        .to_string()
        .contains("detach"));
    assert!(a
        .solve_refined(&b, 17)
        .unwrap_err()
        .to_string()
        .contains("detach"));
}
