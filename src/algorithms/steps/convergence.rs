//! Bounded loop criteria over immutable typed values. No graph publication here.
use super::core::{StepValue, StepVariables};
use crate::algorithms::{AlgorithmParamValue as V, Context};
use crate::storage::numeric::{
    dot_product::Dot,
    scalar::{comparison, NumericComparison, NumericInput},
};
use anyhow::{anyhow, bail, Result};
use std::{collections::HashSet, sync::Arc};

/// Only this module constructs validated watched pins; an iteration-end pin
/// can be reused as the next input without rescanning its immutable values.
pub(super) struct WatchedValue(Arc<StepValue>);

pub(super) struct Convergence {
    watched: String,
    tolerance: f64,
}
impl Convergence {
    pub(super) fn new(watched: String, tolerance: f64) -> Result<Self> {
        if watched.trim().is_empty() || !tolerance.is_finite() || tolerance < 0.0 {
            bail!(
                "iter.loop requires a nonempty watched variable and finite nonnegative tolerance"
            );
        }
        Ok(Self { watched, tolerance })
    }
    pub(super) fn capture(&self, ctx: &Context, vars: &StepVariables) -> Result<WatchedValue> {
        let value = vars
            .shared_value(&self.watched)
            .ok_or_else(|| anyhow!("Convergence variable '{}' not found", self.watched))?;
        validate(ctx, &value)?;
        Ok(WatchedValue(value))
    }
    pub(super) fn advance(
        &self,
        ctx: &Context,
        before: &WatchedValue,
        vars: &StepVariables,
    ) -> Result<(bool, WatchedValue)> {
        let after = self.capture(ctx, vars)?;
        let mut result = true;
        match (before.0.as_ref(), after.0.as_ref()) {
            (StepValue::Scalar(a), StepValue::Scalar(b)) => result = close(a, b, self.tolerance)?,
            (StepValue::EdgeMap(a), StepValue::EdgeMap(b)) => {
                if a.len() != b.len() {
                    bail!("Convergence edge identity domain changed");
                }
                for (id, value) in a {
                    check(ctx)?;
                    let other = b
                        .get(id)
                        .ok_or_else(|| anyhow!("Convergence edge identity domain changed"))?;
                    result &= close(value, other, self.tolerance)?;
                }
            }
            (
                a @ (StepValue::NodeMap(_) | StepValue::NodeColumn(_)),
                b @ (StepValue::NodeMap(_) | StepValue::NodeColumn(_)),
            ) => {
                let len = |value: &StepValue| match value {
                    StepValue::NodeMap(map) => map.len(),
                    StepValue::NodeColumn(column) => column.nodes().len(),
                    _ => unreachable!(),
                };
                if len(a) != len(b) {
                    bail!("Convergence node identity domain changed");
                }
                let get = |id| match b {
                    StepValue::NodeMap(map) => map.get(&id),
                    StepValue::NodeColumn(column) => column.get(id),
                    _ => unreachable!(),
                };
                let mut visit = |id, value| -> Result<()> {
                    check(ctx)?;
                    let other = get(id)
                        .ok_or_else(|| anyhow!("Convergence node identity domain changed"))?;
                    result &= close(value, other, self.tolerance)?;
                    Ok(())
                };
                match a {
                    StepValue::NodeMap(map) => {
                        for (&id, value) in map {
                            visit(id, value)?;
                        }
                    }
                    StepValue::NodeColumn(column) => {
                        for (id, value) in column.iter() {
                            visit(id, value)?;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            _ => bail!("Convergence value kind changed"),
        }
        check(ctx)?;
        Ok((result, after))
    }

    #[cfg(test)]
    fn reached(&self, ctx: &Context, before: &StepValue, vars: &StepVariables) -> Result<bool> {
        validate(ctx, before)?;
        self.advance(ctx, &WatchedValue(Arc::new(before.clone())), vars)
            .map(|(done, _)| done)
    }
}
fn check(ctx: &Context) -> Result<()> {
    if ctx.is_cancelled() {
        bail!("Convergence loop cancelled");
    }
    Ok(())
}
fn number(value: &V) -> Result<NumericInput> {
    match value {
        V::Int(value) => Ok(NumericInput::Integer(i128::from(*value))),
        V::Float(value) if value.is_finite() => Ok(NumericInput::Float(*value)),
        _ => bail!("Convergence requires finite integer/float values"),
    }
}
fn validate(ctx: &Context, value: &StepValue) -> Result<()> {
    check(ctx)?;
    let visit = |value| -> Result<()> {
        check(ctx)?;
        number(value)?;
        Ok(())
    };
    match value {
        StepValue::Scalar(v) => visit(v)?,
        StepValue::NodeMap(map) | StepValue::EdgeMap(map) => {
            for value in map.values() {
                visit(value)?;
            }
        }
        StepValue::NodeColumn(column) => {
            let mut seen = HashSet::with_capacity(column.nodes().len());
            for (id, value) in column.iter() {
                if !seen.insert(id) {
                    bail!("Convergence column contains duplicate node ID");
                }
                visit(value)?;
            }
        }
        _ => bail!("Convergence requires a numeric scalar, node map/column or edge map"),
    }
    Ok(())
}
fn close(a: &V, b: &V, tolerance: f64) -> Result<bool> {
    let (a, b) = (number(a)?, number(b)?);
    if let (NumericInput::Integer(a), NumericInput::Integer(b)) = (a, b) {
        return Ok(comparison(
            NumericInput::Integer((a - b).abs()),
            NumericInput::Float(tolerance),
            NumericComparison::LessEqual,
        ));
    }
    if comparison(a, b, NumericComparison::Equal) {
        return Ok(true);
    }
    if tolerance == 0.0 {
        return Ok(false);
    }
    if let (NumericInput::Float(a), NumericInput::Float(b)) = (a, b) {
        let rounded = (a - b).abs();
        if rounded != tolerance {
            return Ok(rounded < tolerance);
        }
    }
    // Resolve the exact boundary/mixed integer case without rounding i64 IDs or
    // losing a small residual against an equal rounded floating difference.
    let add = |sum: &mut Dot, value: NumericInput, sign: f64| match value {
        NumericInput::Integer(value) => {
            sum.add((value >> 32) as f64, sign * 4294967296.0);
            sum.add((value & 0xffff_ffff) as f64, sign);
        }
        NumericInput::Float(value) => sum.add(value, sign),
        NumericInput::Bool(_) => unreachable!(),
    };
    for (a, b) in [(a, b), (b, a)] {
        let mut sum = Dot::new();
        add(&mut sum, a, 1.0);
        add(&mut sum, b, -1.0);
        sum.add(tolerance, -1.0);
        if sum.partial_cmp_zero() == Some(std::cmp::Ordering::Greater) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_integer_and_floating_tolerance_boundaries() {
        assert!(!close(
            &V::Int(9_007_199_254_740_993),
            &V::Int(9_007_199_254_740_992),
            0.0
        )
        .unwrap());
        assert!(close(&V::Int(i64::MAX), &V::Int(i64::MIN), 18446744073709551616.0).unwrap());
        assert!(!close(
            &V::Int(9_007_199_254_740_993),
            &V::Float(9_007_199_254_740_992.0),
            0.5
        )
        .unwrap());
        assert!(close(
            &V::Int(9_007_199_254_740_993),
            &V::Float(9_007_199_254_740_992.0),
            1.0
        )
        .unwrap());
        assert!(!close(&V::Float(1.0), &V::Float(-f64::from_bits(1)), 1.0).unwrap());
        assert!(close(&V::Float(1.0), &V::Float(f64::from_bits(1)), 1.0).unwrap());
        assert!(!close(&V::Float(f64::MAX), &V::Float(-f64::MAX), f64::MAX).unwrap());
    }
}

#[cfg(test)]
mod domain_tests {
    use super::super::core::NodeColumn;
    use super::*;
    use std::{collections::HashMap, sync::atomic::AtomicBool};
    #[test]
    fn ordered_columns_and_maps_compare_by_actual_identity_not_row_order() {
        let criterion = Convergence::new("x".into(), 0.5).unwrap();
        let before =
            StepValue::NodeColumn(NodeColumn::new(vec![9, 2], vec![V::Int(3), V::Float(1.0)]));
        let mut vars = StepVariables::default();
        vars.set_value(
            "x",
            StepValue::NodeMap(HashMap::from([(2, V::Float(1.5)), (9, V::Float(3.5))])),
        );
        assert!(criterion.reached(&Context::new(), &before, &vars).unwrap());
        vars.set_value(
            "x",
            StepValue::NodeMap(HashMap::from([(2, V::Int(1)), (8, V::Int(3))])),
        );
        assert!(criterion.reached(&Context::new(), &before, &vars).is_err());
        vars.set_value(
            "x",
            StepValue::EdgeMap(HashMap::from([(2, V::Int(1)), (9, V::Int(3))])),
        );
        assert!(criterion.reached(&Context::new(), &before, &vars).is_err());
    }
    #[test]
    fn empty_domains_invalid_values_duplicate_columns_and_cancellation_are_explicit() {
        let criterion = Convergence::new("x".into(), 0.0).unwrap();
        let mut vars = StepVariables::default();
        let empty = StepValue::EdgeMap(HashMap::new());
        vars.set_value("x", empty.clone());
        assert!(criterion.reached(&Context::new(), &empty, &vars).unwrap());
        for invalid in [
            StepValue::Scalar(V::Bool(true)),
            StepValue::Scalar(V::Float(f64::NAN)),
            StepValue::NodeColumn(NodeColumn::new(vec![2, 2], vec![V::Int(1), V::Int(1)])),
        ] {
            vars.set_value("x", invalid);
            assert!(criterion.capture(&Context::new(), &vars).is_err());
        }
        vars.set_value("x", empty.clone());
        let ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
        assert!(criterion.reached(&ctx, &empty, &vars).is_err());
    }
}

#[cfg(test)]
mod pin_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn validated_iteration_pins_remain_unchanged_across_in_place_bindings() {
        let criterion = Convergence::new("watch".into(), 0.0).unwrap();
        let mut vars = StepVariables::default();
        vars.set_value("watch", StepValue::NodeMap(HashMap::from([(7, V::Int(1))])));
        let first = criterion.capture(&Context::new(), &vars).unwrap();
        vars.node_map_mut("watch").unwrap().insert(7, V::Int(0));
        let (done, second) = criterion.advance(&Context::new(), &first, &vars).unwrap();
        assert!(!done);
        let StepValue::NodeMap(first_values) = first.0.as_ref() else {
            panic!("node map");
        };
        assert_eq!(first_values[&7], V::Int(1));
        vars.node_map_mut("watch").unwrap().insert(7, V::Int(3));
        let (done, third) = criterion.advance(&Context::new(), &second, &vars).unwrap();
        assert!(!done);
        let StepValue::NodeMap(second_values) = second.0.as_ref() else {
            panic!("node map");
        };
        assert_eq!(second_values[&7], V::Int(0));
        assert!(criterion.advance(&Context::new(), &third, &vars).unwrap().0);
        vars.node_map_mut("watch").unwrap().insert(7, V::Bool(true));
        assert!(criterion.advance(&Context::new(), &third, &vars).is_err());
    }
}
