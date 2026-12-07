//! Node-aligned group transforms using the canonical table grouping/reductions.
use super::{
    core::{AtomicStepEffect, Step, StepMetadata, StepRegistry, StepScope, StepValue},
    read_scope::{sealed, ReadStep, ReadStepScope},
};
use crate::{
    algorithms::{AlgorithmParamValue as V, Context, CostHint},
    storage::{array::BaseArray, table::BaseTable},
    AttrValue,
};
use anyhow::{anyhow, bail, Result};
use std::collections::{HashMap, HashSet};

struct GroupTransform {
    labels: String,
    values: String,
    output: String,
    operation: String,
}

fn cancelled(ctx: &Context) -> Result<()> {
    if ctx.is_cancelled() {
        bail!("group transform cancelled");
    }
    Ok(())
}

fn entries(value: Option<&StepValue>) -> Result<Vec<(usize, &V)>> {
    match value {
        Some(StepValue::NodeColumn(column)) => {
            let mut seen = HashSet::new();
            if column.nodes().iter().any(|id| !seen.insert(*id)) {
                bail!("group transform requires unique node IDs");
            }
            Ok(column.iter().collect())
        }
        Some(StepValue::NodeMap(map)) => {
            let mut pairs: Vec<_> = map.iter().map(|(&id, value)| (id, value)).collect();
            pairs.sort_unstable_by_key(|&(id, _)| id);
            Ok(pairs)
        }
        _ => bail!("group transform requires node values"),
    }
}

pub(super) fn register(registry: &StepRegistry) -> Result<()> {
    registry.register(
        "attr.group_transform",
        StepMetadata {
            id: "attr.group_transform".into(),
            description: "Broadcast typed group aggregates to the original node domain".into(),
            cost_hint: CostHint::Linear,
        },
        |spec| {
            for (key, _) in spec.params.iter() {
                if !["labels", "values", "output", "operation"].contains(&key.as_str()) {
                    bail!("attr.group_transform does not support parameter '{key}'");
                }
            }
            let text = |key| -> Result<String> {
                let value = spec.params.expect_text(key)?;
                if value.trim().is_empty() {
                    bail!("attr.group_transform requires nonempty '{key}'");
                }
                Ok(value.to_owned())
            };
            let operation = text("operation")?;
            if !["count", "sum", "mean", "min", "max"].contains(&operation.as_str()) {
                bail!("unsupported group transform operation '{operation}'");
            }
            Ok(Box::new(GroupTransform {
                labels: text("labels")?,
                values: text("values")?,
                output: text("output")?,
                operation,
            }))
        },
    )?;
    Ok(())
}

impl Step for GroupTransform {
    fn id(&self) -> &'static str {
        "attr.group_transform"
    }
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::ImmutableInputs
    }
    fn supports_atomic_properties(&self) -> bool {
        true
    }
    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope<'_>) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for GroupTransform {}
impl ReadStep for GroupTransform {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        cancelled(ctx)?;
        let vars = scope.variables();
        let labels = entries(vars.value(&self.labels))?;
        let values = entries(vars.value(&self.values))?;
        let labels: HashMap<_, _> = labels.into_iter().collect();
        if labels.len() != values.len() {
            bail!("group labels and values must have the same node IDs");
        }
        let mut keys = Vec::with_capacity(values.len());
        let mut cells = Vec::with_capacity(values.len());
        let mut ids = Vec::with_capacity(values.len());
        for (id, value) in values {
            cancelled(ctx)?;
            if !scope.has_node(id) {
                bail!("group transform node {id} is outside the working selection");
            }
            let label = labels
                .get(&id)
                .ok_or_else(|| anyhow!("group labels missing node {id}"))?;
            // Keep the first facade's key domain explicit. No stringification of
            // keys, float narrowing, positional alignment, or implicit owner scan.
            match label {
                V::Int(_) | V::Bool(_) | V::Text(_) | V::None => {}
                V::Float(v) if v.is_finite() => {}
                _ => bail!("group labels require finite scalar or null values"),
            }
            if matches!(value, V::Float(v) if !v.is_finite()) {
                bail!("group values require finite numbers");
            }
            keys.push(
                label
                    .as_attr_value()
                    .ok_or_else(|| anyhow!("unsupported group label"))?,
            );
            cells.push(
                value
                    .as_attr_value()
                    .ok_or_else(|| anyhow!("unsupported group value"))?,
            );
            ids.push(id);
        }
        let table = BaseTable::from_columns(HashMap::from([
            ("key".into(), BaseArray::from_attr_values(keys)),
            ("value".into(), BaseArray::from_attr_values(cells)),
        ]))?;
        let result = table.group_transform(&["key"], "value", &self.operation)?;
        cancelled(ctx)?;
        let result = result
            .into_iter()
            .map(|value: AttrValue| {
                V::from_attr_value(value)
                    .ok_or_else(|| anyhow!("unsupported group aggregate output"))
            })
            .collect::<Result<Vec<_>>>()?;
        let value = StepValue::NodeMap(ids.into_iter().zip(result).collect());
        scope.variables_mut().set_value(&self.output, value);
        Ok(())
    }
}
