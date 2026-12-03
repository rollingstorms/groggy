//! Compatibility facade over the shared checked register-plan execution.
//!
//! Arithmetic, typed values, staging and cancellation belong to native kernels.
//! This module retains only the public executor and optional node-shaped f64
//! pointer projection; it contains no second numerical/graph interpreter.
use anyhow::{anyhow, bail, Result};

use super::batch_plan::BatchPlan;
use crate::algorithms::{
    steps::{StepScope, StepValue},
    AlgorithmParamValue, Context,
};

fn numeric_slot_value(value: &AlgorithmParamValue) -> Result<f64> {
    match value {
        AlgorithmParamValue::Int(value) => Ok(*value as f64),
        AlgorithmParamValue::Float(value) => Ok(*value),
        _ => bail!("Expected numeric JIT slot"),
    }
}

/// Public register-plan executor delegating to checked native step kernels.
/// Typed results remain independent of the optional f64 pointer projection.
pub struct BatchExecutor {
    slots: Vec<Vec<f64>>,
    checked_slots: Option<Vec<CheckedSlot>>,
    node_count: usize,
}
enum CheckedSlot {
    Values(Vec<AlgorithmParamValue>),
    Scalar(AlgorithmParamValue),
    // Edge and opaque registers cannot enter the node-count pointer facade.
    EdgeDomain,
    OpaqueDomain,
}
impl BatchExecutor {
    /// Create an executor for a fixed selected node count.
    pub fn new(node_count: usize) -> Self {
        Self {
            slots: Vec::new(),
            checked_slots: None,
            node_count,
        }
    }

    /// Execute a validated plan, retaining typed caller-variable outputs.
    /// Graph property changes still require explicit attachment steps.
    pub fn execute(
        &mut self,
        plan: &BatchPlan,
        iterations: usize,
        scope: &mut StepScope<'_>,
    ) -> Result<()> {
        self.execute_with_context(plan, iterations, &mut Context::new(), scope)
    }

    /// Execute with the caller's cancellation and staged-property context.
    pub fn execute_with_context(
        &mut self,
        plan: &BatchPlan,
        iterations: usize,
        ctx: &mut Context,
        scope: &mut StepScope<'_>,
    ) -> Result<()> {
        let lowered = crate::algorithms::steps::checked_batch::LoweredBatchPlan::compile(plan)?;
        if scope.subgraph().node_count() != self.node_count {
            bail!("BatchExecutor node_count mismatch");
        }
        self.checked_slots = None;
        let locals = lowered.execute(ctx, &mut scope.read_scope(), iterations)?;
        let nodes = scope.subgraph().ordered_nodes();
        let mut registers = Vec::with_capacity(plan.slot_count);
        for index in 0..plan.slot_count {
            let name = format!("slot/{index}");
            let value = match locals.value(&name) {
                Some(StepValue::Scalar(value)) => CheckedSlot::Scalar(value.clone()),
                Some(StepValue::NodeMap(values)) => CheckedSlot::Values(
                    nodes
                        .iter()
                        .map(|node| {
                            values
                                .get(node)
                                .cloned()
                                .ok_or_else(|| anyhow!("Missing slot node {node}"))
                        })
                        .collect::<Result<Vec<_>>>()?,
                ),
                Some(StepValue::EdgeMap(_)) => CheckedSlot::EdgeDomain,
                Some(StepValue::NodeColumn(column)) => CheckedSlot::Values(
                    nodes
                        .iter()
                        .map(|&node| {
                            column
                                .get(node)
                                .cloned()
                                .ok_or_else(|| anyhow!("Missing slot node {node}"))
                        })
                        .collect::<Result<Vec<_>>>()?,
                ),
                _ => CheckedSlot::OpaqueDomain,
            };
            registers.push(value);
        }
        self.checked_slots = Some(registers);
        self.slots.clear();
        Ok(())
    }

    /// Allocate node-shaped zero-filled f64 buffers for explicit pointer access.
    /// This does not enable JIT execution or change computed graph properties.
    pub fn allocate_slots_for_jit(&mut self, count: usize) -> Result<()> {
        self.checked_slots = None;
        self.slots.clear();
        self.slots.reserve(count);
        for _ in 0..count {
            self.slots.push(vec![0.; self.node_count]);
        }
        Ok(())
    }

    fn has_unprojectable_register(&self) -> bool {
        self.checked_slots.as_ref().is_some_and(|slots| {
            slots
                .iter()
                .any(|slot| matches!(slot, CheckedSlot::EdgeDomain | CheckedSlot::OpaqueDomain))
        })
    }

    /// Get the historical node-shaped f64 pointer projection.
    /// Returns no pointers while an edge or opaque register remains. The legacy numeric
    /// projection retains its zero fallback for unrepresentable typed values;
    /// use `try_get_slot_pointers` to reject them explicitly instead.
    ///
    /// # Safety
    /// Pointers remain valid only while the executor and allocations remain
    /// alive and no method reallocates the buffers. Callers must observe the
    /// allocated slot count and node count. Integer projection can lose f64 bits.
    pub fn get_slot_pointers(&mut self) -> Vec<*mut f64> {
        if self.has_unprojectable_register() {
            return Vec::new();
        }
        if let Some(checked) = self.checked_slots.take() {
            self.slots = checked
                .into_iter()
                .map(|value| {
                    match value {
                        CheckedSlot::Scalar(value) => {
                            numeric_slot_value(&value).map(|value| vec![value; self.node_count])
                        }
                        CheckedSlot::Values(values) => values
                            .iter()
                            .map(numeric_slot_value)
                            .collect::<Result<Vec<_>>>(),
                        CheckedSlot::EdgeDomain | CheckedSlot::OpaqueDomain => {
                            Err(anyhow!("Edge registers require typed access"))
                        }
                    }
                    .unwrap_or_else(|_| vec![0.; self.node_count])
                })
                .collect();
        }
        self.slots
            .iter_mut()
            .map(|slot| slot.as_mut_ptr())
            .collect()
    }

    /// Explicitly reject edge, opaque or nonnumeric registers before f64 projection.
    /// The pointer lifetime and integer-precision rules above still apply.
    pub fn try_get_slot_pointers(&mut self) -> Result<Vec<*mut f64>> {
        if self.has_unprojectable_register() {
            bail!(
                "Edge registers or opaque values cannot be projected into node-shaped JIT pointers"
            );
        }
        if let Some(registers) = &self.checked_slots {
            for register in registers {
                match register {
                    CheckedSlot::Values(values) => {
                        for value in values {
                            numeric_slot_value(value)?;
                        }
                    }
                    CheckedSlot::Scalar(value) => {
                        numeric_slot_value(value)?;
                    }
                    CheckedSlot::EdgeDomain | CheckedSlot::OpaqueDomain => {
                        bail!("Registers require typed access")
                    }
                }
            }
        }
        Ok(self.get_slot_pointers())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_batch_executor_creation() {
        let executor = BatchExecutor::new(10);
        assert_eq!(executor.node_count, 10);
    }
}
