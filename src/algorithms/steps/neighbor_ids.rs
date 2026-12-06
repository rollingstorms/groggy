//! Neighbor-ID columns over the canonical selected topology.
use super::{
    core::{AtomicStepEffect, Step, StepMetadata, StepRegistry, StepScope, StepValue},
    direction::NeighborDirection,
    read_scope::{sealed, ReadStep, ReadStepScope},
};
use crate::algorithms::{AlgorithmParamValue as V, Context, CostHint};
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;

struct NeighborIdsStep {
    source: String,
    target: String,
    direction: NeighborDirection,
    unique: bool,
}

impl Step for NeighborIdsStep {
    fn id(&self) -> &'static str {
        "graph.neighbor_ids"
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
impl sealed::Sealed for NeighborIdsStep {}
impl ReadStep for NeighborIdsStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        if ctx.is_cancelled() {
            bail!("neighbor IDs cancelled");
        }
        // Input values do not serve as masks: keys select the result rows.
        let nodes = match scope.variables().value(&self.source) {
            Some(StepValue::NodeMap(map)) => map.keys().copied().collect::<Vec<_>>(),
            Some(StepValue::NodeColumn(column)) => column.nodes().to_vec(),
            _ => bail!(
                "neighbor IDs source '{}' must be a node map or column",
                self.source
            ),
        };
        for &node in &nodes {
            if ctx.is_cancelled() {
                bail!("neighbor IDs cancelled");
            }
            if !scope.has_node(node) {
                bail!("neighbor IDs source node {node} is outside the active selection");
            }
        }
        let topology = scope.selected_csr(
            ctx,
            if scope.is_directed() {
                self.direction
            } else {
                NeighborDirection::Undirected
            },
        )?;
        let mut output = HashMap::with_capacity(nodes.len());
        for node in nodes {
            if ctx.is_cancelled() {
                bail!("neighbor IDs cancelled");
            }
            let row = topology.positions[&node];
            let mut ids = Vec::with_capacity(topology.csr.neighbors(row).len());
            for &neighbor in topology.csr.neighbors(row) {
                if ctx.is_cancelled() {
                    bail!("neighbor IDs cancelled");
                }
                let id = i64::try_from(topology.nodes[neighbor])
                    .map_err(|_| anyhow!("neighbor ID exceeds i64 property range"))?;
                if !self.unique || ids.last() != Some(&id) {
                    ids.push(id);
                }
            }
            output.insert(node, V::IntList(ids));
        }
        if ctx.is_cancelled() {
            bail!("neighbor IDs cancelled");
        }
        scope.variables_mut().set_node_map(&self.target, output);
        Ok(())
    }
}

pub(super) fn register(registry: &StepRegistry) -> Result<()> {
    registry.register(
        "graph.neighbor_ids",
        StepMetadata {
            id: "graph.neighbor_ids".into(),
            description: "Sorted neighbor-ID lists from selected edge instances".into(),
            cost_hint: CostHint::Linear,
        },
        |spec| {
            for (key, _) in spec.params.iter() {
                if !matches!(key.as_str(), "source" | "target" | "direction" | "unique") {
                    bail!("graph.neighbor_ids does not support parameter '{key}'");
                }
            }
            let source = spec.params.expect_text("source")?.to_owned();
            let target = spec.params.expect_text("target")?.to_owned();
            if source.trim().is_empty() || target.trim().is_empty() {
                bail!("neighbor IDs require nonempty source and target names");
            }
            let direction = match spec.params.get("direction") {
                None => NeighborDirection::Out,
                Some(V::Text(value)) => NeighborDirection::from_str(value)
                    .ok_or_else(|| anyhow!("direction must be in, out or undirected"))?,
                _ => bail!("direction must be in, out or undirected"),
            };
            let unique = match spec.params.get("unique") {
                None => false,
                Some(V::Bool(value)) => *value,
                _ => bail!("unique must be boolean"),
            };
            Ok(Box::new(NeighborIdsStep {
                source,
                target,
                direction,
                unique,
            }))
        },
    )
}
