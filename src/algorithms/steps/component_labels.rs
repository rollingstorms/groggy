//! Component-label columns delegate to the existing canonical component kernels.
use super::{
    core::{AtomicStepEffect, Step, StepMetadata, StepRegistry, StepScope},
    direction::NeighborDirection,
    read_scope::{sealed, ReadStep, ReadStepScope},
};
use crate::algorithms::{
    community::{components, ComponentMode},
    AlgorithmParamValue as V, Context, CostHint,
};
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;

struct ComponentLabelsStep {
    target: String,
    mode: ComponentMode,
}
impl Step for ComponentLabelsStep {
    fn id(&self) -> &'static str {
        "graph.component_labels"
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
impl sealed::Sealed for ComponentLabelsStep {}
impl ReadStep for ComponentLabelsStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        if ctx.is_cancelled() {
            bail!("component labels cancelled");
        }
        if scope.node_count() >= u32::MAX as usize {
            bail!("Components require fewer than u32::MAX nodes");
        }
        let topology = scope.selected_csr(
            ctx,
            if scope.is_directed() && self.mode == ComponentMode::Strong {
                NeighborDirection::Out
            } else {
                NeighborDirection::Undirected
            },
        )?;
        let mut labels = vec![0; topology.nodes.len()];
        let cancel = ctx.cancel_token();
        if self.mode == ComponentMode::Strong {
            components::tarjan_components(&topology.csr, &mut labels, ctx, cancel.as_deref())?;
        } else {
            components::bfs_components(&topology.csr, &mut labels, None, cancel.as_deref())?;
        }
        // Match captured component views: labels ordered by smallest actual ID,
        // independent of Tarjan's reverse topological discovery order.
        let mut canonical = HashMap::new();
        let mut output = HashMap::with_capacity(labels.len());
        for (&node, label) in topology.nodes.iter().zip(labels) {
            if ctx.is_cancelled() {
                bail!("component labels cancelled");
            }
            let next = i64::try_from(canonical.len())?;
            let value = *canonical.entry(label).or_insert(next);
            output.insert(node, V::Int(value));
        }
        if ctx.is_cancelled() {
            bail!("component labels cancelled");
        }
        scope.variables_mut().set_node_map(&self.target, output);
        Ok(())
    }
}
pub(super) fn register(registry: &StepRegistry) -> Result<()> {
    registry.register(
        "graph.component_labels",
        StepMetadata {
            id: "graph.component_labels".into(),
            description: "Canonical per-node connected component labels".into(),
            cost_hint: CostHint::Linear,
        },
        |spec| {
            for (key, _) in spec.params.iter() {
                if !matches!(key.as_str(), "target" | "mode") {
                    bail!("graph.component_labels does not support parameter '{key}'");
                }
            }
            let target = spec.params.expect_text("target")?.to_owned();
            if target.trim().is_empty() {
                bail!("component labels require a nonempty target");
            }
            let mode = match spec.params.get("mode") {
                None => ComponentMode::Undirected,
                Some(V::Text(value)) => match value.as_str() {
                    "undirected" => ComponentMode::Undirected,
                    "weak" => ComponentMode::Weak,
                    "strong" => ComponentMode::Strong,
                    _ => bail!("mode must be undirected, weak or strong"),
                },
                _ => return Err(anyhow!("mode must be undirected, weak or strong")),
            };
            Ok(Box::new(ComponentLabelsStep { target, mode }))
        },
    )
}
