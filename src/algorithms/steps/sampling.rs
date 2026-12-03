//! Sampling step primitives.
//!
//! This module provides steps for:
//! - Random node/edge sampling with reproducible seeds
//! - Fraction-based and count-based sampling
//! - Reservoir sampling for streaming contexts
//!
//! All sampling operations support seeded RNG for reproducibility.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::subgraphs::Subgraph;
use crate::traits::SubgraphOperations;
use crate::types::{EdgeId, NodeId};

use super::super::{AlgorithmOutput, AlgorithmParamValue, Context, CostHint};
use super::core::{
    nested_effect, AtomicStepEffect, CheckedReadStep, Step, StepExecutor, StepMetadata, StepScope,
    StepVariables,
};

use super::read_scope::{sealed, ReadStep, ReadStepScope, SelectionPart};

/// Specification for sampling: either a fraction or absolute count.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SampleSpec {
    /// Sample a fraction of elements (0.0 to 1.0)
    Fraction { fraction: f64 },
    /// Sample an exact count of elements
    Count { count: usize },
}

impl SampleSpec {
    /// Calculate the number of elements to sample given a total count.
    fn calculate_sample_size(&self, total: usize) -> Result<usize> {
        match self {
            SampleSpec::Fraction { fraction } => {
                if !fraction.is_finite() || *fraction < 0.0 || *fraction > 1.0 {
                    bail!("Fraction must be between 0.0 and 1.0, got {}", fraction);
                }
                Ok((total as f64 * fraction).round() as usize)
            }
            SampleSpec::Count { count } => {
                if *count > total {
                    bail!("Cannot sample {} elements from {} total", count, total);
                }
                Ok(*count)
            }
        }
    }
}

/// Stable IDs from the validated selected source, including immutable pending reads.
fn checked_population(ctx: &Context, scope: &ReadStepScope<'_>, edges: bool) -> Result<Vec<usize>> {
    check_cancelled(ctx)?;
    scope.validate_selected_read()?;
    let ids = if edges {
        scope.ordered_edges()
    } else {
        scope.ordered_nodes()
    };
    check_cancelled(ctx)?;
    Ok(ids.to_vec())
}

fn check_cancelled(ctx: &Context) -> Result<()> {
    if ctx.is_cancelled() {
        bail!("sampling cancelled");
    }
    Ok(())
}

/// Algorithm R over stable IDs; one local RNG, bounded by available candidates.
fn sample_mask(
    ctx: &Context,
    ids: &[usize],
    count: usize,
    seed: Option<u64>,
) -> Result<HashMap<usize, AlgorithmParamValue>> {
    let reservoir = crate::subgraphs::sampling::sample_ids(ids, count, seed, || {
        check_cancelled(ctx).map_err(|error| crate::GraphError::InvalidInput(error.to_string()))
    })?;
    let mut result = HashMap::new();
    result.try_reserve(reservoir.len())?;
    for id in reservoir {
        check_cancelled(ctx)?;
        result.insert(id, AlgorithmParamValue::Int(1));
    }
    check_cancelled(ctx)?;
    Ok(result)
}

/// Sample nodes randomly from the subgraph.
///
/// Returns a map with sampled nodes marked as 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleNodesStep {
    spec: SampleSpec,
    seed: Option<u64>,
    target: String,
}

impl SampleNodesStep {
    pub fn new(spec: SampleSpec, seed: Option<u64>, target: impl Into<String>) -> Self {
        Self {
            spec,
            seed,
            target: target.into(),
        }
    }
}

impl Step for SampleNodesStep {
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "core.sample_nodes"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Sample nodes randomly with optional seed".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope<'_>) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for SampleNodesStep {}
impl ReadStep for SampleNodesStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        let ids = checked_population(ctx, scope, false)?;
        let count = self.spec.calculate_sample_size(ids.len())?;
        let result = sample_mask(ctx, &ids, count, self.seed)?;
        check_cancelled(ctx)?;
        scope.variables_mut().set_node_map(&self.target, result);
        Ok(())
    }
}

/// Sample edges randomly from the subgraph.
///
/// Returns a map with sampled edges marked as 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleEdgesStep {
    spec: SampleSpec,
    seed: Option<u64>,
    target: String,
}

impl SampleEdgesStep {
    pub fn new(spec: SampleSpec, seed: Option<u64>, target: impl Into<String>) -> Self {
        Self {
            spec,
            seed,
            target: target.into(),
        }
    }
}

impl Step for SampleEdgesStep {
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "core.sample_edges"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Sample edges randomly with optional seed".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope<'_>) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for SampleEdgesStep {}
impl ReadStep for SampleEdgesStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        let ids = checked_population(ctx, scope, true)?;
        let count = self.spec.calculate_sample_size(ids.len())?;
        let result = sample_mask(ctx, &ids, count, self.seed)?;
        check_cancelled(ctx)?;
        scope.variables_mut().set_edge_map(&self.target, result);
        Ok(())
    }
}

/// Invocation-bounded selected topology; never induce from the whole owner.
struct SelectionTopology {
    nodes: Vec<NodeId>,
    edges: Vec<EdgeId>,
    rows: HashMap<NodeId, Vec<(NodeId, EdgeId)>>,
    endpoints: HashMap<EdgeId, (NodeId, NodeId)>,
}
impl SelectionTopology {
    fn prepare(ctx: &Context, scope: &StepScope<'_>) -> Result<Self> {
        let mut variables = StepVariables::default();
        Self::prepare_read(
            ctx,
            &ReadStepScope::memory(scope.subgraph(), &mut variables, scope.fixed_selection()),
        )
    }
    fn prepare_read(ctx: &Context, scope: &ReadStepScope<'_>) -> Result<Self> {
        check_cancelled(ctx)?;
        scope.validate_selected_read()?;
        let edges = scope.ordered_edges().to_vec();
        let nodes = scope.ordered_nodes().to_vec();
        let mut rows: HashMap<_, Vec<_>> = nodes.iter().map(|&node| (node, Vec::new())).collect();
        let mut endpoints = HashMap::with_capacity(edges.len());
        for &edge in &edges {
            check_cancelled(ctx)?;
            let (source, target) = scope.edge_endpoints(edge)?;
            rows.get_mut(&source)
                .ok_or_else(|| anyhow::anyhow!("Missing selected source"))?
                .push((target, edge));
            if !scope.is_directed() && source != target {
                rows.get_mut(&target)
                    .ok_or_else(|| anyhow::anyhow!("Missing selected target"))?
                    .push((source, edge));
            }
            endpoints.insert(edge, (source, target));
        }
        for row in rows.values_mut() {
            row.sort_unstable();
        }
        Ok(Self {
            nodes,
            edges,
            rows,
            endpoints,
        })
    }

    fn validate(&self, ctx: &Context, scope: &StepScope<'_>, selector: &Subgraph) -> Result<()> {
        check_cancelled(ctx)?;
        if !Arc::ptr_eq(&scope.subgraph().graph(), &selector.graph()) {
            bail!("Subgraph selector belongs to a different graph owner");
        }
        self.validate_membership(ctx, selector.node_set(), selector.edge_set())
    }
    fn validate_membership(
        &self,
        ctx: &Context,
        nodes: &HashSet<NodeId>,
        edges: &HashSet<EdgeId>,
    ) -> Result<()> {
        for &node in nodes {
            check_cancelled(ctx)?;
            if !self.rows.contains_key(&node) {
                bail!(
                    "Subgraph selector node {} is outside active selection",
                    node
                );
            }
        }
        for &edge in edges {
            check_cancelled(ctx)?;
            let (source, target) = self.endpoints.get(&edge).ok_or_else(|| {
                anyhow::anyhow!(
                    "Subgraph selector edge {} is outside active selection",
                    edge
                )
            })?;
            if !nodes.contains(source) || !nodes.contains(target) {
                bail!(
                    "Subgraph selector edge {} endpoint is outside its node selection",
                    edge
                );
            }
        }
        Ok(())
    }

    fn induced(&self, ctx: &Context, nodes: &HashSet<NodeId>) -> Result<HashSet<EdgeId>> {
        let mut edges = HashSet::new();
        for node in nodes {
            check_cancelled(ctx)?;
            let row = self
                .rows
                .get(node)
                .ok_or_else(|| anyhow::anyhow!("Node {} is outside active selection", node))?;
            for &(neighbor, edge) in row {
                check_cancelled(ctx)?;
                if nodes.contains(&neighbor) {
                    edges.insert(edge);
                }
            }
        }
        Ok(edges)
    }
}

fn selected_output(
    _scope: &ReadStepScope<'_>,
    nodes: HashSet<NodeId>,
    edges: HashSet<EdgeId>,
    name: String,
) -> Result<SelectionPart> {
    Ok(SelectionPart {
        nodes: Arc::new(nodes),
        edges: Arc::new(edges),
        name,
        source: None,
        legacy: None,
    })
}
fn install_subgraphs(
    ctx: &Context,
    scope: &mut ReadStepScope<'_>,
    target: &str,
    outputs: Vec<SelectionPart>,
) -> Result<()> {
    scope.install_collection(ctx, target, outputs)
}

/// Iterate nodes and emit one subgraph per node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterateNodesStep {
    target: String,
}

impl IterateNodesStep {
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            target: target.into(),
        }
    }
}

impl Step for IterateNodesStep {
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::PendingSelections
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "sample.iterate_nodes"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Create one subgraph per node in the input".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for IterateNodesStep {}
impl ReadStep for IterateNodesStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope) -> Result<()> {
        let topology = SelectionTopology::prepare_read(ctx, scope)?;
        let mut outputs = Vec::with_capacity(topology.nodes.len());
        for &node in &topology.nodes {
            check_cancelled(ctx)?;
            let nodes = HashSet::from([node]);
            let edges = topology.induced(ctx, &nodes)?;
            outputs.push(selected_output(
                scope,
                nodes,
                edges,
                "sample_iterate_nodes".into(),
            )?);
        }
        install_subgraphs(ctx, scope, &self.target, outputs)
    }
}

/// Iterate edges and emit one subgraph per edge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterateEdgesStep {
    target: String,
}

impl IterateEdgesStep {
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            target: target.into(),
        }
    }
}

impl Step for IterateEdgesStep {
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::PendingSelections
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "sample.iterate_edges"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Create one subgraph per edge in the input".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for IterateEdgesStep {}
impl ReadStep for IterateEdgesStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope) -> Result<()> {
        let topology = SelectionTopology::prepare_read(ctx, scope)?;
        let mut outputs = Vec::with_capacity(topology.edges.len());
        for &edge in &topology.edges {
            check_cancelled(ctx)?;
            let (source, target) = topology.endpoints[&edge];
            outputs.push(selected_output(
                scope,
                HashSet::from([source, target]),
                HashSet::from([edge]),
                "sample_iterate_edges".into(),
            )?);
        }
        install_subgraphs(ctx, scope, &self.target, outputs)
    }
}

/// Expand each subgraph in an array to its k-hop neighborhood.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeighborsStep {
    source: String,
    hops: usize,
    target: String,
}

impl NeighborsStep {
    pub fn new(source: impl Into<String>, hops: usize, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            hops,
            target: target.into(),
        }
    }
}

impl Step for NeighborsStep {
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::PendingSelections
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "sample.neighbors"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Expand each seed subgraph to its k-hop neighborhood".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for NeighborsStep {}
impl ReadStep for NeighborsStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope) -> Result<()> {
        let topology = SelectionTopology::prepare_read(ctx, scope)?;
        let seeds: Vec<HashSet<NodeId>> =
            if let Some(seeds) = scope.collection(ctx, &self.source)? {
                for seed in &seeds {
                    topology.validate_membership(ctx, &seed.nodes, &seed.edges)?;
                }
                seeds
                    .iter()
                    .map(|seed| seed.nodes.as_ref().clone())
                    .collect()
            } else if let Ok(nodes) = scope.variables().node_map(&self.source) {
                let mut ids: Vec<_> = nodes.keys().copied().collect();
                ids.sort_unstable();
                let mut seeds = Vec::with_capacity(ids.len());
                for node in ids {
                    check_cancelled(ctx)?;
                    if !topology.rows.contains_key(&node) {
                        bail!("Neighborhood node {} is outside active selection", node);
                    }
                    seeds.push(HashSet::from([node]));
                }
                seeds
            } else {
                let edges = scope.variables().edge_map(&self.source)?;
                let mut ids: Vec<_> = edges.keys().copied().collect();
                ids.sort_unstable();
                let mut seeds = Vec::with_capacity(ids.len());
                for edge in ids {
                    check_cancelled(ctx)?;
                    let &(source, target) = topology.endpoints.get(&edge).ok_or_else(|| {
                        anyhow::anyhow!("Neighborhood edge {} is outside active selection", edge)
                    })?;
                    seeds.push(HashSet::from([source, target]));
                }
                seeds
            };
        let mut outputs = Vec::with_capacity(seeds.len());
        for mut visited in seeds {
            check_cancelled(ctx)?;
            let mut frontier: Vec<_> = visited.iter().copied().collect();
            frontier.sort_unstable();
            for _ in 0..self.hops {
                if frontier.is_empty() {
                    break;
                }
                let mut next = Vec::new();
                for node in frontier {
                    check_cancelled(ctx)?;
                    for &(neighbor, _) in &topology.rows[&node] {
                        check_cancelled(ctx)?;
                        if visited.insert(neighbor) {
                            next.push(neighbor);
                        }
                    }
                }
                next.sort_unstable();
                frontier = next;
            }
            let edges = topology.induced(ctx, &visited)?;
            outputs.push(selected_output(
                scope,
                visited,
                edges,
                format!("sample_neighbors_hops_{}", self.hops),
            )?);
        }
        install_subgraphs(ctx, scope, &self.target, outputs)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmitMode {
    PerSeed,
    Unified,
}

/// Emit subgraphs from a selection or existing subgraph array.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmitSubgraphsStep {
    source: String,
    target: String,
    mode: EmitMode,
    induced: bool,
}

impl EmitSubgraphsStep {
    pub fn new(
        source: impl Into<String>,
        target: impl Into<String>,
        mode: EmitMode,
        induced: bool,
    ) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            mode,
            induced,
        }
    }
}

impl Step for EmitSubgraphsStep {
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::PendingSelections
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "sample.emit_subgraphs"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Emit subgraphs from a selection".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for EmitSubgraphsStep {}
impl ReadStep for EmitSubgraphsStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope) -> Result<()> {
        let topology = SelectionTopology::prepare_read(ctx, scope)?;
        let mut selections: Vec<(HashSet<NodeId>, HashSet<EdgeId>)> = Vec::new();
        if let Some(array) = scope.collection(ctx, &self.source)? {
            for selector in array {
                topology.validate_membership(ctx, &selector.nodes, &selector.edges)?;
                selections.push((
                    selector.nodes.as_ref().clone(),
                    selector.edges.as_ref().clone(),
                ));
            }
            if matches!(self.mode, EmitMode::Unified) && !selections.is_empty() {
                let mut nodes = HashSet::new();
                let mut edges = HashSet::new();
                for (part_nodes, part_edges) in selections {
                    nodes.extend(part_nodes);
                    edges.extend(part_edges);
                }
                selections = vec![(nodes, edges)];
            }
        } else if let Ok(map) = scope.variables().node_map(&self.source) {
            let mut nodes: Vec<_> = map.keys().copied().collect();
            nodes.sort_unstable();
            for node in &nodes {
                check_cancelled(ctx)?;
                if !topology.rows.contains_key(node) {
                    bail!("Emission node {} is outside active selection", node);
                }
            }
            if matches!(self.mode, EmitMode::Unified) {
                selections.push((nodes.into_iter().collect(), HashSet::new()));
            } else {
                selections.extend(
                    nodes
                        .into_iter()
                        .map(|node| (HashSet::from([node]), HashSet::new())),
                );
            }
        } else {
            let map = scope.variables().edge_map(&self.source)?;
            let mut ids: Vec<_> = map.keys().copied().collect();
            ids.sort_unstable();
            let mut nodes = HashSet::new();
            let mut edges = HashSet::new();
            for edge in ids {
                check_cancelled(ctx)?;
                let &(source, target) = topology.endpoints.get(&edge).ok_or_else(|| {
                    anyhow::anyhow!("Emission edge {} is outside active selection", edge)
                })?;
                if matches!(self.mode, EmitMode::PerSeed) {
                    selections.push((HashSet::from([source, target]), HashSet::from([edge])));
                } else {
                    nodes.extend([source, target]);
                    edges.insert(edge);
                }
            }
            if matches!(self.mode, EmitMode::Unified) {
                selections.push((nodes, edges));
            }
        }
        let mut outputs = Vec::with_capacity(selections.len());
        for (nodes, original_edges) in selections {
            check_cancelled(ctx)?;
            let edges = if self.induced {
                topology.induced(ctx, &nodes)?
            } else {
                original_edges
            };
            outputs.push(selected_output(
                scope,
                nodes,
                edges,
                "sample_emit_subgraphs".into(),
            )?);
        }
        install_subgraphs(ctx, scope, &self.target, outputs)
    }
}

/// Frame-local owned results. Aggregate entity columns once, avoiding repeated
/// concatenation/sorting as each item completes; other payloads retain item scope.
enum OwnedColumn {
    Nodes(BTreeMap<NodeId, crate::AttrValue>),
    Edges(BTreeMap<EdgeId, crate::AttrValue>),
}
#[derive(Default)]
struct ForEachOutputs {
    columns: HashMap<String, OwnedColumn>,
    other: HashMap<String, AlgorithmOutput>,
}
impl ForEachOutputs {
    fn absorb(
        &mut self,
        target: &str,
        index: usize,
        outputs: HashMap<String, AlgorithmOutput>,
    ) -> Result<()> {
        for (key, output) in outputs {
            match output {
                AlgorithmOutput::NodeAttributes(rows) => {
                    let entry = self
                        .columns
                        .entry(key)
                        .or_insert_with(|| OwnedColumn::Nodes(BTreeMap::new()));
                    let OwnedColumn::Nodes(values) = entry else {
                        bail!("for_each output column type mismatch");
                    };
                    values.extend(rows);
                }
                AlgorithmOutput::EdgeAttributes(rows) => {
                    let entry = self
                        .columns
                        .entry(key)
                        .or_insert_with(|| OwnedColumn::Edges(BTreeMap::new()));
                    let OwnedColumn::Edges(values) = entry else {
                        bail!("for_each output column type mismatch");
                    };
                    values.extend(rows);
                }
                output => {
                    self.other
                        .insert(format!("for_each.{target}.{index}.{key}"), output);
                }
            }
        }
        Ok(())
    }

    fn finish(
        self,
        mut prior: HashMap<String, AlgorithmOutput>,
    ) -> Result<HashMap<String, AlgorithmOutput>> {
        for (key, column) in self.columns {
            let old = prior.remove(&key);
            let output = match (column, old) {
                (OwnedColumn::Nodes(rows), None) => {
                    AlgorithmOutput::NodeAttributes(rows.into_iter().collect())
                }
                (OwnedColumn::Edges(rows), None) => {
                    AlgorithmOutput::EdgeAttributes(rows.into_iter().collect())
                }
                (OwnedColumn::Nodes(rows), Some(AlgorithmOutput::NodeAttributes(previous))) => {
                    let mut values: BTreeMap<_, _> = previous.into_iter().collect();
                    values.extend(rows);
                    AlgorithmOutput::NodeAttributes(values.into_iter().collect())
                }
                (OwnedColumn::Edges(rows), Some(AlgorithmOutput::EdgeAttributes(previous))) => {
                    let mut values: BTreeMap<_, _> = previous.into_iter().collect();
                    values.extend(rows);
                    AlgorithmOutput::EdgeAttributes(values.into_iter().collect())
                }
                _ => bail!("for_each output column type mismatch with prior result"),
            };
            prior.insert(key, output);
        }
        prior.extend(self.other);
        Ok(prior)
    }
}

fn restore_outputs(ctx: &mut Context, outputs: HashMap<String, AlgorithmOutput>) {
    for (key, output) in outputs {
        ctx.add_output(key, output);
    }
}

/// Map a sub-pipeline over each subgraph in a subgraph array.
pub struct ForEachSubgraphStep {
    source: String,
    target: String,
    body_steps: Vec<Box<dyn Step>>,
}

impl ForEachSubgraphStep {
    pub fn new(
        source: impl Into<String>,
        target: impl Into<String>,
        body_steps: Vec<Box<dyn Step>>,
    ) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            body_steps,
        }
    }
}

impl Step for ForEachSubgraphStep {
    fn supports_child_topology(&self) -> bool {
        self.body_steps
            .iter()
            .all(|step| step.supports_child_topology())
    }
    fn atomic_effect(&self) -> AtomicStepEffect {
        match nested_effect(&self.body_steps) {
            AtomicStepEffect::ImmutableInputs
            | AtomicStepEffect::PendingProperties
            | AtomicStepEffect::PendingSelections => AtomicStepEffect::PendingSelections,
            effect => effect,
        }
    }

    fn supports_atomic_properties(&self) -> bool {
        self.body_steps
            .iter()
            .all(|step| step.supports_atomic_properties())
    }

    fn prepare_read_kernel(&self) -> Result<Option<Box<dyn ReadStep + '_>>> {
        if self.atomic_effect() == AtomicStepEffect::Unsupported {
            return Ok(None);
        }
        let mut body = Vec::with_capacity(self.body_steps.len());
        for step in &self.body_steps {
            let Some(prepared) = CheckedReadStep::try_new(step.as_ref())? else {
                return Ok(None);
            };
            body.push(prepared);
        }
        Ok(Some(Box::new(PreparedForEach {
            source: &self.source,
            target: &self.target,
            body,
            topology: self.atomic_effect() == AtomicStepEffect::Topology,
        })))
    }

    fn id(&self) -> &'static str {
        "sample.for_each"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Map a sub-pipeline over subgraphs".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn apply(&self, ctx: &mut Context, scope: &mut StepScope) -> Result<()> {
        if let Some(prepared) = self.prepare_read_kernel()? {
            return prepared.apply_read(ctx, &mut scope.read_scope());
        }
        check_cancelled(ctx)?;
        if ctx.property_batch.as_ref().is_some_and(|batch| {
            let effect = self.atomic_effect();
            effect == AtomicStepEffect::Unsupported
                || (batch.has_topology() && effect == AtomicStepEffect::Properties)
        }) {
            bail!("for_each body does not support this atomic execution scope");
        }
        let topology = SelectionTopology::prepare(ctx, scope)?;
        let inputs = scope.variables().subgraph_array(&self.source)?;
        // Validate every item before any child can stage a property assignment.
        for selector in inputs {
            topology.validate(ctx, scope, selector)?;
        }
        let prior = ctx.take_outputs();
        let mut collected = ForEachOutputs::default();
        let result: Result<Vec<Subgraph>> = (|| {
            let mut outputs = Vec::new();
            for (index, selector) in inputs.iter().enumerate() {
                check_cancelled(ctx)?;
                // A live execution frame reads through the staged overlay before
                // topology; the executor binds pending topology when necessary.
                let frame = Subgraph::new(
                    selector.graph(),
                    selector.node_set().clone(),
                    selector.edge_set().clone(),
                    "for_each frame".into(),
                );
                let mut vars = StepVariables::default();
                let mut executor = StepExecutor::for_frame(&frame, true);
                for step in &self.body_steps {
                    check_cancelled(ctx)?;
                    executor.apply(ctx, &mut vars, step.as_ref())?;
                    collected.absorb(&self.target, index, ctx.take_outputs())?;
                }
                check_cancelled(ctx)?;
                let has_output = vars.contains("__sample_output__");
                let inner_scope = StepScope::new(selector, &mut vars);
                let inner_topology = SelectionTopology::prepare(ctx, &inner_scope)?;
                if has_output {
                    // An explicit empty array emits zero, while an absent output
                    // preserves the input. Wrong-typed output is an error.
                    let array = inner_scope
                        .variables()
                        .subgraph_array("__sample_output__")?;
                    for output in array {
                        inner_topology.validate(ctx, &inner_scope, output)?;
                        outputs.push(output.clone());
                    }
                } else {
                    outputs.push(selector.clone());
                }
            }
            check_cancelled(ctx)?;
            Ok(outputs)
        })();
        let outputs = match result {
            Ok(outputs) => outputs,
            Err(error) => {
                ctx.take_outputs();
                restore_outputs(ctx, prior);
                return Err(error);
            }
        };
        finish_for_each(ctx, prior, collected)?;
        scope
            .variables_mut()
            .set_subgraph_array(&self.target, outputs);
        Ok(())
    }
}

fn finish_for_each(
    ctx: &mut Context,
    prior: HashMap<String, AlgorithmOutput>,
    collected: ForEachOutputs,
) -> Result<()> {
    // Validate result kinds before consuming prior payloads, preserving those
    // payloads if a custom non-atomic body used conflicting output keys.
    for (key, column) in &collected.columns {
        if let Some(old) = prior.get(key) {
            if !matches!(
                (column, old),
                (OwnedColumn::Nodes(_), AlgorithmOutput::NodeAttributes(_))
                    | (OwnedColumn::Edges(_), AlgorithmOutput::EdgeAttributes(_))
            ) {
                restore_outputs(ctx, prior);
                bail!("for_each output column type mismatch with prior result");
            }
        }
    }
    if let Err(error) = check_cancelled(ctx) {
        restore_outputs(ctx, prior);
        return Err(error);
    }
    let merged = collected.finish(prior)?;
    restore_outputs(ctx, merged);
    Ok(())
}

struct PreparedForEach<'a> {
    source: &'a str,
    target: &'a str,
    body: Vec<CheckedReadStep<'a>>,
    topology: bool,
}
impl sealed::Sealed for PreparedForEach<'_> {}
impl ReadStep for PreparedForEach<'_> {
    fn needs_retained_history(&self) -> bool {
        self.body
            .iter()
            .any(CheckedReadStep::needs_retained_history)
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        check_cancelled(ctx)?;
        let topology = SelectionTopology::prepare_read(ctx, scope)?;
        let inputs = scope
            .collection(ctx, self.source)?
            .ok_or_else(|| anyhow::anyhow!("for_each requires a subgraph array"))?;
        // Validate every selector before staging any child write.
        for part in &inputs {
            topology.validate_membership(ctx, &part.nodes, &part.edges)?;
        }
        // All selectors were checked. An empty body preserves its input pins and
        // cannot observe pending values, so no projected child frame is needed.
        if self.body.is_empty() {
            return scope.install_collection(ctx, self.target, inputs);
        }
        let prior = ctx.take_outputs();
        let mut collected = ForEachOutputs::default();
        let result: Result<Vec<SelectionPart>> = (|| {
            let mut outputs = Vec::new();
            for (index, part) in inputs.into_iter().enumerate() {
                check_cancelled(ctx)?;
                let (emitted, authority) = scope.with_child_executor(
                    ctx,
                    &part,
                    self.topology,
                    |ctx, mut executor, variables| {
                        for step in &self.body {
                            executor.apply_prepared(ctx, variables, step)?;
                            collected.absorb(self.target, index, ctx.take_outputs())?;
                        }
                        check_cancelled(ctx)?;
                        // Decode through the parent authority, retaining the child's exact pins.
                        Ok(std::mem::take(variables))
                    },
                )?;
                if emitted.contains("__sample_output__") {
                    let mut emitted = emitted;
                    let children = scope
                        .collection_from(ctx, &mut emitted, "__sample_output__")?
                        .ok_or_else(|| {
                            anyhow::anyhow!("__sample_output__ must be a subgraph array")
                        })?;
                    let allowed = authority
                        .map(|frame| {
                            ctx.property_batch
                                .as_ref()
                                .ok_or_else(|| anyhow::anyhow!("missing child atomic batch"))
                                .map(|batch| batch.frame_membership(frame))
                        })
                        .transpose()?;
                    for child in &children {
                        if allowed.is_none() {
                            topology.validate_membership(ctx, &child.nodes, &child.edges)?;
                        }
                        let (nodes, edges) = allowed
                            .as_ref()
                            .map_or((&*part.nodes, &*part.edges), |(nodes, edges)| {
                                (nodes, edges)
                            });
                        if !child.nodes.is_subset(nodes) || !child.edges.is_subset(edges) {
                            bail!("Subgraph selector is outside fixed child selection");
                        }
                    }
                    outputs.extend(children);
                } else {
                    outputs.push(part);
                }
                if let Some(frame) = authority {
                    ctx.property_batch
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("missing child atomic batch"))?
                        .finish_child_frame(frame);
                }
            }
            check_cancelled(ctx)?;
            Ok(outputs)
        })();
        let outputs = match result {
            Ok(outputs) => outputs,
            Err(error) => {
                ctx.take_outputs();
                restore_outputs(ctx, prior);
                return Err(error);
            }
        };
        let value = match scope.collection_value(ctx, outputs) {
            Ok(value) => value,
            Err(error) => {
                ctx.take_outputs();
                restore_outputs(ctx, prior);
                return Err(error);
            }
        };
        finish_for_each(ctx, prior, collected)?;
        scope.variables_mut().set_value(self.target, value);
        Ok(())
    }
}

/// Reservoir sample from a streaming source.
///
/// Samples k elements from a node or edge map variable,
/// maintaining uniform probability even when total size is unknown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReservoirSampleStep {
    source: String,
    k: usize,
    seed: Option<u64>,
    target: String,
    entity_type: EntityType,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityType {
    Nodes,
    Edges,
}

impl ReservoirSampleStep {
    pub fn new(
        source: impl Into<String>,
        k: usize,
        seed: Option<u64>,
        target: impl Into<String>,
        entity_type: EntityType,
    ) -> Self {
        Self {
            source: source.into(),
            k,
            seed,
            target: target.into(),
            entity_type,
        }
    }
}

impl Step for ReservoirSampleStep {
    fn atomic_effect(&self) -> AtomicStepEffect {
        AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "core.reservoir_sample"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Reservoir sample k elements from a map variable".to_string(),
            cost_hint: CostHint::Linear,
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope<'_>) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for ReservoirSampleStep {}
impl ReadStep for ReservoirSampleStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        let edges = matches!(self.entity_type, EntityType::Edges);
        let population = checked_population(ctx, scope, edges)?;
        let source = if edges {
            scope.variables().edge_map(&self.source)?
        } else {
            scope.variables().node_map(&self.source)?
        };
        let mut ids: Vec<_> = source.keys().copied().collect();
        ids.sort_unstable();
        // Validate every source ID even for k=0; never silently drop foreign rows.
        let mut eligible = population.iter().peekable();
        for &id in &ids {
            check_cancelled(ctx)?;
            while eligible.peek().is_some_and(|&&candidate| candidate < id) {
                eligible.next();
            }
            if eligible.peek().copied().copied() != Some(id) {
                bail!("Reservoir source ID {} is outside active selection", id);
            }
        }
        let result = sample_mask(ctx, &ids, self.k, self.seed)?;
        check_cancelled(ctx)?;
        if edges {
            scope.variables_mut().set_edge_map(&self.target, result);
        } else {
            scope.variables_mut().set_node_map(&self.target, result);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_spec_fraction() {
        let spec = SampleSpec::Fraction { fraction: 0.5 };
        assert_eq!(spec.calculate_sample_size(100).unwrap(), 50);
        assert_eq!(spec.calculate_sample_size(10).unwrap(), 5);
    }

    #[test]
    fn test_sample_spec_count() {
        let spec = SampleSpec::Count { count: 10 };
        assert_eq!(spec.calculate_sample_size(100).unwrap(), 10);
        assert_eq!(spec.calculate_sample_size(10).unwrap(), 10);
    }

    #[test]
    fn test_sample_spec_invalid_fraction() {
        let spec = SampleSpec::Fraction { fraction: 1.5 };
        assert!(spec.calculate_sample_size(100).is_err());
    }

    #[test]
    fn test_sample_spec_count_too_large() {
        let spec = SampleSpec::Count { count: 150 };
        assert!(spec.calculate_sample_size(100).is_err());
    }

    #[test]
    fn test_sample_reproducibility() {
        // Same seed should produce same sample
        let spec1 = SampleSpec::Fraction { fraction: 0.5 };
        let spec2 = SampleSpec::Fraction { fraction: 0.5 };

        // This test would need a full integration test setup
        // Just verify specs are equal for now
        assert!(matches!(spec1, SampleSpec::Fraction { fraction: 0.5 }));
        assert!(matches!(spec2, SampleSpec::Fraction { fraction: 0.5 }));
    }
}

#[cfg(test)]
mod checked_tests {
    use super::*;
    use crate::ownership::OwnerCell;
    use crate::Graph;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn selection() -> Subgraph {
        let mut graph = Graph::new_directed_manual();
        graph.add_nodes(6).unwrap();
        for (source, target) in [(1, 3), (1, 3), (3, 3), (5, 1), (0, 1)] {
            graph.add_edge(source, target).expect("edge");
        }
        Subgraph::from_nodes(
            Arc::new(OwnerCell::new(graph)),
            [1, 3, 5].into_iter().collect(),
            "selection".into(),
        )
        .expect("selection")
    }

    #[test]
    fn seeded_sampling_is_repeatable_isolated_and_keeps_selected_entity_identity() {
        let selection = selection();
        let mut vars = StepVariables::default();
        let mut scope = StepScope::new(&selection, &mut vars);
        let step = SampleNodesStep::new(SampleSpec::Count { count: 2 }, Some(19), "sample");
        fastrand::seed(43);
        let expected = fastrand::u64(..);
        fastrand::seed(43);
        step.apply(&mut Context::new(), &mut scope).expect("sample");
        assert_eq!(
            fastrand::u64(..),
            expected,
            "seeded sampler must not reseed or consume shared RNG"
        );
        let first = scope
            .variables()
            .node_map("sample")
            .expect("sample")
            .clone();
        step.apply(&mut Context::new(), &mut scope).expect("repeat");
        assert_eq!(
            scope.variables().node_map("sample").expect("sample"),
            &first
        );
        assert_eq!(first.len(), 2);
        assert!(first.keys().all(|id| [1, 3, 5].contains(id)));
        SampleEdgesStep::new(SampleSpec::Fraction { fraction: 1.0 }, Some(19), "edges")
            .apply(&mut Context::new(), &mut scope)
            .expect("edges");
        let edges = scope.variables().edge_map("edges").expect("edges");
        assert_eq!(edges.len(), 4);
        assert!(!edges.contains_key(&4));
        assert!(edges.contains_key(&0) && edges.contains_key(&1) && edges.contains_key(&2));
    }

    #[test]
    fn reservoir_order_is_stable_caps_allocation_and_validates_even_zero_requests() {
        let selection = selection();
        let mut vars = StepVariables::default();
        let source: HashMap<_, _> = [5, 1, 3]
            .into_iter()
            .map(|id| (id, AlgorithmParamValue::Int(0)))
            .collect();
        vars.set_node_map("source", source.clone());
        let mut scope = StepScope::new(&selection, &mut vars);
        let step = ReservoirSampleStep::new("source", 2, Some(7), "sample", EntityType::Nodes);
        step.apply(&mut Context::new(), &mut scope).expect("sample");
        let expected = scope
            .variables()
            .node_map("sample")
            .expect("sample")
            .clone();
        scope.variables_mut().set_node_map(
            "source",
            [1, 3, 5]
                .into_iter()
                .map(|id| (id, AlgorithmParamValue::None))
                .collect(),
        );
        step.apply(&mut Context::new(), &mut scope).expect("repeat");
        assert_eq!(
            scope.variables().node_map("sample").expect("repeat"),
            &expected
        );
        ReservoirSampleStep::new("source", usize::MAX, Some(7), "source", EntityType::Nodes)
            .apply(&mut Context::new(), &mut scope)
            .expect("oversized cap");
        assert_eq!(
            scope.variables().node_map("source").expect("source").len(),
            3
        );
        scope
            .variables_mut()
            .set_node_map("source", HashMap::from([(0, AlgorithmParamValue::Int(1))]));
        assert!(
            ReservoirSampleStep::new("source", 0, Some(7), "sample", EntityType::Nodes)
                .apply(&mut Context::new(), &mut scope)
                .is_err()
        );
        assert_eq!(
            scope.variables().node_map("sample").expect("unchanged"),
            &expected
        );
    }

    #[test]
    fn invalid_fraction_inactive_selection_and_cancellation_never_replace_outputs() {
        for fraction in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(SampleSpec::Fraction { fraction }
                .calculate_sample_size(0)
                .is_err());
        }
        let selection = selection();
        let mut vars = StepVariables::default();
        let original = HashMap::from([(1, AlgorithmParamValue::Int(9))]);
        vars.set_node_map("sample", original.clone());
        let mut scope = StepScope::new(&selection, &mut vars);
        let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
        assert!(
            SampleNodesStep::new(SampleSpec::Count { count: 0 }, None, "sample")
                .apply(&mut ctx, &mut scope)
                .is_err()
        );
        assert_eq!(
            scope.variables().node_map("sample").expect("unchanged"),
            &original
        );
        selection
            .graph()
            .borrow_mut()
            .remove_node(5)
            .expect("remove");
        assert!(
            SampleNodesStep::new(SampleSpec::Count { count: 0 }, None, "sample")
                .apply(&mut Context::new(), &mut scope)
                .is_err()
        );
        assert_eq!(
            scope.variables().node_map("sample").expect("unchanged"),
            &original
        );
    }
}

#[cfg(test)]
mod subgraph_sampling_tests {
    use super::*;
    use crate::ownership::OwnerCell;
    use crate::Graph;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn selection(directed: bool) -> Subgraph {
        let mut graph = if directed {
            Graph::new_directed_manual()
        } else {
            Graph::new_undirected_manual()
        };
        graph.add_nodes(6).unwrap();
        for (u, v) in [(1, 3), (1, 3), (3, 3), (5, 1), (0, 1), (1, 1)] {
            graph.add_edge(u, v).expect("edge");
        }
        Subgraph::new(
            Arc::new(OwnerCell::new(graph)),
            HashSet::from([1, 3, 5]),
            HashSet::from([0, 2, 3]),
            "bounded".into(),
        )
    }
    fn contents(array: &[Subgraph]) -> Vec<(Vec<NodeId>, Vec<EdgeId>)> {
        array
            .iter()
            .map(|sg| (sg.ordered_nodes().to_vec(), sg.ordered_edges().to_vec()))
            .collect()
    }

    #[test]
    fn iteration_is_ordered_and_never_reintroduces_unselected_owner_edges() {
        let selected = selection(true);
        let mut vars = StepVariables::default();
        let mut scope = StepScope::new(&selected, &mut vars);
        IterateNodesStep::new("nodes")
            .apply(&mut Context::new(), &mut scope)
            .expect("nodes");
        assert_eq!(
            contents(scope.variables().subgraph_array("nodes").expect("nodes")),
            [(vec![1], vec![]), (vec![3], vec![2]), (vec![5], vec![])]
        );
        IterateEdgesStep::new("edges")
            .apply(&mut Context::new(), &mut scope)
            .expect("edges");
        assert_eq!(
            contents(scope.variables().subgraph_array("edges").expect("edges")),
            [
                (vec![1, 3], vec![0]),
                (vec![3], vec![2]),
                (vec![1, 5], vec![3])
            ]
        );
    }

    #[test]
    fn neighborhoods_are_outgoing_or_undirected_and_induced_only_within_invocation() {
        for directed in [false, true] {
            let selected = selection(directed);
            let mut vars = StepVariables::default();
            let seed = Subgraph::new(
                selected.graph(),
                HashSet::from([1]),
                HashSet::new(),
                "seed".into(),
            );
            vars.set_subgraph_array("seeds", vec![seed]);
            let mut scope = StepScope::new(&selected, &mut vars);
            NeighborsStep::new("seeds", 0, "zero")
                .apply(&mut Context::new(), &mut scope)
                .expect("zero");
            assert_eq!(
                contents(scope.variables().subgraph_array("zero").expect("zero")),
                [(vec![1], vec![])]
            );
            NeighborsStep::new("seeds", 1, "one")
                .apply(&mut Context::new(), &mut scope)
                .expect("one");
            let expected = if directed {
                (vec![1, 3], vec![0, 2])
            } else {
                (vec![1, 3, 5], vec![0, 2, 3])
            };
            assert_eq!(
                contents(scope.variables().subgraph_array("one").expect("one")),
                [expected]
            );
            NeighborsStep::new("seeds", usize::MAX, "all")
                .apply(&mut Context::new(), &mut scope)
                .expect("saturates");
            assert!(scope.variables().subgraph_array("all").expect("all")[0]
                .node_set()
                .is_subset(selected.node_set()));
        }
    }

    #[test]
    fn emission_honors_induced_for_each_source_and_mode() {
        let selected = selection(true);
        let mut vars = StepVariables::default();
        vars.set_node_map(
            "nodes",
            HashMap::from([
                (1, AlgorithmParamValue::Int(0)),
                (3, AlgorithmParamValue::None),
            ]),
        );
        vars.set_edge_map("edges", HashMap::from([(0, AlgorithmParamValue::Int(0))]));
        vars.set_subgraph_array(
            "array",
            vec![Subgraph::new(
                selected.graph(),
                HashSet::from([1, 3]),
                HashSet::from([0]),
                "seed".into(),
            )],
        );
        let mut scope = StepScope::new(&selected, &mut vars);
        for induced in [false, true] {
            for source in ["nodes", "edges", "array"] {
                for mode in [EmitMode::PerSeed, EmitMode::Unified] {
                    EmitSubgraphsStep::new(source, "result", mode, induced)
                        .apply(&mut Context::new(), &mut scope)
                        .expect("emit");
                    let output =
                        contents(scope.variables().subgraph_array("result").expect("result"));
                    if source == "nodes" && matches!(mode, EmitMode::PerSeed) {
                        assert_eq!(
                            output,
                            [
                                (vec![1], vec![]),
                                (vec![3], if induced { vec![2] } else { vec![] })
                            ]
                        );
                    } else {
                        let edges = if induced {
                            vec![0, 2]
                        } else if source == "nodes" {
                            vec![]
                        } else {
                            vec![0]
                        };
                        assert_eq!(output, [(vec![1, 3], edges)]);
                    }
                }
            }
        }
    }

    #[test]
    fn foreign_owner_escaping_or_malformed_seeds_and_cancellation_preserve_outputs() {
        let selected = selection(true);
        let mut vars = StepVariables::default();
        vars.set_subgraph_array("result", vec![selected.clone()]);
        let original = contents(vars.subgraph_array("result").expect("result"));
        let foreign = selection(true);
        let bad_seeds = [
            foreign,
            Subgraph::new(
                selected.graph(),
                HashSet::from([0]),
                HashSet::new(),
                "outside".into(),
            ),
            Subgraph::new(
                selected.graph(),
                HashSet::from([1]),
                HashSet::from([0]),
                "malformed".into(),
            ),
        ];
        for seed in bad_seeds {
            vars.set_subgraph_array("seeds", vec![seed]);
            let mut scope = StepScope::new(&selected, &mut vars);
            assert!(NeighborsStep::new("seeds", 0, "result")
                .apply(&mut Context::new(), &mut scope)
                .is_err());
            assert!(
                EmitSubgraphsStep::new("seeds", "result", EmitMode::PerSeed, false)
                    .apply(&mut Context::new(), &mut scope)
                    .is_err()
            );
            assert_eq!(
                contents(
                    scope
                        .variables()
                        .subgraph_array("result")
                        .expect("unchanged")
                ),
                original
            );
        }
        let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
        let mut scope = StepScope::new(&selected, &mut vars);
        assert!(IterateEdgesStep::new("result")
            .apply(&mut ctx, &mut scope)
            .is_err());
        assert_eq!(
            contents(
                scope
                    .variables()
                    .subgraph_array("result")
                    .expect("unchanged")
            ),
            original
        );
    }

    #[test]
    fn empty_map_and_empty_array_unified_conventions_remain_explicit() {
        let selected = selection(true);
        let mut vars = StepVariables::default();
        vars.set_node_map("map", HashMap::new());
        vars.set_subgraph_array("array", vec![]);
        let mut scope = StepScope::new(&selected, &mut vars);
        for source in ["map", "array"] {
            EmitSubgraphsStep::new(source, "result", EmitMode::Unified, true)
                .apply(&mut Context::new(), &mut scope)
                .expect("empty");
            assert_eq!(
                scope
                    .variables()
                    .subgraph_array("result")
                    .expect("result")
                    .len(),
                usize::from(source == "map")
            );
        }
    }
}

#[cfg(test)]
mod foreach_tests {
    use super::*;
    use crate::ownership::OwnerCell;
    use crate::{
        algorithms::{
            steps::core::{global_step_registry, StepSpec},
            AlgorithmParams,
        },
        AttrValue, Graph,
    };
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    fn fixture() -> Subgraph {
        let mut graph = Graph::new_directed_manual();
        graph.add_nodes(3).unwrap();
        graph.add_edge(0, 1).expect("edge");
        graph.add_edge(1, 2).expect("edge");
        Subgraph::from_nodes(
            Arc::new(OwnerCell::new(graph)),
            (0..3).collect(),
            "root".into(),
        )
        .expect("root")
    }
    fn body(definitions: serde_json::Value) -> Vec<Box<dyn Step>> {
        crate::algorithms::steps::ensure_core_steps_registered();
        definitions
            .as_array()
            .expect("array")
            .iter()
            .map(|value| {
                global_step_registry()
                    .instantiate(&StepSpec {
                        id: value["id"].as_str().expect("id").into(),
                        params: AlgorithmParams::from_json_map(
                            value["params"].as_object().expect("params"),
                        )
                        .expect("params"),
                        inputs: vec![],
                        outputs: vec![],
                    })
                    .expect("step")
            })
            .collect()
    }

    #[test]
    fn foreach_flattens_all_ordered_results_and_distinguishes_empty_from_missing() {
        let root = fixture();
        let mut vars = StepVariables::default();
        let mut scope = StepScope::new(&root, &mut vars);
        IterateEdgesStep::new("inputs")
            .apply(&mut Context::new(), &mut scope)
            .expect("seeds");
        let step = ForEachSubgraphStep::new(
            "inputs",
            "result",
            body(serde_json::json!([
                {"id":"sample.iterate_nodes","params":{"target":"nodes"}},
                {"id":"sample.emit_subgraphs","params":{"source":"nodes","target":"__sample_output__","induced":false}}
            ])),
        );
        assert!(step.supports_atomic_properties());
        step.apply(&mut Context::new(), &mut scope).expect("flat");
        let nodes: Vec<_> = scope
            .variables()
            .subgraph_array("result")
            .expect("result")
            .iter()
            .map(|sg| sg.ordered_nodes().to_vec())
            .collect();
        assert_eq!(nodes, [vec![0], vec![1], vec![1], vec![2]]);
        let empty = ForEachSubgraphStep::new(
            "inputs",
            "result",
            body(serde_json::json!([
                {"id":"core.sample_nodes","params":{"target":"mask","count":0}},
                {"id":"sample.emit_subgraphs","params":{"source":"mask","target":"__sample_output__","induced":false}}
            ])),
        );
        empty.apply(&mut Context::new(), &mut scope).expect("empty");
        assert!(scope
            .variables()
            .subgraph_array("result")
            .expect("result")
            .is_empty());
        ForEachSubgraphStep::new("inputs", "result", vec![])
            .apply(&mut Context::new(), &mut scope)
            .expect("fallback");
        assert_eq!(
            scope
                .variables()
                .subgraph_array("result")
                .expect("fallback")
                .len(),
            2
        );
    }

    struct Unsupported;
    impl Step for Unsupported {
        fn id(&self) -> &'static str {
            "test.unsupported"
        }
        fn apply(&self, _: &mut Context, _: &mut StepScope<'_>) -> Result<()> {
            bail!("must not run")
        }
    }
    #[test]
    fn recursive_preflight_rejects_unsupported_children_even_with_zero_inputs() {
        let inner = ForEachSubgraphStep::new("inner", "out", vec![Box::new(Unsupported)]);
        let outer = ForEachSubgraphStep::new("inputs", "out", vec![Box::new(inner)]);
        assert!(!outer.supports_atomic_properties());
        assert!(ForEachSubgraphStep::new("inputs", "out", vec![]).supports_atomic_properties());
    }

    struct Cancel {
        token: Arc<AtomicBool>,
    }
    impl Step for Cancel {
        fn id(&self) -> &'static str {
            "test.cancel"
        }
        fn apply(&self, ctx: &mut Context, _: &mut StepScope<'_>) -> Result<()> {
            ctx.add_output("discard", AlgorithmOutput::Histogram(vec![1]));
            self.token.store(true, Ordering::SeqCst);
            Ok(())
        }
    }
    #[test]
    fn cancellation_restores_prior_owned_outputs_and_target_array() {
        let root = fixture();
        let mut vars = StepVariables::default();
        vars.set_subgraph_array("inputs", vec![root.clone()]);
        vars.set_subgraph_array("result", vec![root.clone()]);
        let token = Arc::new(AtomicBool::new(false));
        let mut ctx = Context::with_cancel_token(token.clone());
        ctx.add_output("prior", AlgorithmOutput::Histogram(vec![9]));
        let mut scope = StepScope::new(&root, &mut vars);
        assert!(
            ForEachSubgraphStep::new("inputs", "result", vec![Box::new(Cancel { token })])
                .apply(&mut ctx, &mut scope)
                .is_err()
        );
        let outputs = ctx.take_outputs();
        assert_eq!(outputs.len(), 1);
        assert!(matches!(&outputs["prior"],AlgorithmOutput::Histogram(values) if values==&vec![9]));
        assert_eq!(
            scope
                .variables()
                .subgraph_array("result")
                .expect("unchanged")[0]
                .ordered_nodes()
                .as_ref(),
            &[0, 1, 2]
        );
    }

    struct Escape;
    impl Step for Escape {
        fn id(&self) -> &'static str {
            "test.escape"
        }
        fn apply(&self, _: &mut Context, scope: &mut StepScope<'_>) -> Result<()> {
            let graph = scope.subgraph().graph();
            scope.variables_mut().set_subgraph_array(
                "__sample_output__",
                vec![Subgraph::new(
                    graph,
                    HashSet::from([2]),
                    HashSet::new(),
                    "escaped".into(),
                )],
            );
            Ok(())
        }
    }

    #[test]
    fn wrong_typed_or_escaping_child_output_preserves_prior_result() {
        let root = fixture();
        let mut vars = StepVariables::default();
        vars.set_subgraph_array("inputs", vec![root.clone()]);
        vars.set_subgraph_array("result", vec![root.clone()]);
        let mut scope = StepScope::new(&root, &mut vars);
        let step = ForEachSubgraphStep::new(
            "inputs",
            "result",
            body(serde_json::json!([
                {"id":"core.init_nodes","params":{"target":"__sample_output__","value":1}}
            ])),
        );
        assert!(step.apply(&mut Context::new(), &mut scope).is_err());
        assert_eq!(
            scope
                .variables()
                .subgraph_array("result")
                .expect("unchanged")
                .len(),
            1
        );
        let seed = Subgraph::new(
            root.graph(),
            HashSet::from([0]),
            HashSet::new(),
            "small".into(),
        );
        scope
            .variables_mut()
            .set_subgraph_array("inputs", vec![seed]);
        assert!(
            ForEachSubgraphStep::new("inputs", "result", vec![Box::new(Escape)])
                .apply(&mut Context::new(), &mut scope)
                .is_err()
        );
        assert_eq!(
            scope
                .variables()
                .subgraph_array("result")
                .expect("unchanged")
                .len(),
            1
        );
    }

    #[test]
    fn all_input_owners_validate_before_any_child_runs() {
        struct Count(Arc<std::sync::atomic::AtomicUsize>);
        impl Step for Count {
            fn id(&self) -> &'static str {
                "test.count"
            }
            fn apply(&self, _: &mut Context, _: &mut StepScope<'_>) -> Result<()> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
        let root = fixture();
        let foreign = fixture();
        let mut vars = StepVariables::default();
        vars.set_subgraph_array("inputs", vec![root.clone(), foreign]);
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut scope = StepScope::new(&root, &mut vars);
        assert!(
            ForEachSubgraphStep::new("inputs", "result", vec![Box::new(Count(count.clone()))])
                .apply(&mut Context::new(), &mut scope)
                .is_err()
        );
        assert_eq!(count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn owned_frames_merge_columns_once_with_last_values_and_keep_item_payloads() {
        let mut frame = ForEachOutputs::default();
        let mut prior = HashMap::from([(
            "node_attributes.x".into(),
            AlgorithmOutput::NodeAttributes(vec![(9, AttrValue::Int(9))]),
        )]);
        prior.insert("untouched".into(), AlgorithmOutput::Histogram(vec![8]));
        frame
            .absorb(
                "out",
                0,
                HashMap::from([
                    (
                        "node_attributes.x".into(),
                        AlgorithmOutput::NodeAttributes(vec![
                            (0, AttrValue::Int(1)),
                            (1, AttrValue::Int(1)),
                        ]),
                    ),
                    ("histograms.h".into(), AlgorithmOutput::Histogram(vec![2])),
                ]),
            )
            .expect("first");
        frame
            .absorb(
                "out",
                1,
                HashMap::from([
                    (
                        "node_attributes.x".into(),
                        AlgorithmOutput::NodeAttributes(vec![(1, AttrValue::Int(2))]),
                    ),
                    ("histograms.h".into(), AlgorithmOutput::Histogram(vec![3])),
                ]),
            )
            .expect("second");
        let output = frame.finish(prior).expect("finish");
        assert!(
            matches!(&output["node_attributes.x"],AlgorithmOutput::NodeAttributes(rows) if rows==&vec![(0,AttrValue::Int(1)),(1,AttrValue::Int(2)),(9,AttrValue::Int(9))])
        );
        assert!(output.contains_key("for_each.out.0.histograms.h"));
        assert!(output.contains_key("for_each.out.1.histograms.h"));
        assert!(output.contains_key("untouched"));
    }
}
