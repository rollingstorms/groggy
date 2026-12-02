//! Core types and traits for the step system.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

static STEP_VARIABLES_COUNTER: AtomicU64 = AtomicU64::new(0);

use crate::subgraphs::Subgraph;
use crate::temporal::{TemporalIndex, TemporalSnapshot};
use crate::traits::SubgraphOperations;
use crate::types::{AttrName, AttrValue, EdgeId, NodeId};

use super::super::{AlgorithmParamValue, AlgorithmParams, Context, CostHint};

/// Conservative native execution capabilities used before a builder runs.
/// Custom declarations are trusted; this is not a callback effect sandbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicStepEffect {
    /// No certified atomic execution contract.
    Unsupported,
    /// Existing property-overlay calculations/attachments; reads base topology.
    Properties,
    /// Reads/attaches properties through a captured pending selection.
    PendingProperties,
    /// Produces selected immutable children, including pending property-only values.
    PendingSelections,
    /// Explicit source-bound property attachment; requires a persistent batch.
    StagedProperties,
    /// Reads immutable supplied/retained inputs, never working topology/properties.
    ImmutableInputs,
    /// Creates an independent read-only value from the local pending batch.
    StagedCapture,
    /// Stages topology in the local batch without mutating the owner.
    Topology,
}

/// Conservative composition for fixed child frames: topology stays outside them.
pub(crate) fn nested_effect(steps: &[Box<dyn Step>]) -> AtomicStepEffect {
    composed_effect(steps, false)
}

/// Root sequential loops may stage topology when every repeated read is pending-safe.
pub(crate) fn loop_effect(steps: &[Box<dyn Step>]) -> AtomicStepEffect {
    composed_effect(steps, true)
}

fn composed_effect(steps: &[Box<dyn Step>], topology: bool) -> AtomicStepEffect {
    let mut result = AtomicStepEffect::ImmutableInputs;
    for step in steps {
        match step.atomic_effect() {
            AtomicStepEffect::Unsupported => return AtomicStepEffect::Unsupported,
            AtomicStepEffect::Topology => {
                if !topology || result == AtomicStepEffect::Properties {
                    return AtomicStepEffect::Unsupported;
                }
                result = AtomicStepEffect::Topology;
            }
            AtomicStepEffect::Properties => {
                if matches!(
                    result,
                    AtomicStepEffect::StagedProperties | AtomicStepEffect::Topology
                ) {
                    return AtomicStepEffect::Unsupported;
                }
                result = AtomicStepEffect::Properties;
            }
            AtomicStepEffect::StagedCapture | AtomicStepEffect::StagedProperties => {
                if result == AtomicStepEffect::Properties {
                    return AtomicStepEffect::Unsupported;
                }
                if result != AtomicStepEffect::Topology {
                    result = AtomicStepEffect::StagedProperties;
                }
            }
            AtomicStepEffect::PendingSelections => {
                if matches!(
                    result,
                    AtomicStepEffect::ImmutableInputs | AtomicStepEffect::PendingProperties
                ) {
                    result = AtomicStepEffect::PendingSelections;
                }
            }
            AtomicStepEffect::PendingProperties => {
                if result == AtomicStepEffect::ImmutableInputs {
                    result = AtomicStepEffect::PendingProperties;
                }
            }
            AtomicStepEffect::ImmutableInputs => {}
        }
    }
    result
}

/// One fixed selected execution frame. All levels of the step interpreter use
/// the same pending-read refresh boundary rather than holding stale loop pins.
pub(crate) struct StepExecutor<'a> {
    source: ExecutionSource<'a>,
    history: Option<&'a crate::api::graph::snapshot::RetainedTemporalRead>,
    fixed: bool,
}
enum ExecutionSource<'a> {
    Memory {
        base: &'a Subgraph,
        pending: Option<(u64, Subgraph)>,
    },
    Detached {
        allocation: (usize, usize),
        base: &'a crate::GraphView,
        frame: Option<&'a crate::GraphView>,
        pending: Option<(u64, crate::GraphView)>,
    },
}
impl<'a> StepExecutor<'a> {
    pub(crate) fn new(base: &'a Subgraph) -> Self {
        Self::for_frame(base, false)
    }
    pub(crate) fn for_frame(base: &'a Subgraph, fixed: bool) -> Self {
        Self {
            history: None,
            source: ExecutionSource::Memory {
                base,
                pending: None,
            },
            fixed,
        }
    }
    pub(crate) fn detached(allocation: (usize, usize), base: &'a crate::GraphView) -> Self {
        Self {
            history: None,
            source: ExecutionSource::Detached {
                allocation,
                base,
                frame: None,
                pending: None,
            },
            fixed: false,
        }
    }
    pub(crate) fn detached_fixed(
        allocation: (usize, usize),
        base: &'a crate::GraphView,
        frame: &'a crate::GraphView,
    ) -> Self {
        Self {
            history: None,
            source: ExecutionSource::Detached {
                allocation,
                base,
                frame: Some(frame),
                pending: None,
            },
            fixed: true,
        }
    }
    pub(crate) fn with_history(
        mut self,
        history: Option<&'a crate::api::graph::snapshot::RetainedTemporalRead>,
    ) -> Self {
        self.history = history;
        self
    }
    pub(crate) fn apply(
        &mut self,
        ctx: &mut Context,
        variables: &mut StepVariables,
        step: &dyn Step,
    ) -> Result<()> {
        self.apply_inner(
            ctx,
            variables,
            step.id(),
            step.atomic_effect(),
            step.read_kernel(),
            Some(step),
        )
    }

    pub(crate) fn apply_prepared(
        &mut self,
        ctx: &mut Context,
        variables: &mut StepVariables,
        step: &CheckedReadStep<'_>,
    ) -> Result<()> {
        self.apply_inner(
            ctx,
            variables,
            step.id,
            step.effect,
            Some(step.kernel.as_read()),
            None,
        )
    }

    fn apply_inner(
        &mut self,
        ctx: &mut Context,
        variables: &mut StepVariables,
        id: &str,
        effect: AtomicStepEffect,
        kernel: Option<&dyn super::read_scope::ReadStep>,
        legacy: Option<&dyn Step>,
    ) -> Result<()> {
        if ctx.is_cancelled() {
            return Err(anyhow!("step execution cancelled"));
        }
        if let Some(batch) = ctx.property_batch.as_ref() {
            if effect == AtomicStepEffect::Unsupported
                || (batch.has_topology() && effect == AtomicStepEffect::Properties)
            {
                return Err(anyhow!(
                    "Step '{}' does not support the current atomic scope",
                    id
                ));
            }
        }
        if self.fixed && effect == AtomicStepEffect::Topology {
            return Err(anyhow!(
                "Topology mutation is not supported in a fixed child execution frame"
            ));
        }
        let pending_read = matches!(
            effect,
            AtomicStepEffect::PendingProperties
                | AtomicStepEffect::PendingSelections
                | AtomicStepEffect::StagedProperties
        );
        match &mut self.source {
            ExecutionSource::Memory { base, pending } => {
                let base = *base;
                let source = if pending_read {
                    if let Some(batch) = ctx.property_batch.as_mut().filter(|batch| {
                        batch.has_topology()
                            || effect == AtomicStepEffect::PendingSelections
                            || base.frozen_view().is_some()
                    }) {
                        if batch.capture_is_current(base) {
                            base
                        } else {
                            let revision = batch.read_revision();
                            if pending.as_ref().is_none_or(|(old, _)| *old != revision) {
                                let view = batch.capture_scoped(base, self.fixed)?;
                                *pending = Some((
                                    revision,
                                    Subgraph::from_frozen_view(
                                        base.graph(),
                                        view,
                                        "pending execution".into(),
                                    ),
                                ));
                            }
                            &pending
                                .as_ref()
                                .ok_or_else(|| {
                                    anyhow!("pending execution scope was not installed")
                                })?
                                .1
                        }
                    } else {
                        base
                    }
                } else {
                    base
                };
                let mut scope = StepScope::for_frame(source, variables, self.fixed);
                if let Some(kernel) = kernel {
                    kernel.apply_read(ctx, &mut scope.read_scope())?;
                } else {
                    legacy
                        .ok_or_else(|| anyhow!("missing legacy step adapter"))?
                        .apply(ctx, &mut scope)?;
                }
            }
            ExecutionSource::Detached {
                allocation,
                base,
                frame,
                pending,
            } => {
                let kernel =
                    kernel.ok_or_else(|| anyhow!("Step '{}' has no detached native kernel", id))?;
                // Topology staging and explicit captures use the accepted base
                // themselves. Refresh only pending readers, as in memory execution.
                let selected = frame.unwrap_or(base);
                let current = if !pending_read {
                    selected
                } else {
                    let batch = ctx
                        .property_batch
                        .as_mut()
                        .ok_or_else(|| anyhow!("missing atomic execution scope"))?;
                    let revision = batch.read_revision();
                    if pending.as_ref().is_none_or(|(old, _)| *old != revision) {
                        *pending = Some((
                            revision,
                            batch.capture_membership(
                                base,
                                selected.nodes(),
                                selected.edges(),
                                frame.is_some(),
                            )?,
                        ));
                    }
                    &pending
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending read capture"))?
                        .1
                };
                kernel.apply_read(
                    ctx,
                    &mut super::read_scope::ReadStepScope::detached(
                        *allocation,
                        base,
                        current,
                        *frame,
                        variables,
                    )
                    .with_history(self.history),
                )?;
            }
        }
        if ctx.is_cancelled() {
            return Err(anyhow!("step execution cancelled"));
        }
        Ok(())
    }
}

/// Only sealed kernels and already-read metadata cross workers. Preparation may
/// own a composition of borrowed native kernels without borrowing its own fields.
/// No user-supplied Step/Algorithm method is called by the detached executor.
pub(crate) struct CheckedReadStep<'a> {
    pub(crate) id: &'static str,
    effect: AtomicStepEffect,
    kernel: ReadKernel<'a>,
}
enum ReadKernel<'a> {
    Borrowed(&'a dyn super::read_scope::ReadStep),
    Prepared(Box<dyn super::read_scope::ReadStep + 'a>),
}
impl ReadKernel<'_> {
    fn as_read(&self) -> &dyn super::read_scope::ReadStep {
        match self {
            Self::Borrowed(kernel) => *kernel,
            Self::Prepared(kernel) => kernel.as_ref(),
        }
    }
}
impl<'a> CheckedReadStep<'a> {
    pub(crate) fn needs_retained_history(&self) -> bool {
        self.kernel.as_read().needs_retained_history()
    }
    pub(crate) fn native(
        id: &'static str,
        effect: AtomicStepEffect,
        kernel: &'a dyn super::read_scope::ReadStep,
    ) -> Self {
        Self {
            id,
            effect,
            kernel: ReadKernel::Borrowed(kernel),
        }
    }
    pub(crate) fn try_new(step: &'a dyn Step) -> Result<Option<Self>> {
        let id = step.id();
        let effect = step.atomic_effect();
        if effect == AtomicStepEffect::Unsupported {
            return Ok(None);
        }
        let kernel = if let Some(kernel) = step.read_kernel() {
            ReadKernel::Borrowed(kernel)
        } else if let Some(kernel) = step.prepare_read_kernel()? {
            ReadKernel::Prepared(kernel)
        } else {
            return Ok(None);
        };
        Ok(Some(Self { id, effect, kernel }))
    }
    pub(crate) fn new(step: &'a dyn Step) -> Result<Self> {
        Self::try_new(step)?
            .ok_or_else(|| anyhow!("Step '{}' has no detached native kernel", step.id()))
    }
}

/// Ordered checked adjacency for selected directional step reads.
pub(crate) struct SelectedCsr {
    pub nodes: Arc<[NodeId]>,
    pub positions: rustc_hash::FxHashMap<NodeId, usize>,
    pub csr: crate::state::topology::Csr,
}

/// Trait implemented by all step primitives.
pub trait Step: Send + Sync {
    /// A sealed native invocation that cannot obtain a writable graph owner.
    /// Atomic effect declarations alone do not grant detached execution.
    #[doc(hidden)]
    fn read_kernel(&self) -> Option<&dyn super::read_scope::ReadStep> {
        None
    }

    /// Prepare a sealed composition on the owner before detached execution.
    /// Native leaves keep their borrowed kernel path; containers capture child
    /// kernels and metadata here, never through registry callbacks on a worker.
    #[doc(hidden)]
    fn prepare_read_kernel(&self) -> Result<Option<Box<dyn super::read_scope::ReadStep + '_>>> {
        Ok(None)
    }

    /// Effect classification for local atomic execution. Existing property
    /// certification remains conservative for extensions and nested executors.
    fn atomic_effect(&self) -> AtomicStepEffect {
        if self.supports_atomic_properties() {
            AtomicStepEffect::Properties
        } else {
            AtomicStepEffect::Unsupported
        }
    }

    /// Whether graph reads/writes follow the property-only atomic scope contract.
    /// Custom/unsupported steps reject before an atomic run executes any step.
    fn supports_atomic_properties(&self) -> bool {
        false
    }

    fn id(&self) -> &'static str;
    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: String::new(),
            cost_hint: CostHint::Unknown,
        }
    }

    fn apply(&self, ctx: &mut Context, scope: &mut StepScope<'_>) -> Result<()>;
}

/// Metadata available for discovery and validation.
#[derive(Clone, Debug)]
pub struct StepMetadata {
    pub id: String,
    pub description: String,
    pub cost_hint: CostHint,
}

/// Serializable specification for step instantiation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepSpec {
    pub id: String,
    #[serde(default)]
    pub params: AlgorithmParams,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
}

/// Runtime value representation for variables inside a step pipeline.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum StepValue {
    /// Immutable graph selection retaining its exact captured source.
    GraphView(crate::GraphView),
    /// Immutable intermediate table; transformations create another owned table.
    Table(Arc<crate::storage::table::BaseTable>),
    /// Mapping from node id → value.
    NodeMap(HashMap<NodeId, AlgorithmParamValue>),
    /// Columnar node storage maintaining deterministic order.
    NodeColumn(NodeColumn),
    /// Mapping from edge id → value.
    EdgeMap(HashMap<EdgeId, AlgorithmParamValue>),
    /// Collection of subgraphs (sampling output).
    SubgraphArray(Vec<Subgraph>),
    /// Immutable graph selections without a writable owner (portable sampling output).
    GraphViewArray(Vec<crate::GraphView>),
    /// Scalar helper value.
    Scalar(AlgorithmParamValue),
    /// Immutable temporal snapshot cached for reuse.
    Snapshot(TemporalSnapshot),
    /// Shared temporal index handle for cross-step reuse.
    #[allow(clippy::large_enum_variant)]
    TemporalIndex(Arc<TemporalIndex>),
}

#[derive(Clone, Debug)]
pub struct NodeColumn {
    nodes: Vec<NodeId>,
    values: Vec<AlgorithmParamValue>,
    index: HashMap<NodeId, usize>,
}

impl NodeColumn {
    pub fn new(nodes: Vec<NodeId>, values: Vec<AlgorithmParamValue>) -> Self {
        assert_eq!(nodes.len(), values.len());
        let mut index = HashMap::with_capacity(nodes.len());
        for (idx, node) in nodes.iter().copied().enumerate() {
            index.insert(node, idx);
        }
        Self {
            nodes,
            values,
            index,
        }
    }

    pub fn get(&self, node: NodeId) -> Option<&AlgorithmParamValue> {
        self.index.get(&node).and_then(|&idx| self.values.get(idx))
    }

    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &AlgorithmParamValue)> {
        self.nodes.iter().copied().zip(self.values.iter())
    }

    pub fn values_mut(&mut self) -> &mut [AlgorithmParamValue] {
        &mut self.values
    }

    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }

    pub fn into_pairs(self) -> Vec<(NodeId, AlgorithmParamValue)> {
        self.nodes
            .into_iter()
            .zip(self.values.into_iter())
            .collect()
    }
}

impl StepValue {
    pub(crate) fn expect_node_map(
        &self,
        name: &str,
    ) -> Result<&HashMap<NodeId, AlgorithmParamValue>> {
        match self {
            StepValue::NodeMap(map) => Ok(map),
            _ => Err(anyhow!("variable '{name}' is not a node map")),
        }
    }

    pub(crate) fn expect_edge_map(
        &self,
        name: &str,
    ) -> Result<&HashMap<EdgeId, AlgorithmParamValue>> {
        match self {
            StepValue::EdgeMap(map) => Ok(map),
            _ => Err(anyhow!("variable '{name}' is not an edge map")),
        }
    }

    pub(crate) fn expect_scalar(&self, name: &str) -> Result<&AlgorithmParamValue> {
        match self {
            StepValue::Scalar(value) => Ok(value),
            _ => Err(anyhow!("variable '{name}' is not a scalar")),
        }
    }

    pub(crate) fn expect_subgraph_array(&self, name: &str) -> Result<&Vec<Subgraph>> {
        match self {
            StepValue::SubgraphArray(array) => Ok(array),
            _ => Err(anyhow!("variable '{name}' is not a subgraph array")),
        }
    }
}

/// Mutable bindings passed between steps. Values are shared immutably; mutable
/// map and column accessors detach on write, preserving independent frame values.
#[derive(Clone, Debug)]
pub struct StepVariables {
    values: HashMap<String, Arc<StepValue>>,
    neighbor_cache: Option<NeighborCache>,
    instance_id: u64,
}

impl Default for StepVariables {
    fn default() -> Self {
        let instance_id = STEP_VARIABLES_COUNTER.fetch_add(1, Ordering::SeqCst);
        if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
            eprintln!("[StepVariables::{}] Created new instance", instance_id);
        }
        Self {
            values: HashMap::new(),
            neighbor_cache: None,
            instance_id,
        }
    }
}

impl Drop for StepVariables {
    fn drop(&mut self) {
        if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
            eprintln!(
                "[StepVariables::{}] Dropping (had {} variables, neighbor_cache={})",
                self.instance_id,
                self.values.len(),
                self.neighbor_cache.is_some()
            );
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct NeighborCache {
    index: HashMap<NodeId, usize>,
    adjacency: Vec<Vec<NodeId>>,
}

impl NeighborCache {
    fn new(nodes: Vec<NodeId>, adjacency: Vec<Vec<NodeId>>) -> Self {
        let mut index = HashMap::with_capacity(nodes.len());
        for (idx, node) in nodes.iter().copied().enumerate() {
            index.insert(node, idx);
        }
        Self { index, adjacency }
    }

    pub fn neighbors(&self, node: NodeId) -> Option<&[NodeId]> {
        self.index
            .get(&node)
            .and_then(|&idx| self.adjacency.get(idx).map(|v| v.as_slice()))
    }
}

impl StepVariables {
    /// Inspect a typed intermediate without guessing its representation.
    pub fn value(&self, name: &str) -> Option<&StepValue> {
        self.values.get(name).map(Arc::as_ref)
    }

    /// Internal immutable binding; mutation through public accessors detaches.
    pub(crate) fn shared_value(&self, name: &str) -> Option<Arc<StepValue>> {
        self.values.get(name).map(Arc::clone)
    }

    pub(crate) fn set_shared_value(&mut self, name: impl Into<String>, value: Arc<StepValue>) {
        self.values.insert(name.into(), value);
    }

    /// Install a completely prepared typed value. Replacing a name is explicit.
    pub fn set_value(&mut self, name: impl Into<String>, value: StepValue) {
        self.values.insert(name.into(), Arc::new(value));
    }

    /// Retrieve an immutable captured graph; wrong-type inputs fail explicitly.
    pub fn graph_view(&self, name: &str) -> Result<&crate::GraphView> {
        match self.value(name) {
            Some(StepValue::GraphView(view)) => Ok(view),
            Some(_) => Err(anyhow!("variable '{name}' is not a graph view")),
            None => Err(anyhow!("variable '{name}' not found")),
        }
    }

    /// Retrieve an immutable table intermediate, retaining its graph provenance.
    pub fn table(&self, name: &str) -> Result<&crate::storage::table::BaseTable> {
        match self.value(name) {
            Some(StepValue::Table(table)) => Ok(table),
            Some(_) => Err(anyhow!("variable '{name}' is not a table")),
            None => Err(anyhow!("variable '{name}' not found")),
        }
    }

    pub fn set_node_map(
        &mut self,
        name: impl Into<String>,
        map: HashMap<NodeId, AlgorithmParamValue>,
    ) {
        self.set_value(name, StepValue::NodeMap(map));
    }

    pub fn set_node_column(&mut self, name: impl Into<String>, column: NodeColumn) {
        self.set_value(name, StepValue::NodeColumn(column));
    }

    pub fn node_map(&self, name: &str) -> Result<&HashMap<NodeId, AlgorithmParamValue>> {
        self.value(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))
            .and_then(|value| value.expect_node_map(name))
    }

    pub fn set_subgraph_array(&mut self, name: impl Into<String>, array: Vec<Subgraph>) {
        self.set_value(name, StepValue::SubgraphArray(array));
    }

    pub fn subgraph_array(&self, name: &str) -> Result<&Vec<Subgraph>> {
        self.value(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))
            .and_then(|value| value.expect_subgraph_array(name))
    }

    pub fn node_column(&self, name: &str) -> Result<&NodeColumn> {
        match self.value(name) {
            Some(StepValue::NodeColumn(column)) => Ok(column),
            Some(_) => Err(anyhow!("variable '{name}' is not stored as a node column")),
            None => Err(anyhow!("variable '{name}' not found")),
        }
    }

    pub fn node_column_mut(&mut self, name: &str) -> Result<&mut NodeColumn> {
        let value = self
            .values
            .get_mut(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))?;
        if !matches!(value.as_ref(), StepValue::NodeColumn(_)) {
            return Err(anyhow!("variable '{name}' is not stored as a node column"));
        }
        match Arc::make_mut(value) {
            StepValue::NodeColumn(column) => Ok(column),
            _ => Err(anyhow!("variable '{name}' is not stored as a node column")),
        }
    }

    pub fn node_map_mut(
        &mut self,
        name: &str,
    ) -> Result<&mut HashMap<NodeId, AlgorithmParamValue>> {
        let value = self
            .values
            .get_mut(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))?;
        if !matches!(value.as_ref(), StepValue::NodeMap(_)) {
            return Err(anyhow!("variable '{name}' is not stored as a node map"));
        }
        match Arc::make_mut(value) {
            StepValue::NodeMap(map) => Ok(map),
            _ => Err(anyhow!("variable '{name}' is not stored as a node map")),
        }
    }

    pub fn set_scalar(&mut self, name: impl Into<String>, value: AlgorithmParamValue) {
        self.set_value(name, StepValue::Scalar(value));
    }

    pub fn set_edge_map(
        &mut self,
        name: impl Into<String>,
        map: HashMap<EdgeId, AlgorithmParamValue>,
    ) {
        self.set_value(name, StepValue::EdgeMap(map));
    }

    pub fn set_snapshot(&mut self, name: impl Into<String>, snapshot: TemporalSnapshot) {
        self.set_value(name, StepValue::Snapshot(snapshot));
    }

    pub fn snapshot(&self, name: &str) -> Result<&TemporalSnapshot> {
        self.value(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))
            .and_then(|value| match value {
                StepValue::Snapshot(snapshot) => Ok(snapshot),
                _ => Err(anyhow!("variable '{name}' is not a temporal snapshot")),
            })
    }

    pub fn set_temporal_index(&mut self, name: impl Into<String>, index: Arc<TemporalIndex>) {
        self.set_value(name, StepValue::TemporalIndex(index));
    }

    pub fn temporal_index(&self, name: &str) -> Result<Arc<TemporalIndex>> {
        self.value(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))
            .and_then(|value| match value {
                StepValue::TemporalIndex(index) => Ok(Arc::clone(index)),
                _ => Err(anyhow!("variable '{name}' is not a temporal index")),
            })
    }

    pub fn scalar(&self, name: &str) -> Result<&AlgorithmParamValue> {
        self.value(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))
            .and_then(|value| value.expect_scalar(name))
    }

    pub fn edge_map(&self, name: &str) -> Result<&HashMap<EdgeId, AlgorithmParamValue>> {
        self.value(name)
            .ok_or_else(|| anyhow!("variable '{name}' not found"))
            .and_then(|value| value.expect_edge_map(name))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.values.contains_key(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &StepValue)> {
        self.values
            .iter()
            .map(|(name, value)| (name, value.as_ref()))
    }

    pub fn count(&self) -> usize {
        self.values.len()
    }
}

/// Mutable scope passed between steps, providing access to the subgraph and variables.
#[derive(Debug)]
pub struct StepScope<'a> {
    subgraph: &'a Subgraph,
    variables: &'a mut StepVariables,
    fixed: bool,
}

impl<'a> StepScope<'a> {
    pub(crate) fn read_scope(&mut self) -> super::read_scope::ReadStepScope<'_> {
        super::read_scope::ReadStepScope::memory(self.subgraph, self.variables, self.fixed)
    }

    pub fn new(subgraph: &'a Subgraph, variables: &'a mut StepVariables) -> Self {
        Self {
            subgraph,
            variables,
            fixed: false,
        }
    }

    pub(crate) fn for_frame(
        subgraph: &'a Subgraph,
        variables: &'a mut StepVariables,
        fixed: bool,
    ) -> Self {
        Self {
            subgraph,
            variables,
            fixed,
        }
    }
    pub(crate) fn fixed_selection(&self) -> bool {
        self.fixed
    }

    pub fn subgraph(&self) -> &Subgraph {
        self.subgraph
    }

    /// Read through the shared staged node-property overlay.
    pub fn node_attribute(
        &self,
        ctx: &Context,
        id: NodeId,
        name: &AttrName,
    ) -> crate::GraphResult<Option<AttrValue>> {
        ctx.node_attribute(self.subgraph, id, name)
    }
    /// Read through the shared staged edge-property overlay.
    pub fn edge_attribute(
        &self,
        ctx: &Context,
        id: EdgeId,
        name: &AttrName,
    ) -> crate::GraphResult<Option<AttrValue>> {
        ctx.edge_attribute(self.subgraph, id, name)
    }
    /// Validate and stage/publish a node column, or return an owned output.
    pub fn attach_node_column(
        &self,
        ctx: &mut Context,
        name: AttrName,
        values: Vec<(NodeId, AttrValue)>,
    ) -> Result<()> {
        self.validate_attachment_targets(true, values.iter().map(|(id, _)| *id))?;
        ctx.attach_node_column(self.subgraph, name, values)
    }
    /// Attach node columns through the canonical Context property boundary.
    pub fn attach_node_attrs(
        &self,
        ctx: &mut Context,
        attrs: HashMap<AttrName, Vec<(NodeId, AttrValue)>>,
    ) -> Result<()> {
        self.validate_attachment_targets(true, attrs.values().flatten().map(|(id, _)| *id))?;
        ctx.attach_node_attrs(self.subgraph, attrs)
    }
    /// Attach edge columns through the canonical Context property boundary.
    pub fn attach_edge_attrs(
        &self,
        ctx: &mut Context,
        attrs: HashMap<AttrName, Vec<(EdgeId, AttrValue)>>,
    ) -> Result<()> {
        self.validate_attachment_targets(false, attrs.values().flatten().map(|(id, _)| *id))?;
        ctx.attach_edge_attrs(self.subgraph, attrs)
    }

    // Root execution keeps its established explicit owner-ID attachment contract.
    // Fixed children must constrain writes as well as reads, including live
    // property-overlay frames and transient owned outputs.
    fn validate_attachment_targets(
        &self,
        nodes: bool,
        targets: impl Iterator<Item = usize>,
    ) -> Result<()> {
        validate_attachment_targets(self.subgraph, self.fixed, nodes, targets)
    }

    pub fn variables(&self) -> &StepVariables {
        self.variables
    }

    pub fn variables_mut(&mut self) -> &mut StepVariables {
        self.variables
    }

    pub(crate) fn neighbor_cache(&mut self) -> Result<&NeighborCache> {
        if self.variables.neighbor_cache.is_none() {
            let nodes: Vec<NodeId> = self.subgraph.nodes().iter().copied().collect();
            if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
                eprintln!(
                    "[StepVariables::{}] Building neighbor_cache for {} nodes: {:?}",
                    self.variables.instance_id,
                    nodes.len(),
                    if nodes.len() <= 10 {
                        format!("{:?}", nodes)
                    } else {
                        format!("[{} nodes]", nodes.len())
                    }
                );
            }
            let mut adjacency = Vec::with_capacity(nodes.len());
            for &node in &nodes {
                let neighbors = self.subgraph.neighbors(node).map_err(|err| anyhow!(err))?;
                adjacency.push(neighbors);
            }
            self.variables.neighbor_cache = Some(NeighborCache::new(nodes, adjacency));
        } else if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
            eprintln!(
                "[StepVariables::{}] Reusing existing neighbor_cache",
                self.variables.instance_id
            );
        }
        Ok(self.variables.neighbor_cache.as_ref().unwrap())
    }

    pub fn input(&self, _name: &str) -> Result<StepInput<'_>> {
        Ok(StepInput {
            subgraph: self.subgraph,
            variables: self.variables,
        })
    }

    pub fn edge_input(&self, _name: &str) -> Result<StepEdgeInput<'_>> {
        Ok(StepEdgeInput {
            subgraph: self.subgraph,
            variables: self.variables,
        })
    }

    pub fn node_ids(&self) -> impl Iterator<Item = &NodeId> {
        self.subgraph.nodes().iter()
    }

    pub fn edge_ids(&self) -> impl Iterator<Item = &EdgeId> {
        self.subgraph.edges().iter()
    }
}

/// Helper providing access to node-level input data.
#[derive(Debug)]
pub struct StepInput<'a> {
    pub subgraph: &'a Subgraph,
    pub variables: &'a StepVariables,
}

/// Helper providing access to edge-level input data.
#[derive(Debug)]
pub struct StepEdgeInput<'a> {
    pub subgraph: &'a Subgraph,
    pub variables: &'a StepVariables,
}

/// Factory signature for steps.
pub type StepFactory = dyn Fn(&StepSpec) -> Result<Box<dyn Step>> + Send + Sync;

pub(crate) struct StepEntry {
    pub factory: Arc<StepFactory>,
    pub metadata: StepMetadata,
}

/// Global registry of step constructors.
#[derive(Default)]
pub struct StepRegistry {
    entries: RwLock<HashMap<String, StepEntry>>,
}

impl StepRegistry {
    pub fn register<F>(&self, id: &str, metadata: StepMetadata, factory: F) -> Result<()>
    where
        F: Fn(&StepSpec) -> Result<Box<dyn Step>> + Send + Sync + 'static,
    {
        let mut guard = self.entries.write().expect("step registry poisoned");
        if guard.contains_key(id) {
            return Err(anyhow!("step '{id}' already registered"));
        }
        guard.insert(
            id.to_string(),
            StepEntry {
                factory: Arc::new(factory),
                metadata,
            },
        );
        Ok(())
    }

    pub fn instantiate(&self, spec: &StepSpec) -> Result<Box<dyn Step>> {
        let guard = self.entries.read().expect("step registry poisoned");
        let entry = guard
            .get(&spec.id)
            .ok_or_else(|| anyhow!("step '{}' is not registered", spec.id))?;
        (entry.factory)(spec)
    }

    pub fn contains(&self, id: &str) -> bool {
        let guard = self.entries.read().expect("step registry poisoned");
        guard.contains_key(id)
    }

    pub fn metadata(&self, id: &str) -> Option<StepMetadata> {
        let guard = self.entries.read().expect("step registry poisoned");
        guard.get(id).map(|entry| entry.metadata.clone())
    }
}

static GLOBAL_STEP_REGISTRY: OnceLock<StepRegistry> = OnceLock::new();

pub fn global_step_registry() -> &'static StepRegistry {
    GLOBAL_STEP_REGISTRY.get_or_init(StepRegistry::default)
}

pub(crate) fn validate_attachment_targets(
    subgraph: &Subgraph,
    fixed: bool,
    nodes: bool,
    targets: impl Iterator<Item = usize>,
) -> Result<()> {
    if fixed {
        let selected = if nodes {
            subgraph.nodes()
        } else {
            subgraph.edges()
        };
        for id in targets {
            if !selected.contains(&id) {
                return Err(anyhow!(
                    "{} attachment target {id} is outside the fixed execution frame",
                    if nodes { "Node" } else { "Edge" }
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod fixed_frame_tests {
    use super::*;
    use crate::{algorithms::property_batch::PropertyBatch, Graph};

    #[test]
    fn fixed_frames_reject_whole_foreign_columns_in_every_attachment_mode() {
        for mode in 0..3 {
            for kind in 0..3 {
                let mut graph = Graph::new_publishing();
                graph.insert_nodes(3).unwrap();
                graph.add_edges(&[(0, 1), (0, 1)]).unwrap();
                let head = graph.current_state_id();
                let owner = graph.into_shared();
                let selected =
                    Subgraph::new(owner.clone(), [0, 1].into(), [0].into(), "child".into());
                let mut variables = StepVariables::default();
                let scope = StepScope::for_frame(&selected, &mut variables, true);
                let mut ctx = Context::new();
                ctx.set_persist_results(mode != 0);
                if mode == 2 {
                    ctx.property_batch = Some(PropertyBatch::for_selection(
                        owner.borrow().write_coordinate(),
                        &selected,
                    ));
                }
                let result = match kind {
                    0 => scope.attach_node_column(
                        &mut ctx,
                        "x".into(),
                        vec![(0, AttrValue::Int(1)), (2, AttrValue::Int(2))],
                    ),
                    1 => scope.attach_node_attrs(
                        &mut ctx,
                        HashMap::from([(
                            "x".into(),
                            vec![(0, AttrValue::Int(1)), (2, AttrValue::Int(2))],
                        )]),
                    ),
                    _ => scope.attach_edge_attrs(
                        &mut ctx,
                        HashMap::from([(
                            "x".into(),
                            vec![(0, AttrValue::Int(1)), (1, AttrValue::Int(2))],
                        )]),
                    ),
                };
                assert!(result
                    .unwrap_err()
                    .to_string()
                    .contains("outside the fixed execution frame"));
                assert!(ctx.take_outputs().is_empty());
                if let Some(batch) = &ctx.property_batch {
                    assert!(batch.get(kind != 2, 0, &"x".into()).is_none());
                }
                assert_eq!(owner.borrow().current_state_id(), head);
                assert_eq!(owner.borrow().get_node_attr(0, &"x".into()).unwrap(), None);
                assert_eq!(owner.borrow().get_edge_attr(0, &"x".into()).unwrap(), None);
            }
        }
    }
}

#[cfg(test)]
mod shared_variable_tests {
    use super::*;
    use crate::algorithms::AlgorithmParamValue as V;

    #[test]
    fn cloned_frames_share_values_and_mutable_accessors_preserve_independence() {
        let mut original = StepVariables::default();
        original.set_node_map("map", [(7, V::Int(11))].into());
        original.set_node_column("column", NodeColumn::new(vec![7], vec![V::Int(13)]));
        let mut cloned = original.clone();
        assert!(Arc::ptr_eq(
            &original.shared_value("map").unwrap(),
            &cloned.shared_value("map").unwrap()
        ));
        assert!(Arc::ptr_eq(
            &original.shared_value("column").unwrap(),
            &cloned.shared_value("column").unwrap()
        ));
        cloned.node_map_mut("map").unwrap().insert(7, V::Int(17));
        cloned.node_column_mut("column").unwrap().values_mut()[0] = V::Int(19);
        assert_eq!(original.node_map("map").unwrap()[&7], V::Int(11));
        assert_eq!(
            original.node_column("column").unwrap().get(7),
            Some(&V::Int(13))
        );
        assert_eq!(cloned.node_map("map").unwrap()[&7], V::Int(17));
        assert_eq!(
            cloned.node_column("column").unwrap().get(7),
            Some(&V::Int(19))
        );
        assert!(!Arc::ptr_eq(
            &original.shared_value("map").unwrap(),
            &cloned.shared_value("map").unwrap()
        ));
        drop(original);
        assert_eq!(cloned.iter().count(), 2);
        assert!(cloned.node_map_mut("column").is_err());
        assert!(cloned.node_column_mut("missing").is_err());
    }

    #[test]
    fn shared_aliases_detach_on_write_and_rebinding_does_not_change_prior_values() {
        let mut vars = StepVariables::default();
        vars.set_node_map("source", [(3, V::Int(5))].into());
        let retained = vars.shared_value("source").unwrap();
        vars.set_shared_value("alias", Arc::clone(&retained));
        assert!(vars.node_column_mut("source").is_err());
        assert!(Arc::ptr_eq(
            &retained,
            &vars.shared_value("source").unwrap()
        ));
        vars.node_map_mut("alias").unwrap().clear();
        assert_eq!(vars.node_map("source").unwrap()[&3], V::Int(5));
        vars.set_scalar("source", V::Int(9));
        assert_eq!(retained.expect_node_map("retained").unwrap()[&3], V::Int(5));
        assert_eq!(vars.scalar("source").unwrap(), &V::Int(9));
        assert!(vars.node_map("alias").unwrap().is_empty());
    }
}
