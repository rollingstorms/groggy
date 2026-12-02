//! Temporal algorithm steps for time-series graph analysis.
//!
//! This module provides reusable step primitives for temporal graph analytics:
//! - Computing differences between snapshots
//! - Aggregating values over time windows
//! - Filtering based on temporal properties
//! - Tracking entity lifecycles

use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{anyhow, Result};

use crate::algorithms::temporal::ChangeType;
use crate::algorithms::{AlgorithmParamValue, Context, CostHint};
use crate::temporal::{TemporalIndex, TemporalSnapshot};
use crate::types::{AttrName, AttrValue, NodeId, StateId};

use super::{
    aggregations::{numeric_value, Reduction},
    core::NodeColumn,
    Step, StepMetadata, StepScope,
};

use super::read_scope::{sealed, ReadStep, ReadStepScope};

const DEFAULT_TEMPORAL_INDEX_VAR: &str = "temporal_index";

/// Compute full-owner node membership and property-change masks between retained states.
///
/// Produces `<prefix>_nodes_added`, `_nodes_removed` and `_nodes_modified` node
/// maps with value 1. Modified means a property differs on a surviving node;
/// these are net snapshot differences, not all intervening historical events.
pub struct DiffNodesStep {
    /// Variable name containing the "before" snapshot (or use context ref)
    before_var: Option<String>,
    /// Variable name containing the "after" snapshot (or use context current)
    after_var: Option<String>,
    /// Prefix for output variables
    output_prefix: String,
}

impl DiffNodesStep {
    pub fn new(
        before_var: Option<String>,
        after_var: Option<String>,
        output_prefix: impl Into<String>,
    ) -> Self {
        Self {
            before_var,
            after_var,
            output_prefix: output_prefix.into(),
        }
    }
}

impl Step for DiffNodesStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        // Retained owner history is immutable during pending publication. These
        // reads never infer a creation state or timestamp for provisional IDs.
        super::core::AtomicStepEffect::ImmutableInputs
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.diff_nodes"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Compute node differences between two temporal snapshots".to_string(),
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
impl sealed::Sealed for DiffNodesStep {}
impl ReadStep for DiffNodesStep {
    fn needs_retained_history(&self) -> bool {
        true
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        if ctx.is_cancelled() {
            return Err(anyhow!("diff_nodes cancelled"));
        }

        let (before, after) = resolve_snapshot_pair(
            ctx,
            scope,
            self.before_var.as_ref(),
            self.after_var.as_ref(),
            "temporal.diff_nodes",
        )?;

        let delta = ctx.delta(&before, &after)?;

        let mut nodes_added = HashMap::new();
        for node in delta.nodes_added {
            check_cancelled(ctx)?;
            nodes_added.insert(node, AlgorithmParamValue::Int(1));
        }

        let mut nodes_removed = HashMap::new();
        for node in delta.nodes_removed {
            check_cancelled(ctx)?;
            nodes_removed.insert(node, AlgorithmParamValue::Int(1));
        }

        let mut nodes_modified = HashMap::new();
        for change in delta.node_attr_changes {
            check_cancelled(ctx)?;
            nodes_modified.insert(change.node_id, AlgorithmParamValue::Int(1));
        }
        check_cancelled(ctx)?;
        let prefix = &self.output_prefix;
        scope
            .variables_mut()
            .set_node_map(format!("{}_nodes_added", prefix), nodes_added);
        scope
            .variables_mut()
            .set_node_map(format!("{}_nodes_removed", prefix), nodes_removed);
        scope
            .variables_mut()
            .set_node_map(format!("{}_nodes_modified", prefix), nodes_modified);

        Ok(())
    }
}

/// Compute full-owner edge membership/property masks between retained states.
/// Outputs `<prefix>_edges_added`, `_edges_removed` and `_edges_modified`.
/// Endpoint revisions on surviving edges also appear in the modified mask.
pub struct DiffEdgesStep {
    before_var: Option<String>,
    after_var: Option<String>,
    output_prefix: String,
}

impl DiffEdgesStep {
    pub fn new(
        before_var: Option<String>,
        after_var: Option<String>,
        output_prefix: impl Into<String>,
    ) -> Self {
        Self {
            before_var,
            after_var,
            output_prefix: output_prefix.into(),
        }
    }
}

impl Step for DiffEdgesStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        // Retained owner history is immutable during pending publication. These
        // reads never infer a creation state or timestamp for provisional IDs.
        super::core::AtomicStepEffect::ImmutableInputs
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.diff_edges"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Compute edge differences between two temporal snapshots".to_string(),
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
impl sealed::Sealed for DiffEdgesStep {}
impl ReadStep for DiffEdgesStep {
    fn needs_retained_history(&self) -> bool {
        true
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        if ctx.is_cancelled() {
            return Err(anyhow!("diff_edges cancelled"));
        }

        let (before, after) = resolve_snapshot_pair(
            ctx,
            scope,
            self.before_var.as_ref(),
            self.after_var.as_ref(),
            "temporal.diff_edges",
        )?;

        let delta = ctx.delta(&before, &after)?;

        let mut edges_added = HashMap::new();
        for edge in delta.edges_added {
            check_cancelled(ctx)?;
            edges_added.insert(edge, AlgorithmParamValue::Int(1));
        }

        let mut edges_removed = HashMap::new();
        for edge in delta.edges_removed {
            check_cancelled(ctx)?;
            edges_removed.insert(edge, AlgorithmParamValue::Int(1));
        }

        let mut edges_modified = HashMap::new();
        for change in delta.edge_endpoint_changes {
            check_cancelled(ctx)?;
            edges_modified.insert(change.edge_id, AlgorithmParamValue::Int(1));
        }
        for change in delta.edge_attr_changes {
            check_cancelled(ctx)?;
            edges_modified.insert(change.edge_id, AlgorithmParamValue::Int(1));
        }
        check_cancelled(ctx)?;
        let prefix = &self.output_prefix;
        scope
            .variables_mut()
            .set_edge_map(format!("{}_edges_added", prefix), edges_added);
        scope
            .variables_mut()
            .set_edge_map(format!("{}_edges_removed", prefix), edges_removed);
        scope
            .variables_mut()
            .set_edge_map(format!("{}_edges_modified", prefix), edges_modified);

        Ok(())
    }
}

/// Aggregate node attribute values over a temporal window.
///
/// This step queries the temporal index to get historical attribute values
/// for nodes within a specified time window and applies an aggregation function.
///
/// **Aggregation functions:**
/// - "count": Count number of changes
/// - "first": First value in window
/// - "last": Last value in window
/// - "sum": Sum numeric values
/// - "avg": Average numeric values
/// - "min": Minimum value
/// - "max": Maximum value
pub struct WindowAggregateStep {
    /// Name of the node attribute to aggregate
    attr_name: String,
    /// Aggregation function to apply
    function: AggregateFunction,
    /// Output variable name
    output_var: String,
    /// Require temporal index in context (stored as scalar variable)
    index_var: String,
    window: Option<(StateId, StateId)>,
}

#[derive(Clone, Debug)]
pub enum AggregateFunction {
    Count,
    First,
    Last,
    Sum,
    Avg,
    Min,
    Max,
}

impl AggregateFunction {
    /// Parse aggregation function from string name.
    /// This is intentionally not implementing FromStr trait to avoid confusion
    /// with standard library trait and keep it as an explicit construction method.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "count" => Ok(Self::Count),
            "first" => Ok(Self::First),
            "last" => Ok(Self::Last),
            "sum" => Ok(Self::Sum),
            "avg" | "average" => Ok(Self::Avg),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            _ => Err(anyhow!("Unknown aggregation function: {}", s)),
        }
    }

    fn apply(&self, values: &[(StateId, AlgorithmParamValue)]) -> Result<AlgorithmParamValue> {
        match self {
            Self::Count => Ok(AlgorithmParamValue::Int(
                i64::try_from(values.len()).map_err(|_| anyhow!("temporal count overflow"))?,
            )),
            Self::First => Ok(values
                .first()
                .map(|(_, value)| value.clone())
                .unwrap_or(AlgorithmParamValue::None)),
            Self::Last => Ok(values
                .last()
                .map(|(_, value)| value.clone())
                .unwrap_or(AlgorithmParamValue::None)),
            _ => {
                let numeric = values
                    .iter()
                    .map(|(_, value)| numeric_value(value))
                    .collect::<Result<Vec<_>>>()?;
                let reduction = match self {
                    Self::Sum => Reduction::Sum,
                    Self::Avg => Reduction::Mean,
                    Self::Min => Reduction::Min,
                    Self::Max => Reduction::Max,
                    _ => return Err(anyhow!("invalid temporal reduction")),
                };
                reduction.apply_values(&numeric)
            }
        }
    }

    fn apply_history(
        &self,
        history: &[(StateId, Option<AttrValue>)],
        ctx: &Context,
    ) -> Result<AlgorithmParamValue> {
        if matches!(self, Self::Count) {
            return Ok(AlgorithmParamValue::Int(
                i64::try_from(history.len()).map_err(|_| anyhow!("temporal count overflow"))?,
            ));
        }
        let selected = match self {
            Self::First => history.first().map(std::slice::from_ref).unwrap_or(&[]),
            Self::Last => history.last().map(std::slice::from_ref).unwrap_or(&[]),
            _ => history,
        };
        let mut values = Vec::with_capacity(selected.len());
        for (state, value) in selected {
            check_cancelled(ctx)?;
            values.push((
                *state,
                match value {
                    Some(value) => {
                        AlgorithmParamValue::from_attr_value(value.clone()).ok_or_else(|| {
                            anyhow!("temporal aggregate cannot represent this property value")
                        })?
                    }
                    None => AlgorithmParamValue::None,
                },
            ));
        }
        self.apply(&values)
    }
}

impl WindowAggregateStep {
    pub fn new(
        attr_name: impl Into<String>,
        function: AggregateFunction,
        output_var: impl Into<String>,
        index_var: impl Into<String>,
    ) -> Self {
        Self {
            attr_name: attr_name.into(),
            function,
            output_var: output_var.into(),
            index_var: index_var.into(),
            window: None,
        }
    }

    /// Use explicit inclusive retained-state bounds instead of the Context window.
    pub fn with_window(mut self, start: StateId, end: StateId) -> Self {
        self.window = Some((start, end));
        self
    }
}

impl Step for WindowAggregateStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        // Membership follows the pending selected frame; values/lifecycle come
        // only from accepted retained lineage. Unknown provisional IDs reject.
        super::core::AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.window_aggregate"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Aggregate node attribute values over a temporal window".to_string(),
            cost_hint: CostHint::Quadratic, // Depends on window size
        }
    }

    fn read_kernel(&self) -> Option<&dyn ReadStep> {
        Some(self)
    }
    fn apply(&self, ctx: &mut Context, scope: &mut StepScope<'_>) -> Result<()> {
        self.apply_read(ctx, &mut scope.read_scope())
    }
}
impl sealed::Sealed for WindowAggregateStep {}
impl ReadStep for WindowAggregateStep {
    fn needs_retained_history(&self) -> bool {
        true
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        check_cancelled(ctx)?;
        let (start, end) = temporal_window(ctx, self.window)?;
        let index = ensure_temporal_index(ctx, scope, &self.index_var)?;
        index.validate_range(start, end)?;
        let nodes = temporal_nodes(ctx, scope, &index)?;
        let attr_name = AttrName::from(self.attr_name.clone());
        let mut result = HashMap::with_capacity(nodes.len());
        for node in nodes {
            check_cancelled(ctx)?;
            let history = index.node_attr_history_slice(node, &attr_name, start, end);
            result.insert(node, self.function.apply_history(history, ctx)?);
        }
        check_cancelled(ctx)?;
        scope
            .variables_mut()
            .set_node_map(self.output_var.clone(), result);

        Ok(())
    }
}

/// Filter nodes based on temporal properties.
///
/// This step filters the working set of nodes based on temporal criteria:
/// - Age (time since creation)
/// - Lifetime (creation to deletion span)
/// - Change frequency (number of modifications)
/// - Activity window (active during specific time range)
pub struct TemporalFilterStep {
    /// Predicate to apply
    predicate: TemporalPredicate,
    /// Output variable for filtered nodes (0 or 1)
    output_var: String,
}

#[derive(Clone, Debug)]
pub enum TemporalPredicate {
    /// Node was created after commit
    CreatedAfter(StateId),
    /// Node was created before commit
    CreatedBefore(StateId),
    /// Node existed at specific commit
    ExistedAt(StateId),
    /// Node was modified in commit range
    ModifiedInRange(StateId, StateId),
}

impl TemporalFilterStep {
    pub fn new(predicate: TemporalPredicate, output_var: impl Into<String>) -> Self {
        Self {
            predicate,
            output_var: output_var.into(),
        }
    }

    pub fn created_after(commit: StateId, output_var: impl Into<String>) -> Self {
        Self::new(TemporalPredicate::CreatedAfter(commit), output_var)
    }

    pub fn created_before(commit: StateId, output_var: impl Into<String>) -> Self {
        Self::new(TemporalPredicate::CreatedBefore(commit), output_var)
    }

    pub fn existed_at(commit: StateId, output_var: impl Into<String>) -> Self {
        Self::new(TemporalPredicate::ExistedAt(commit), output_var)
    }

    pub fn modified_in_range(start: StateId, end: StateId, output_var: impl Into<String>) -> Self {
        Self::new(TemporalPredicate::ModifiedInRange(start, end), output_var)
    }
}

impl Step for TemporalFilterStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        // Membership follows the pending selected frame; values/lifecycle come
        // only from accepted retained lineage. Unknown provisional IDs reject.
        super::core::AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.filter"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Filter nodes based on temporal properties".to_string(),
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
impl sealed::Sealed for TemporalFilterStep {}
impl ReadStep for TemporalFilterStep {
    fn needs_retained_history(&self) -> bool {
        true
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        check_cancelled(ctx)?;
        let index = ensure_temporal_index(ctx, scope, DEFAULT_TEMPORAL_INDEX_VAR)?;
        let changed = match self.predicate {
            TemporalPredicate::ModifiedInRange(start, end) => {
                index.validate_range(start, end)?;
                Some(changed_nodes(ctx, &index, start, end, None)?)
            }
            TemporalPredicate::CreatedAfter(state)
            | TemporalPredicate::CreatedBefore(state)
            | TemporalPredicate::ExistedAt(state) => {
                index.validate_state(state)?;
                None
            }
        };
        let nodes = temporal_nodes(ctx, scope, &index)?;
        let mut result = HashMap::with_capacity(nodes.len());
        for node in nodes {
            check_cancelled(ctx)?;
            let keep = match self.predicate {
                TemporalPredicate::CreatedAfter(state) => index
                    .node_creation_commit(node)
                    .is_some_and(|created| created > state),
                TemporalPredicate::CreatedBefore(state) => index
                    .node_creation_commit(node)
                    .is_some_and(|created| created < state),
                TemporalPredicate::ExistedAt(state) => index.node_exists_at(node, state),
                TemporalPredicate::ModifiedInRange(_, _) => {
                    changed.as_ref().is_some_and(|ids| ids.contains(&node))
                }
            };
            result.insert(node, bool_to_param(keep));
        }
        check_cancelled(ctx)?;
        scope
            .variables_mut()
            .set_node_map(self.output_var.clone(), result);

        Ok(())
    }
}

/// Mark nodes that changed within a time window.
///
/// This step uses the temporal index to identify nodes that were
/// created, deleted, or had attributes modified within a specified window.
pub struct MarkChangedNodesStep {
    /// Output variable name
    output_var: String,
    /// Optional: specific change type to filter for
    change_type: Option<String>,
    window: Option<(StateId, StateId)>,
}

impl MarkChangedNodesStep {
    pub fn new(output_var: impl Into<String>, change_type: Option<String>) -> Self {
        Self {
            output_var: output_var.into(),
            change_type,
            window: None,
        }
    }

    /// Use explicit inclusive retained-state bounds instead of the Context window.
    pub fn with_window(mut self, start: StateId, end: StateId) -> Self {
        self.window = Some((start, end));
        self
    }

    pub fn all_changes(output_var: impl Into<String>) -> Self {
        Self::new(output_var, None)
    }

    pub fn created_only(output_var: impl Into<String>) -> Self {
        Self::new(output_var, Some("created".to_string()))
    }

    pub fn modified_only(output_var: impl Into<String>) -> Self {
        Self::new(output_var, Some("modified".to_string()))
    }
}

impl Step for MarkChangedNodesStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        // Membership follows the pending selected frame; values/lifecycle come
        // only from accepted retained lineage. Unknown provisional IDs reject.
        super::core::AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.mark_changed_nodes"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Mark nodes that changed within a time window".to_string(),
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
impl sealed::Sealed for MarkChangedNodesStep {}
impl ReadStep for MarkChangedNodesStep {
    fn needs_retained_history(&self) -> bool {
        true
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        check_cancelled(ctx)?;
        let (start, end) = temporal_window(ctx, self.window)?;
        let desired = match self.change_type.as_deref() {
            None | Some("any") => None,
            Some("created") => Some(ChangeType::Created),
            Some("deleted") => Some(ChangeType::Deleted),
            Some("modified") => Some(ChangeType::AttributeModified),
            Some(other) => return Err(anyhow!("unknown temporal change_type '{other}'")),
        };
        let index = ensure_temporal_index(ctx, scope, DEFAULT_TEMPORAL_INDEX_VAR)?;
        index.validate_range(start, end)?;
        let changed = changed_nodes(ctx, &index, start, end, desired)?;
        let mut result = HashMap::new();
        for node in temporal_nodes(ctx, scope, &index)? {
            check_cancelled(ctx)?;
            result.insert(node, bool_to_param(changed.contains(&node)));
        }
        check_cancelled(ctx)?;
        scope
            .variables_mut()
            .set_node_map(self.output_var.clone(), result);

        Ok(())
    }
}

/// Capture an owned immutable retained state, excluding in-flight property writes.
/// Timestamp references select retained acceptance time in epoch seconds, not
/// per-property effective time. The snapshot covers the owner graph.
pub struct SnapshotAtStep {
    /// Commit ID or timestamp to snapshot at
    reference: SnapshotReference,
    /// Output variable name
    output: String,
}

#[derive(Clone, Debug)]
pub enum SnapshotReference {
    Commit(StateId),
    Timestamp(u64),
}

impl SnapshotAtStep {
    pub fn new_at_commit(commit_id: StateId, output: impl Into<String>) -> Self {
        Self {
            reference: SnapshotReference::Commit(commit_id),
            output: output.into(),
        }
    }

    pub fn new_at_timestamp(timestamp: u64, output: impl Into<String>) -> Self {
        Self {
            reference: SnapshotReference::Timestamp(timestamp),
            output: output.into(),
        }
    }
}

impl Step for SnapshotAtStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        // Retained owner history is immutable during pending publication. These
        // reads never infer a creation state or timestamp for provisional IDs.
        super::core::AtomicStepEffect::ImmutableInputs
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.snapshot_at"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: "Create temporal snapshot at commit or timestamp".to_string(),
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
impl sealed::Sealed for SnapshotAtStep {}
impl ReadStep for SnapshotAtStep {
    fn needs_retained_history(&self) -> bool {
        true
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        if ctx.is_cancelled() {
            return Err(anyhow!("snapshot_at cancelled"));
        }

        let snapshot = match &self.reference {
            SnapshotReference::Commit(id) => snapshot_at_commit(scope, *id)?,
            SnapshotReference::Timestamp(ts) => snapshot_at_timestamp(scope, *ts)?,
        };

        check_cancelled(ctx)?;
        scope
            .variables_mut()
            .set_snapshot(self.output.clone(), snapshot);

        Ok(())
    }
}

/// Mark selected nodes existing in any state of an inclusive retained-state window.
pub struct TemporalWindowStep {
    start: u64,
    end: u64,
    output: String,
}

impl TemporalWindowStep {
    pub fn new(start: u64, end: u64, output: impl Into<String>) -> Self {
        Self {
            start,
            end,
            output: output.into(),
        }
    }
}

impl Step for TemporalWindowStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        // Membership follows the pending selected frame; values/lifecycle come
        // only from accepted retained lineage. Unknown provisional IDs reject.
        super::core::AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.window"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: format!("Filter to temporal window [{}, {}]", self.start, self.end),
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
impl sealed::Sealed for TemporalWindowStep {}
impl ReadStep for TemporalWindowStep {
    fn needs_retained_history(&self) -> bool {
        true
    }
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        check_cancelled(ctx)?;
        let index = ensure_temporal_index(ctx, scope, DEFAULT_TEMPORAL_INDEX_VAR)?;
        index.validate_range(self.start, self.end)?;
        let mut result = HashMap::new();
        for node in temporal_nodes(ctx, scope, &index)? {
            check_cancelled(ctx)?;
            result.insert(
                node,
                bool_to_param(index.node_existed_in_window(node, self.start, self.end)),
            );
        }
        check_cancelled(ctx)?;
        scope
            .variables_mut()
            .set_node_map(self.output.clone(), result);

        Ok(())
    }
}

/// Apply time-based decay to attribute values.
///
/// Uses exponential decay: value * exp(-λ * t) where λ = ln(2) / half_life
pub struct DecayStep {
    attr: String,
    half_life: f64,
    output: String,
    /// Time since reference (defaults to 0, can be overridden)
    time_delta: f64,
}

impl DecayStep {
    pub fn new(attr: impl Into<String>, half_life: f64, output: impl Into<String>) -> Self {
        Self {
            attr: attr.into(),
            half_life,
            output: output.into(),
            time_delta: 0.0,
        }
    }

    pub fn with_time_delta(mut self, time_delta: f64) -> Self {
        self.time_delta = time_delta;
        self
    }
}

impl Step for DecayStep {
    fn atomic_effect(&self) -> super::core::AtomicStepEffect {
        super::core::AtomicStepEffect::PendingProperties
    }

    fn supports_atomic_properties(&self) -> bool {
        true
    }

    fn id(&self) -> &'static str {
        "temporal.decay"
    }

    fn metadata(&self) -> StepMetadata {
        StepMetadata {
            id: self.id().to_string(),
            description: format!("Apply exponential decay with half-life {}", self.half_life),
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
impl sealed::Sealed for DecayStep {}
impl ReadStep for DecayStep {
    fn apply_read(&self, ctx: &mut Context, scope: &mut ReadStepScope<'_>) -> Result<()> {
        check_cancelled(ctx)?;
        validate_decay_controls(self.half_life, self.time_delta)?;
        scope.validate_selected_read()?;
        // Divide before multiplying: LN_2 / a subnormal half-life can overflow,
        // producing NaN for zero elapsed time. A nonnegative ratio may overflow
        // to infinity legitimately, in which case exp(-infinity) is zero.
        let factor = (-std::f64::consts::LN_2 * (self.time_delta / self.half_life)).exp();
        let variables = scope.variables();
        if let Ok(column) = variables.node_column(&self.attr) {
            let mut ids = Vec::new();
            let mut values = Vec::new();
            let mut seen = HashSet::new();
            for (node, value) in column.iter() {
                check_cancelled(ctx)?;
                validate_decay_entity(scope, node, false)?;
                if !seen.insert(node) {
                    return Err(anyhow!("temporal.decay duplicate node ID {node}"));
                }
                ids.push(node);
                values.push(decay_value(value, factor)?);
            }
            check_cancelled(ctx)?;
            scope
                .variables_mut()
                .set_node_column(self.output.clone(), NodeColumn::new(ids, values));
        } else {
            let (source, edges) = if let Ok(map) = variables.node_map(&self.attr) {
                (map, false)
            } else if let Ok(map) = variables.edge_map(&self.attr) {
                (map, true)
            } else {
                return Err(anyhow!(
                    "variable '{}' must be a node map, node column, or edge map",
                    self.attr
                ));
            };
            let mut result = HashMap::with_capacity(source.len());
            for (&entity, value) in source {
                check_cancelled(ctx)?;
                validate_decay_entity(scope, entity, edges)?;
                result.insert(entity, decay_value(value, factor)?);
            }
            check_cancelled(ctx)?;
            if edges {
                scope
                    .variables_mut()
                    .set_edge_map(self.output.clone(), result);
            } else {
                scope
                    .variables_mut()
                    .set_node_map(self.output.clone(), result);
            }
        }
        Ok(())
    }
}

pub(super) fn validate_decay_controls(half_life: f64, time_delta: f64) -> Result<()> {
    if !half_life.is_finite() || half_life <= 0.0 {
        return Err(anyhow!("half_life must be finite and positive"));
    }
    if !time_delta.is_finite() || time_delta < 0.0 {
        return Err(anyhow!("time_delta must be finite and non-negative"));
    }
    Ok(())
}

fn check_cancelled(ctx: &Context) -> Result<()> {
    if ctx.is_cancelled() {
        return Err(anyhow!("temporal step cancelled"));
    }
    Ok(())
}

fn decay_value(value: &AlgorithmParamValue, factor: f64) -> Result<AlgorithmParamValue> {
    let number = match value {
        AlgorithmParamValue::Int(value) => *value as f64,
        AlgorithmParamValue::Float(value) if value.is_finite() => *value,
        _ => return Err(anyhow!("temporal.decay requires finite numeric values")),
    };
    let result = number * factor;
    if !result.is_finite() {
        return Err(anyhow!("temporal.decay produced a non-finite value"));
    }
    Ok(AlgorithmParamValue::Float(result))
}

fn validate_decay_entity(scope: &ReadStepScope<'_>, entity: usize, edges: bool) -> Result<()> {
    if edges {
        if !scope.has_edge(entity) {
            return Err(anyhow!(
                "temporal.decay edge {entity} is outside the active selection"
            ));
        }
        // Frozen membership/endpoints are validated at the common read boundary;
        // an explicit live source is validated before processing any map row.
        let (source, target) = scope.edge_endpoints(entity)?;
        if !scope.has_node(source) || !scope.has_node(target) {
            return Err(anyhow!(
                "temporal.decay edge {entity} endpoints are outside the active selection"
            ));
        }
    } else if !scope.has_node(entity) {
        return Err(anyhow!(
            "temporal.decay node {entity} is outside the active selection"
        ));
    }
    Ok(())
}

fn temporal_window(
    ctx: &Context,
    explicit: Option<(StateId, StateId)>,
) -> Result<(StateId, StateId)> {
    let (start, end) = explicit
        .or_else(|| ctx.temporal_scope().and_then(|scope| scope.window))
        .ok_or_else(|| {
            anyhow!("temporal step requires an explicit window or Context scope window")
        })?;
    if start > end {
        return Err(anyhow!("temporal range start exceeds end"));
    }
    Ok((start, end))
}

fn temporal_nodes(
    ctx: &Context,
    scope: &ReadStepScope<'_>,
    index: &TemporalIndex,
) -> Result<Vec<NodeId>> {
    let nodes = scope.ordered_nodes().to_vec();
    scope.validate_temporal_nodes(ctx, &nodes, index)?;
    Ok(nodes)
}

fn changed_nodes(
    ctx: &Context,
    index: &TemporalIndex,
    start: StateId,
    end: StateId,
    desired: Option<ChangeType>,
) -> Result<HashSet<NodeId>> {
    let mut nodes = HashSet::new();
    for delta in index.changes_in_range(start, end) {
        check_cancelled(ctx)?;
        if desired.is_none() || desired == Some(ChangeType::Created) {
            for &id in &delta.nodes_added {
                check_cancelled(ctx)?;
                nodes.insert(id);
            }
        }
        if desired.is_none() || desired == Some(ChangeType::Deleted) {
            for &id in &delta.nodes_removed {
                check_cancelled(ctx)?;
                nodes.insert(id);
            }
        }
        if desired.is_none() || desired == Some(ChangeType::AttributeModified) {
            for (id, _, _, _) in &delta.node_attr_changes {
                check_cancelled(ctx)?;
                nodes.insert(*id);
            }
        }
    }
    Ok(nodes)
}

fn ensure_temporal_index(
    ctx: &Context,
    scope: &ReadStepScope<'_>,
    name: &str,
) -> Result<Arc<TemporalIndex>> {
    check_cancelled(ctx)?;
    scope.temporal_index(ctx, name)
}

fn snapshot_at_commit(scope: &ReadStepScope<'_>, commit_id: StateId) -> Result<TemporalSnapshot> {
    scope
        .temporal_snapshot(commit_id)
        .map_err(|err| anyhow!("failed to build snapshot at commit {commit_id}: {err}"))
}

fn snapshot_at_timestamp(scope: &ReadStepScope<'_>, timestamp: u64) -> Result<TemporalSnapshot> {
    scope
        .temporal_snapshot_at_timestamp(timestamp)
        .map_err(|err| anyhow!("failed to build snapshot at timestamp {timestamp}: {err}"))
}

fn resolve_snapshot_pair(
    ctx: &Context,
    scope: &ReadStepScope<'_>,
    before_var: Option<&String>,
    after_var: Option<&String>,
    step_id: &str,
) -> Result<(TemporalSnapshot, TemporalSnapshot)> {
    let before_snapshot = if let Some(name) = before_var {
        scope.variables().snapshot(name)?.clone()
    } else {
        let temporal_scope = ctx.temporal_scope().ok_or_else(|| {
            anyhow!("{step_id} requires a temporal scope or explicit 'before' snapshot variable")
        })?;
        if let Some(snapshot) = &temporal_scope.reference_snapshot {
            snapshot.clone()
        } else if let Some((start, _)) = temporal_scope.window {
            snapshot_at_commit(scope, start)?
        } else {
            return Err(anyhow!(
                "{step_id} requires a reference snapshot via context or 'before' parameter"
            ));
        }
    };

    let after_snapshot = if let Some(name) = after_var {
        scope.variables().snapshot(name)?.clone()
    } else {
        let temporal_scope = ctx.temporal_scope().ok_or_else(|| {
            anyhow!("{step_id} requires a temporal scope or explicit 'after' snapshot variable")
        })?;
        snapshot_at_commit(scope, temporal_scope.current_commit)?
    };

    if !scope.owns_temporal_snapshot(&before_snapshot)?
        || !scope.owns_temporal_snapshot(&after_snapshot)?
    {
        return Err(anyhow!(
            "{step_id} snapshots must belong to the invocation owner history"
        ));
    }
    Ok((before_snapshot, after_snapshot))
}

fn bool_to_param(value: bool) -> AlgorithmParamValue {
    AlgorithmParamValue::Int(if value { 1 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ownership::OwnerCell;
    use crate::{algorithms::steps::core::StepVariables, api::graph::Graph, subgraphs::Subgraph};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn fixture() -> Subgraph {
        let mut graph = Graph::new_manual();
        graph.add_nodes(3).unwrap();
        graph.add_edge(0, 1).unwrap();
        graph.add_edge(1, 2).unwrap();
        graph.commit("fixture".into(), "test".into()).unwrap();
        Subgraph::from_nodes(
            Arc::new(OwnerCell::new(graph)),
            [0, 1, 2].into_iter().collect(),
            "decay".into(),
        )
        .unwrap()
    }

    #[test]
    fn window_reducers_preserve_literal_text_null_and_checked_numeric_semantics() {
        let ctx = Context::new();
        let text = vec![
            (1, Some(AttrValue::Text("index_0".into()))),
            (2, Some(AttrValue::Null)),
        ];
        assert_eq!(
            AggregateFunction::First.apply_history(&text, &ctx).unwrap(),
            AlgorithmParamValue::Text("index_0".into())
        );
        assert_eq!(
            AggregateFunction::Last.apply_history(&text, &ctx).unwrap(),
            AlgorithmParamValue::None
        );
        assert_eq!(
            AggregateFunction::Count.apply_history(&text, &ctx).unwrap(),
            AlgorithmParamValue::Int(2)
        );
        assert!(AggregateFunction::Sum.apply_history(&text, &ctx).is_err());
        let absent = vec![(1, Some(AttrValue::Int(7))), (2, None)];
        assert_eq!(
            AggregateFunction::Count
                .apply_history(&absent, &ctx)
                .unwrap(),
            AlgorithmParamValue::Int(2)
        );
        assert_eq!(
            AggregateFunction::First
                .apply_history(&absent, &ctx)
                .unwrap(),
            AlgorithmParamValue::Int(7)
        );
        assert_eq!(
            AggregateFunction::Last
                .apply_history(&absent, &ctx)
                .unwrap(),
            AlgorithmParamValue::None
        );
        assert!(AggregateFunction::Sum.apply_history(&absent, &ctx).is_err());
        let wide = vec![
            (1, AlgorithmParamValue::Int(9_007_199_254_740_993)),
            (2, AlgorithmParamValue::Int(-9_007_199_254_740_992)),
        ];
        assert_eq!(
            AggregateFunction::Sum.apply(&wide).unwrap(),
            AlgorithmParamValue::Float(1.0)
        );
        let large = vec![
            (1, AlgorithmParamValue::Float(1e308)),
            (2, AlgorithmParamValue::Float(1e308)),
        ];
        assert!(AggregateFunction::Sum.apply(&large).is_err());
        assert_eq!(
            AggregateFunction::Avg.apply(&large).unwrap(),
            AlgorithmParamValue::Float(1e308)
        );
        for value in [
            AlgorithmParamValue::Bool(true),
            AlgorithmParamValue::None,
            AlgorithmParamValue::Float(f64::NAN),
            AlgorithmParamValue::Float(f64::INFINITY),
        ] {
            assert!(AggregateFunction::Sum.apply(&[(1, value)]).is_err());
        }
    }

    #[test]
    fn temporal_steps_reject_foreign_stale_or_wrong_typed_indexes_without_replacing_outputs() {
        let selected = fixture();
        let foreign = fixture();
        let head = selected.graph().borrow().current_state_id();
        let stale = selected.graph().borrow().build_temporal_index().unwrap();
        selected
            .graph()
            .borrow_mut()
            .set_node_attr(0, "x".into(), AttrValue::Int(2))
            .unwrap();
        let next = selected
            .graph()
            .borrow_mut()
            .commit("next".into(), "test".into())
            .unwrap();
        for index in [
            stale,
            foreign.graph().borrow().build_temporal_index().unwrap(),
        ] {
            let mut vars = StepVariables::default();
            vars.set_temporal_index("temporal_index", Arc::new(index));
            vars.set_scalar("old", AlgorithmParamValue::Int(77));
            let mut scope = StepScope::new(&selected, &mut vars);
            assert!(WindowAggregateStep::new(
                "x",
                AggregateFunction::Count,
                "old",
                "temporal_index"
            )
            .with_window(head, next)
            .apply(&mut Context::new(), &mut scope)
            .is_err());
            assert_eq!(
                scope.variables().scalar("old").unwrap(),
                &AlgorithmParamValue::Int(77)
            );
        }
        let mut vars = StepVariables::default();
        vars.set_scalar("temporal_index", AlgorithmParamValue::Int(5));
        let mut scope = StepScope::new(&selected, &mut vars);
        assert!(TemporalWindowStep::new(head, next, "result")
            .apply(&mut Context::new(), &mut scope)
            .is_err());
        assert_eq!(
            scope.variables().scalar("temporal_index").unwrap(),
            &AlgorithmParamValue::Int(5)
        );
    }

    #[test]
    fn exact_change_type_masks_do_not_treat_multiple_as_every_possible_type() {
        let selected = fixture();
        let start = selected.graph().borrow().current_state_id();
        selected.graph().borrow_mut().remove_node(2).unwrap();
        let end = selected
            .graph()
            .borrow_mut()
            .commit("delete".into(), "test".into())
            .unwrap();
        let mut vars = StepVariables::default();
        let mut scope = StepScope::new(&selected, &mut vars);
        let mut ctx = Context::with_temporal_scope(
            crate::algorithms::temporal::TemporalScope::with_window(end, start, end),
        );
        for (kind, expected) in [("created", 1), ("deleted", 1), ("modified", 1)] {
            MarkChangedNodesStep::new("result", Some(kind.into()))
                .apply(&mut ctx, &mut scope)
                .unwrap();
            assert_eq!(
                scope.variables().node_map("result").unwrap()[&2],
                AlgorithmParamValue::Int(expected)
            );
        }
        MarkChangedNodesStep::new("not_deleted", Some("deleted".into()))
            .with_window(start, start)
            .apply(&mut ctx, &mut scope)
            .unwrap();
        assert_eq!(
            scope.variables().node_map("not_deleted").unwrap()[&2],
            AlgorithmParamValue::Int(0)
        );
        let index = selected.graph().borrow().build_temporal_index().unwrap();
        assert_eq!(
            ctx.changed_entities(&index).unwrap().node_change_types[&2],
            ChangeType::Multiple
        );
        TemporalWindowStep::new(end, end, "window")
            .apply(&mut ctx, &mut scope)
            .unwrap();
        assert_eq!(
            scope.variables().node_map("window").unwrap()[&2],
            AlgorithmParamValue::Int(0)
        );
        assert!(!scope.variables().contains("temporal_index"));
    }

    #[test]
    fn temporal_window_failure_and_cancellation_preserve_existing_outputs() {
        let selected = fixture();
        let head = selected.graph().borrow().current_state_id();
        let steps: Vec<Box<dyn Step>> = vec![
            Box::new(
                WindowAggregateStep::new("x", AggregateFunction::Sum, "old", "temporal_index")
                    .with_window(0, head),
            ),
            Box::new(TemporalFilterStep::existed_at(head, "old")),
            Box::new(MarkChangedNodesStep::all_changes("old").with_window(0, head)),
            Box::new(TemporalWindowStep::new(0, head, "old")),
        ];
        for step in steps {
            let mut vars = StepVariables::default();
            vars.set_scalar("old", AlgorithmParamValue::Int(19));
            let mut scope = StepScope::new(&selected, &mut vars);
            assert!(step
                .apply(
                    &mut Context::with_cancel_token(Arc::new(AtomicBool::new(true))),
                    &mut scope
                )
                .is_err());
            assert_eq!(
                scope.variables().scalar("old").unwrap(),
                &AlgorithmParamValue::Int(19)
            );
            assert!(!scope.variables().contains("temporal_index"));
        }
    }

    #[test]
    fn diff_step_rejects_foreign_owner_and_preserves_all_prior_outputs() {
        let selected = fixture();
        let foreign = fixture();
        let foreign_state = foreign.graph().borrow().current_state_id();
        let snapshot = foreign
            .graph()
            .borrow()
            .snapshot_at_commit(foreign_state)
            .unwrap();
        let mut vars = StepVariables::default();
        vars.set_snapshot("before", snapshot.clone());
        vars.set_snapshot("after", snapshot);
        for name in [
            "diff_nodes_added",
            "diff_nodes_removed",
            "diff_nodes_modified",
        ] {
            vars.set_node_map(
                name,
                [(55, AlgorithmParamValue::Int(91))].into_iter().collect(),
            );
        }
        let mut scope = StepScope::new(&selected, &mut vars);
        assert!(
            DiffNodesStep::new(Some("before".into()), Some("after".into()), "diff")
                .apply(&mut Context::new(), &mut scope)
                .is_err()
        );
        for name in [
            "diff_nodes_added",
            "diff_nodes_removed",
            "diff_nodes_modified",
        ] {
            assert_eq!(
                scope.variables().node_map(name).unwrap()[&55],
                AlgorithmParamValue::Int(91)
            );
        }
    }

    #[test]
    fn diff_steps_keep_historical_removed_ids_and_ignore_live_selection_clipping() {
        let selected = fixture();
        let state = selected.graph().borrow().current_state_id();
        let before = selected.graph().borrow().snapshot_at_commit(state).unwrap();
        selected.graph().borrow_mut().remove_node(2).unwrap();
        let next = selected
            .graph()
            .borrow_mut()
            .commit("removed".into(), "test".into())
            .unwrap();
        let after = selected.graph().borrow().snapshot_at_commit(next).unwrap();
        let mut vars = StepVariables::default();
        vars.set_snapshot("before", before);
        vars.set_snapshot("after", after);
        let mut scope = StepScope::new(&selected, &mut vars);
        DiffNodesStep::new(Some("before".into()), Some("after".into()), "diff")
            .apply(&mut Context::new(), &mut scope)
            .unwrap();
        DiffEdgesStep::new(Some("before".into()), Some("after".into()), "diff")
            .apply(&mut Context::new(), &mut scope)
            .unwrap();
        assert_eq!(
            scope.variables().node_map("diff_nodes_removed").unwrap()[&2],
            AlgorithmParamValue::Int(1)
        );
        assert_eq!(
            scope.variables().edge_map("diff_edges_removed").unwrap()[&1],
            AlgorithmParamValue::Int(1)
        );
        assert!(scope
            .variables()
            .node_map("diff_nodes_modified")
            .unwrap()
            .is_empty());
        assert!(scope
            .variables()
            .edge_map("diff_edges_modified")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn decay_preserves_column_order_and_supports_in_place_output() {
        let selected = fixture();
        let mut vars = StepVariables::default();
        vars.set_node_column(
            "values",
            NodeColumn::new(
                vec![2, 0],
                vec![
                    AlgorithmParamValue::Int(-8),
                    AlgorithmParamValue::Float(4.0),
                ],
            ),
        );
        let mut scope = StepScope::new(&selected, &mut vars);
        DecayStep::new("values", 2.0, "values")
            .with_time_delta(4.0)
            .apply(&mut Context::new(), &mut scope)
            .unwrap();
        let actual: Vec<_> = scope
            .variables()
            .node_column("values")
            .unwrap()
            .iter()
            .map(|(id, value)| (id, value.clone()))
            .collect();
        assert_eq!(
            actual,
            vec![
                (2, AlgorithmParamValue::Float(-2.0)),
                (0, AlgorithmParamValue::Float(1.0))
            ]
        );
    }

    #[test]
    fn decay_validates_controls_and_values_before_installing_output() {
        let selected = fixture();
        let mut vars = StepVariables::default();
        vars.set_node_map(
            "old",
            [(0, AlgorithmParamValue::Int(91))].into_iter().collect(),
        );
        for (half, elapsed) in [
            (0.0, 0.0),
            (-1.0, 0.0),
            (f64::INFINITY, 0.0),
            (f64::NAN, 0.0),
            (1.0, -1.0),
            (1.0, f64::INFINITY),
            (1.0, f64::NAN),
        ] {
            vars.set_node_map("values", HashMap::new());
            let mut scope = StepScope::new(&selected, &mut vars);
            assert!(DecayStep::new("values", half, "old")
                .with_time_delta(elapsed)
                .apply(&mut Context::new(), &mut scope)
                .is_err());
            assert_eq!(
                scope.variables().node_map("old").unwrap()[&0],
                AlgorithmParamValue::Int(91)
            );
        }
        for value in [
            AlgorithmParamValue::Bool(true),
            AlgorithmParamValue::None,
            AlgorithmParamValue::Text("x".into()),
            AlgorithmParamValue::Float(f64::NAN),
            AlgorithmParamValue::Float(f64::INFINITY),
        ] {
            vars.set_edge_map("values", [(0, value)].into_iter().collect());
            let mut scope = StepScope::new(&selected, &mut vars);
            assert!(DecayStep::new("values", 1.0, "old")
                .apply(&mut Context::new(), &mut scope)
                .is_err());
            assert_eq!(
                scope.variables().node_map("old").unwrap()[&0],
                AlgorithmParamValue::Int(91)
            );
        }
    }

    #[test]
    fn decay_extreme_finite_controls_have_finite_limits() {
        let selected = fixture();
        let mut vars = StepVariables::default();
        vars.set_node_map(
            "values",
            [(0, AlgorithmParamValue::Float(f64::MAX))]
                .into_iter()
                .collect(),
        );
        let mut scope = StepScope::new(&selected, &mut vars);
        for (elapsed, expected) in [(0.0, f64::MAX), (f64::MAX, 0.0)] {
            DecayStep::new("values", f64::from_bits(1), "result")
                .with_time_delta(elapsed)
                .apply(&mut Context::new(), &mut scope)
                .unwrap();
            assert_eq!(
                scope.variables().node_map("result").unwrap()[&0],
                AlgorithmParamValue::Float(expected)
            );
        }
    }

    #[test]
    fn decay_rejects_foreign_inactive_and_duplicate_ids() {
        let selected = fixture();
        let mut vars = StepVariables::default();
        for edges in [false, true] {
            let map = [(999, AlgorithmParamValue::Int(2))].into_iter().collect();
            if edges {
                vars.set_edge_map("values", map);
            } else {
                vars.set_node_map("values", map);
            }
            let mut scope = StepScope::new(&selected, &mut vars);
            assert!(DecayStep::new("values", 1.0, "result")
                .apply(&mut Context::new(), &mut scope)
                .is_err());
            assert!(!scope.variables().contains("result"));
        }
        vars.set_node_column(
            "values",
            NodeColumn::new(vec![0, 0], vec![AlgorithmParamValue::Int(1); 2]),
        );
        let mut scope = StepScope::new(&selected, &mut vars);
        assert!(DecayStep::new("values", 1.0, "result")
            .apply(&mut Context::new(), &mut scope)
            .is_err());
        selected.graph().borrow_mut().remove_node(2).unwrap();
        scope.variables_mut().set_node_map(
            "values",
            [(2, AlgorithmParamValue::Int(2))].into_iter().collect(),
        );
        assert!(DecayStep::new("values", 1.0, "result")
            .apply(&mut Context::new(), &mut scope)
            .is_err());
    }

    #[test]
    fn retained_snapshot_and_diff_reads_ignore_pending_entity_creation_and_values() {
        use crate::algorithms::{property_batch::PropertyBatch, steps::core::StepExecutor};
        let mut graph = Graph::new_publishing();
        graph.insert_nodes(2).unwrap();
        graph
            .set_node_attr(0, "score".into(), AttrValue::Int(1))
            .unwrap();
        let before = graph.current_state_id();
        graph
            .set_node_attr(0, "score".into(), AttrValue::Int(2))
            .unwrap();
        let after = graph.current_state_id();
        let owner = graph.into_shared();
        let selected = Subgraph::new(
            owner.clone(),
            [0, 1].into(),
            HashSet::new(),
            "retained inputs".into(),
        );
        let mut batch = PropertyBatch::for_selection(owner.borrow().write_coordinate(), &selected);
        batch
            .stage_nodes(&owner.borrow(), 1, &HashMap::new(), None)
            .unwrap();
        batch
            .stage(
                true,
                HashMap::from([("score".into(), vec![(0, AttrValue::Int(99))])]),
            )
            .unwrap();
        let mut ctx = Context::new();
        ctx.property_batch = Some(batch);
        let mut vars = StepVariables::default();
        let mut executor = StepExecutor::new(&selected);
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &SnapshotAtStep::new_at_commit(before, "before"),
            )
            .unwrap();
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &SnapshotAtStep::new_at_commit(after, "after"),
            )
            .unwrap();
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &DiffNodesStep::new(Some("before".into()), Some("after".into()), "delta"),
            )
            .unwrap();
        let saved = vars.snapshot("after").unwrap().clone();
        assert!(!saved.node_exists(2));
        assert_eq!(saved.node_attr(0, &"score".into()), Some(AttrValue::Int(2)));
        assert_eq!(
            vars.node_map("delta_nodes_modified")
                .unwrap()
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            [0]
        );
        assert!(vars.node_map("delta_nodes_added").unwrap().is_empty());
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &SnapshotAtStep::new_at_timestamp(saved.lineage().timestamp, "by_time"),
            )
            .unwrap();
        assert_eq!(vars.snapshot("by_time").unwrap().lineage().commit_id, after);
        ctx.property_batch
            .take()
            .unwrap()
            .accept(&mut owner.borrow_mut())
            .unwrap();
        assert_eq!(owner.borrow().current_state_id(), after + 1);
        assert!(owner.borrow().has_node(2));
        assert_eq!(
            owner.borrow().get_node_attr(0, &"score".into()).unwrap(),
            Some(AttrValue::Int(99))
        );
        assert_eq!(saved.node_attr(0, &"score".into()), Some(AttrValue::Int(2)));
    }

    #[test]
    fn selected_temporal_queries_refresh_pending_membership_without_using_pending_values() {
        use crate::algorithms::{property_batch::PropertyBatch, steps::core::StepExecutor};
        let mut graph = Graph::new_publishing();
        graph.insert_nodes(3).unwrap();
        graph
            .set_node_attr(0, "score".into(), AttrValue::Int(1))
            .unwrap();
        graph
            .set_node_attr(2, "score".into(), AttrValue::Int(3))
            .unwrap();
        let previous = graph.current_state_id();
        graph
            .set_node_attr(0, "score".into(), AttrValue::Int(5))
            .unwrap();
        let head = graph.current_state_id();
        let owner = graph.into_shared();
        let selected = Subgraph::new(
            owner.clone(),
            [0, 1, 2].into(),
            HashSet::new(),
            "temporal frame".into(),
        );
        let mut batch = PropertyBatch::for_selection(owner.borrow().write_coordinate(), &selected);
        batch.stage_removals(true, vec![1], None);
        batch
            .stage(
                true,
                HashMap::from([(
                    "score".into(),
                    vec![(0, AttrValue::Int(99)), (2, AttrValue::Int(99))],
                )]),
            )
            .unwrap();
        let mut ctx = Context::new();
        ctx.property_batch = Some(batch);
        let mut vars = StepVariables::default();
        let mut executor = StepExecutor::new(&selected);
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &WindowAggregateStep::new(
                    "score",
                    AggregateFunction::Sum,
                    "history",
                    "temporal_index",
                )
                .with_window(0, head),
            )
            .unwrap();
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &TemporalFilterStep::existed_at(head, "existed"),
            )
            .unwrap();
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &MarkChangedNodesStep::modified_only("modified").with_window(previous + 1, head),
            )
            .unwrap();
        executor
            .apply(
                &mut ctx,
                &mut vars,
                &TemporalWindowStep::new(0, head, "window"),
            )
            .unwrap();
        assert_eq!(
            vars.node_map("history").unwrap()[&0],
            AlgorithmParamValue::Float(6.0)
        );
        assert_eq!(
            vars.node_map("history").unwrap()[&2],
            AlgorithmParamValue::Float(3.0)
        );
        for name in ["history", "existed", "modified", "window"] {
            let mut nodes = vars
                .node_map(name)
                .unwrap()
                .keys()
                .copied()
                .collect::<Vec<_>>();
            nodes.sort_unstable();
            assert_eq!(nodes, [0, 2]);
        }
        assert_eq!(
            vars.node_map("modified").unwrap()[&0],
            AlgorithmParamValue::Int(1)
        );
        assert_eq!(
            vars.node_map("modified").unwrap()[&2],
            AlgorithmParamValue::Int(0)
        );
        assert_eq!(owner.borrow().current_state_id(), head);
        assert!(owner.borrow().has_node(1));
        assert_eq!(
            owner.borrow().get_node_attr(0, &"score".into()).unwrap(),
            Some(AttrValue::Int(5))
        );
    }

    #[test]
    fn snapshot_step_retains_owner_state_without_working_changes() {
        let selected = fixture();
        let state = selected.graph().borrow().current_state_id();
        selected
            .graph()
            .borrow_mut()
            .set_node_attr(0, "score".into(), AttrValue::Int(3))
            .unwrap();
        let mut vars = StepVariables::default();
        let mut scope = StepScope::new(&selected, &mut vars);
        SnapshotAtStep::new_at_commit(state, "saved")
            .apply(&mut Context::new(), &mut scope)
            .unwrap();
        let saved = scope.variables().snapshot("saved").unwrap().clone();
        assert!(saved.node_exists(2));
        assert_eq!(saved.node_attr(0, &"score".into()), None);
        let seconds = saved.lineage().timestamp;
        SnapshotAtStep::new_at_timestamp(seconds, "by_time")
            .apply(&mut Context::new(), &mut scope)
            .unwrap();
        assert_eq!(
            scope
                .variables()
                .snapshot("by_time")
                .unwrap()
                .lineage()
                .commit_id,
            state
        );
        selected
            .graph()
            .borrow_mut()
            .commit("next".into(), "test".into())
            .unwrap();
        assert_eq!(saved.node_attr(0, &"score".into()), None);
        assert!(SnapshotAtStep::new_at_commit(u64::MAX, "saved")
            .apply(&mut Context::new(), &mut scope)
            .is_err());
        assert_eq!(
            scope
                .variables()
                .snapshot("saved")
                .unwrap()
                .lineage()
                .commit_id,
            state
        );
    }

    #[test]
    fn snapshot_and_decay_cancellation_preserve_existing_variables() {
        let selected = fixture();
        let mut vars = StepVariables::default();
        vars.set_scalar("result", AlgorithmParamValue::Int(71));
        vars.set_node_map(
            "values",
            [(0, AlgorithmParamValue::Int(2))].into_iter().collect(),
        );
        let mut scope = StepScope::new(&selected, &mut vars);
        let mut ctx = Context::with_cancel_token(Arc::new(AtomicBool::new(true)));
        assert!(SnapshotAtStep::new_at_commit(1, "result")
            .apply(&mut ctx, &mut scope)
            .is_err());
        assert!(DecayStep::new("values", 1.0, "result")
            .apply(&mut ctx, &mut scope)
            .is_err());
        assert_eq!(
            scope.variables().scalar("result").unwrap(),
            &AlgorithmParamValue::Int(71)
        );
    }

    #[test]
    fn test_aggregate_function_from_str() {
        assert!(matches!(
            AggregateFunction::from_str("count").unwrap(),
            AggregateFunction::Count
        ));
        assert!(matches!(
            AggregateFunction::from_str("sum").unwrap(),
            AggregateFunction::Sum
        ));
        assert!(matches!(
            AggregateFunction::from_str("avg").unwrap(),
            AggregateFunction::Avg
        ));
    }

    #[test]
    fn test_aggregate_count() {
        let values = vec![
            (1, AlgorithmParamValue::Int(10)),
            (2, AlgorithmParamValue::Int(20)),
            (3, AlgorithmParamValue::Int(30)),
        ];

        let result = AggregateFunction::Count.apply(&values).unwrap();
        assert_eq!(result, AlgorithmParamValue::Int(3));
    }

    #[test]
    fn test_aggregate_sum() {
        let values = vec![
            (1, AlgorithmParamValue::Float(1.5)),
            (2, AlgorithmParamValue::Float(2.5)),
            (3, AlgorithmParamValue::Float(3.0)),
        ];

        let result = AggregateFunction::Sum.apply(&values).unwrap();
        if let AlgorithmParamValue::Float(sum) = result {
            assert!((sum - 7.0).abs() < 0.001);
        } else {
            panic!("Expected Float result");
        }
    }

    #[test]
    fn test_aggregate_avg() {
        let values = vec![
            (1, AlgorithmParamValue::Float(10.0)),
            (2, AlgorithmParamValue::Float(20.0)),
            (3, AlgorithmParamValue::Float(30.0)),
        ];

        let result = AggregateFunction::Avg.apply(&values).unwrap();
        if let AlgorithmParamValue::Float(avg) = result {
            assert!((avg - 20.0).abs() < 0.001);
        } else {
            panic!("Expected Float result");
        }
    }

    #[test]
    fn test_aggregate_empty() {
        let values = vec![];
        let result = AggregateFunction::Count.apply(&values).unwrap();
        assert_eq!(result, AlgorithmParamValue::Int(0));
    }
}

#[cfg(test)]
mod selected_decay_tests {
    use super::super::core::StepVariables;
    use super::*;
    use crate::{ownership::OwnerCell, subgraphs::Subgraph, Graph};

    #[test]
    fn decay_reads_retained_nodes_and_endpoints_without_borrowing_current_owner() {
        let mut graph = Graph::new();
        graph.insert_nodes(2).unwrap();
        graph.add_edge(0, 1).unwrap();
        let owner = Arc::new(OwnerCell::new(graph));
        let selected = Subgraph::from_frozen_view(
            owner.clone(),
            owner.borrow().read_view().unwrap(),
            "retained decay".into(),
        );
        owner.borrow_mut().remove_node(1).unwrap();
        let _writer = owner.borrow_mut();
        for edges in [false, true] {
            let mut vars = StepVariables::default();
            if edges {
                vars.set_edge_map("values", HashMap::from([(0, AlgorithmParamValue::Int(8))]));
            } else {
                vars.set_node_map("values", HashMap::from([(1, AlgorithmParamValue::Int(8))]));
            }
            let mut scope = StepScope::new(&selected, &mut vars);
            DecayStep::new("values", 1.0, "result")
                .with_time_delta(1.0)
                .apply(&mut Context::new(), &mut scope)
                .unwrap();
            let result = if edges {
                scope.variables().edge_map("result")
            } else {
                scope.variables().node_map("result")
            }
            .unwrap();
            assert_eq!(
                result.values().cloned().collect::<Vec<_>>(),
                [AlgorithmParamValue::Float(4.0)]
            );
        }
    }
}
