use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::{anyhow, Result};

use serde::Deserialize;

static EXECUTION_COUNTER: AtomicU64 = AtomicU64::new(0);

use crate::subgraphs::Subgraph;

use super::pipeline::AlgorithmSpec;
use super::registry::Registry;
use super::steps::{
    ensure_core_steps_registered, global_step_registry, AtomicStepEffect, PipelineValidator,
    SchemaRegistry, Step, StepExecutor, StepSpec, StepVariables, ValidationReport,
};
use super::{
    Algorithm, AlgorithmMetadata, AlgorithmParamValue, AlgorithmParams, AtomicMutationEffects,
    Context, CostHint,
};

pub const SAMPLE_OUTPUT_VAR: &str = "__sample_output__";

/// Register builder-related algorithms (custom step pipelines).
pub fn register_algorithms(registry: &Registry) -> Result<()> {
    registry.register_factory("builder.step_pipeline", |spec| {
        let algorithm = StepPipelineAlgorithm::try_from_spec(spec)?;
        Ok(Box::new(algorithm) as Box<dyn Algorithm>)
    })
}

/// Get the global schema registry if schemas have been registered.
/// Returns None if schemas haven't been initialized yet.
fn get_schema_registry() -> Option<SchemaRegistry> {
    // For now, schemas are optional. In the future, this could return
    // a lazily-initialized global registry similar to the step registry.
    None
}

/// Validate a pipeline without executing it.
/// Returns a validation report with errors and warnings.
pub fn validate_pipeline(steps: &[StepSpec]) -> ValidationReport {
    let schema_registry = get_schema_registry().unwrap_or_default();
    let validator = PipelineValidator::new(&schema_registry);
    validator.validate(steps)
}

struct StepPipelineAlgorithm {
    display_name: String,
    steps: Vec<Box<dyn Step>>,
    atomic: bool,
}

impl StepPipelineAlgorithm {
    fn try_from_spec(spec: &AlgorithmSpec) -> Result<Self> {
        Self::try_from_spec_named(spec, "Custom Step Pipeline")
    }
    fn try_from_spec_named(spec: &AlgorithmSpec, fallback_name: &str) -> Result<Self> {
        ensure_core_steps_registered();

        let definition = extract_definition(spec)?;

        // Build step specs for validation and instantiation
        let mut step_specs = Vec::with_capacity(definition.steps.len());
        for raw_step in &definition.steps {
            let params = convert_params(raw_step.params.clone())?;
            let step_spec = StepSpec {
                id: raw_step.id.clone(),
                params,
                inputs: raw_step.inputs.clone(),
                outputs: raw_step.outputs.clone(),
            };
            step_specs.push(step_spec);
        }

        // Optional: validate pipeline if schema registry is available
        // This provides early error detection before instantiation
        if let Some(schema_registry) = get_schema_registry() {
            let validator = PipelineValidator::new(&schema_registry);
            let report = validator.validate(&step_specs);

            if !report.is_valid() {
                return Err(anyhow!("Pipeline validation failed:\n{}", report.format()));
            }

            // Log warnings if any
            if !report.warnings.is_empty() {
                eprintln!("Pipeline validation warnings:\n{}", report.format());
            }
        }

        // Instantiate steps
        let registry = global_step_registry();
        let mut instantiated_steps = Vec::with_capacity(step_specs.len());
        for step_spec in step_specs {
            let step = registry.instantiate(&step_spec)?;
            instantiated_steps.push(step);
        }

        let name = if !definition.name.is_empty() {
            definition.name
        } else {
            spec.params
                .get_text("name")
                .unwrap_or(fallback_name)
                .to_string()
        };

        let mut topology_suffix = false;
        for step in &instantiated_steps {
            let effect = step.atomic_effect();
            if matches!(
                effect,
                AtomicStepEffect::Topology
                    | AtomicStepEffect::StagedCapture
                    | AtomicStepEffect::StagedProperties
            ) && !definition.atomic
            {
                return Err(anyhow!("Staged graph/table effects require atomic=True"));
            }
            if effect == AtomicStepEffect::Topology {
                topology_suffix = true;
            } else if topology_suffix
                && !matches!(
                    effect,
                    AtomicStepEffect::ImmutableInputs
                        | AtomicStepEffect::StagedCapture
                        | AtomicStepEffect::PendingProperties
                        | AtomicStepEffect::PendingSelections
                        | AtomicStepEffect::StagedProperties
                )
            {
                return Err(anyhow!(
                    "Step '{}' cannot run after staged topology; only pending-safe property stages, staged captures, immutable inputs and topology effects may follow",
                    step.id()
                ));
            }
        }
        if definition.atomic {
            for step in &instantiated_steps {
                if step.atomic_effect() == AtomicStepEffect::Unsupported {
                    return Err(anyhow!(
                        "Step '{}' does not yet support atomic property execution",
                        step.id()
                    ));
                }
            }
        }
        Ok(Self {
            display_name: name,
            steps: instantiated_steps,
            atomic: definition.atomic,
        })
    }
}

impl StepPipelineAlgorithm {
    fn execute_program<T>(
        &self,
        ctx: &mut Context,
        subgraph: Subgraph,
        finish: impl FnOnce(StepVariables) -> Result<T>,
    ) -> Result<(Subgraph, T)> {
        let local_effects = self.steps.iter().any(|step| {
            matches!(
                step.atomic_effect(),
                AtomicStepEffect::Topology
                    | AtomicStepEffect::StagedCapture
                    | AtomicStepEffect::StagedProperties
            )
        });
        if local_effects && !ctx.persist_results() {
            return Err(anyhow!("Staged graph/table effects require persist=True"));
        }
        let subgraph = if subgraph.frozen_view().is_some() {
            subgraph.execution_scope(ctx.persist_results())?
        } else {
            subgraph
        };
        let inherited = ctx.property_batch.is_some();
        if inherited && self.atomic_mutation_effects().is_none() {
            return Err(anyhow!(
                "Builder contains steps unsupported by the outer atomic mutation run"
            ));
        }
        let staged = self.atomic && ctx.persist_results() && !inherited;
        if staged {
            let binding = subgraph.graph();
            let graph = binding.borrow();
            let state = graph.current_state_id();
            graph.validate_write_head(state)?;
            ctx.property_batch = Some(super::property_batch::PropertyBatch::for_selection(
                graph.write_coordinate(),
                &subgraph,
            ));
        }
        // The outer atomic coordinator already owns its output rollback. A local
        // atomic builder also restores outputs on execution/publication failure.
        let previous_outputs = (self.atomic && !inherited).then(|| ctx.take_outputs());
        let result: Result<T> = (|| {
            let execution_id = EXECUTION_COUNTER.fetch_add(1, Ordering::SeqCst);
            if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
                eprintln!(
                    "[exec_{}] Pipeline '{}' starting with {} steps",
                    execution_id,
                    self.display_name,
                    self.steps.len()
                );
            }

            let mut variables = StepVariables::default();
            let mut executor = StepExecutor::new(&subgraph);

            if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
                eprintln!(
                    "[exec_{}] Initial variables size: {}",
                    execution_id,
                    variables.count()
                );
            }

            for (index, step) in self.steps.iter().enumerate() {
                if ctx.is_cancelled() {
                    return Err(anyhow!("builder pipeline cancelled before step {index}"));
                }

                if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
                    eprintln!(
                        "[exec_{}] Step {} ({}): variables before = {}",
                        execution_id,
                        index,
                        step.id(),
                        variables.count()
                    );
                }

                ctx.begin_step(index, step.id());
                let result = executor.apply(ctx, &mut variables, step.as_ref());
                ctx.finish_step();
                result?;

                if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
                    eprintln!(
                        "[exec_{}] Step {} ({}): variables after = {}",
                        execution_id,
                        index,
                        step.id(),
                        variables.count()
                    );
                }
            }

            if std::env::var("GROGGY_DEBUG_PIPELINE").is_ok() {
                eprintln!(
                    "[exec_{}] Pipeline complete, final variables: {}",
                    execution_id,
                    variables.count()
                );
            }

            if ctx.is_cancelled() {
                return Err(anyhow!("builder pipeline cancelled before publication"));
            }
            finish(variables)
        })();
        let result = if staged {
            let pending = ctx.property_batch.take();
            result.and_then(|output| {
                if ctx.is_cancelled() {
                    return Err(anyhow!("builder pipeline cancelled before publication"));
                }
                pending
                    .ok_or_else(|| anyhow!("Atomic builder lost its mutation batch"))?
                    .accept_selection(subgraph)
                    .map(|selection| (selection, output))
                    .map_err(Into::into)
            })
        } else {
            // Inherited runs keep the original selection until the outer owner
            // accepts. Captures use the pending batch, not live-owner liveness.
            result.map(|output| (subgraph, output))
        };
        if let Some(previous_outputs) = previous_outputs {
            ctx.finish_output_scope(previous_outputs, result.is_ok());
        }
        result
    }
}

impl Algorithm for StepPipelineAlgorithm {
    fn read_steps(&self) -> Option<&[Box<dyn Step>]> {
        self.atomic.then_some(self.steps.as_slice())
    }

    fn id(&self) -> &'static str {
        "builder.step_pipeline"
    }

    fn metadata(&self) -> AlgorithmMetadata {
        AlgorithmMetadata {
            id: self.id().to_string(),
            name: self.display_name.clone(),
            description: format!(
                "Custom algorithm composed from {} step primitives",
                self.steps.len()
            ),
            version: "0.1.0".to_string(),
            supports_cancellation: true,
            cost_hint: CostHint::Linear,
            parameters: Vec::new(),
        }
    }

    fn supports_atomic_properties(&self) -> bool {
        self.steps
            .iter()
            .all(|step| step.supports_atomic_properties())
    }

    fn atomic_mutation_effects(&self) -> Option<AtomicMutationEffects> {
        let mut effects = AtomicMutationEffects {
            accepts_staged_topology: true,
            ..Default::default()
        };
        for step in &self.steps {
            match step.atomic_effect() {
                AtomicStepEffect::Unsupported => return None,
                AtomicStepEffect::Properties => effects.accepts_staged_topology = false,
                AtomicStepEffect::Topology => {
                    effects.changes_topology = true;
                    effects.requires_persistence = true;
                }
                AtomicStepEffect::StagedCapture | AtomicStepEffect::StagedProperties => {
                    effects.requires_persistence = true
                }
                AtomicStepEffect::ImmutableInputs
                | AtomicStepEffect::PendingProperties
                | AtomicStepEffect::PendingSelections => {}
            }
        }
        Some(effects)
    }

    fn execute(&self, ctx: &mut Context, subgraph: Subgraph) -> Result<Subgraph> {
        self.execute_program(ctx, subgraph, |_| Ok(()))
            .map(|(selection, ())| selection)
    }
}

/// Standalone sampler using the same checked program/acceptance boundary as
/// builder algorithms. Atomic mode validates sampler output before publication.
pub struct StepSamplePipeline {
    program: StepPipelineAlgorithm,
}
impl StepSamplePipeline {
    /// Instantiate a sampler with the shared effect-order and atomic checks.
    pub fn try_from_spec(spec: &AlgorithmSpec) -> Result<Self> {
        Ok(Self {
            program: StepPipelineAlgorithm::try_from_spec_named(spec, "Custom Sample Pipeline")?,
        })
    }

    /// Capture sealed kernels and immutable inputs for a durable sampler.
    /// Explicit atomic mode is required; unsupported kernels reject before work.
    pub fn prepare_durable<'a>(
        &'a self,
        store: &crate::storage::journal::DurableGraph,
        selected: &crate::GraphView,
    ) -> Result<DurableSamplerPlan<'a>> {
        if !self.program.atomic {
            return Err(anyhow!("durable sampler requires atomic=True"));
        }
        let steps = self
            .program
            .steps
            .iter()
            .map(|step| super::steps::CheckedReadStep::new(step.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        Ok(DurableSamplerPlan {
            program: super::pipeline::DurablePipelinePlan::capture(vec![steps], store, selected)?,
        })
    }

    /// Run a sampler with one checked journal acceptance. Failures restore prior
    /// Context outputs; returned views retain their individual capture times.
    pub fn run_durable(
        &self,
        ctx: &mut Context,
        store: &mut crate::storage::journal::DurableGraph,
        selected: &crate::GraphView,
    ) -> Result<Vec<crate::GraphView>> {
        self.run_durable_internal(ctx, store, selected, None)
    }

    /// Run with an additional proposed-state schema and restore Context outputs
    /// if execution, validation or journal publication fails.
    pub fn run_durable_with_schema(
        &self,
        ctx: &mut Context,
        store: &mut crate::storage::journal::DurableGraph,
        selected: &crate::GraphView,
        schema: &crate::GraphSchema,
    ) -> Result<Vec<crate::GraphView>> {
        self.run_durable_internal(ctx, store, selected, Some(schema))
    }

    fn run_durable_internal(
        &self,
        ctx: &mut Context,
        store: &mut crate::storage::journal::DurableGraph,
        selected: &crate::GraphView,
        schema: Option<&crate::GraphSchema>,
    ) -> Result<Vec<crate::GraphView>> {
        let plan = self.prepare_durable(store, selected)?;
        let prior = ctx.take_outputs();
        let result = plan.execute(ctx).and_then(|prepared| match schema {
            Some(schema) => prepared.accept_with_schema(store, schema),
            None => prepared.accept(store),
        });
        ctx.finish_output_scope(prior, result.is_ok());
        result
    }
    /// Run a connected sampler. Explicit atomic mode stages one operation and
    /// restores prior outputs/IDs on any body, result, cancellation or accept error.
    pub fn run(&self, ctx: &mut Context, subgraph: Subgraph) -> Result<Vec<Subgraph>> {
        let owner = subgraph.graph();
        self.program
            .execute_program(ctx, subgraph, |variables| {
                let selections = variables
                    .subgraph_array(SAMPLE_OUTPUT_VAR)
                    .map_err(|_| anyhow!("sample pipeline did not emit any subgraphs"))?;
                selections
                    .iter()
                    .map(|selected| {
                        if self.program.atomic {
                            if !Arc::ptr_eq(&owner, &selected.graph()) {
                                return Err(anyhow!(
                                    "atomic sampler output belongs to a different graph owner"
                                ));
                            }
                            // Complete fallible public read pins before accepting the batch.
                            selected.clone().freeze().map_err(Into::into)
                        } else {
                            Ok(selected.clone())
                        }
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .map(|(_, selections)| selections)
    }
}

/// Detached sampler invocation sharing the ordinary durable pipeline executor.
/// Contains no writable owner and may execute away from the creator thread.
pub struct DurableSamplerPlan<'a> {
    program: super::pipeline::DurablePipelinePlan<'a>,
}

/// Validated immutable samples and proposed effects awaiting owner acceptance.
/// Dropping the proposal changes neither the journal nor allocated IDs.
pub struct PreparedDurableSampler {
    program: super::pipeline::PreparedDurablePipeline,
    samples: Vec<crate::GraphView>,
}

impl DurableSamplerPlan<'_> {
    /// Execute native kernels and validate the output before any publication.
    pub fn execute(self, ctx: &mut Context) -> Result<PreparedDurableSampler> {
        let (program, samples) =
            self.program.execute_finishing(ctx, |variables| {
                match variables.value(SAMPLE_OUTPUT_VAR) {
                    Some(super::steps::StepValue::GraphViewArray(views)) => Ok(views.clone()),
                    Some(_) => Err(anyhow!("sample pipeline output is not a graph view array")),
                    None => Err(anyhow!("sample pipeline did not emit any subgraphs")),
                }
            })?;
        Ok(PreparedDurableSampler { program, samples })
    }
}

impl PreparedDurableSampler {
    /// Recheck the source and publish through the shared journal coordinator.
    pub fn accept(
        self,
        store: &mut crate::storage::journal::DurableGraph,
    ) -> Result<Vec<crate::GraphView>> {
        self.program.accept(store)?;
        Ok(self.samples)
    }

    /// Add a stricter per-call proposed-state schema without replacing policy.
    pub fn accept_with_schema(
        self,
        store: &mut crate::storage::journal::DurableGraph,
        schema: &crate::GraphSchema,
    ) -> Result<Vec<crate::GraphView>> {
        self.program.accept_with_schema(store, schema)?;
        Ok(self.samples)
    }
}

#[derive(Debug, Deserialize)]
struct StepPipelineDefinition {
    #[serde(default)]
    atomic: bool,
    #[serde(default)]
    name: String,
    steps: Vec<RawStep>,
}

#[derive(Debug, Deserialize)]
struct RawStep {
    id: String,
    #[serde(default)]
    params: HashMap<String, serde_json::Value>,
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    outputs: Vec<String>,
}

fn extract_definition(spec: &AlgorithmSpec) -> Result<StepPipelineDefinition> {
    let steps_value = spec
        .params
        .get("steps")
        .ok_or_else(|| anyhow!("builder.step_pipeline requires a 'steps' parameter"))?;

    let json_value = match steps_value {
        AlgorithmParamValue::Json(value) => value.clone(),
        AlgorithmParamValue::Text(text) => serde_json::from_str::<serde_json::Value>(text)?,
        other => {
            return Err(anyhow!(
                "builder.step_pipeline expected JSON for 'steps', found {:?}",
                other
            ))
        }
    };

    if json_value.is_array() {
        // Backwards compatibility: allow passing steps array directly.
        Ok(StepPipelineDefinition {
            atomic: false,
            name: spec.params.get_text("name").unwrap_or_default().to_string(),
            steps: serde_json::from_value(json_value)?,
        })
    } else {
        Ok(serde_json::from_value(json_value)?)
    }
}

fn convert_params(raw: HashMap<String, serde_json::Value>) -> Result<AlgorithmParams> {
    let mut params = AlgorithmParams::new();
    for (key, value) in raw {
        let param = json_to_param(value)?;
        params.insert(key, param);
    }
    Ok(params)
}

pub(crate) fn json_to_param(value: serde_json::Value) -> Result<AlgorithmParamValue> {
    Ok(match value {
        serde_json::Value::Null => AlgorithmParamValue::None,
        serde_json::Value::Bool(b) => AlgorithmParamValue::Bool(b),
        serde_json::Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                AlgorithmParamValue::Int(i)
            } else if let Some(f) = num.as_f64() {
                AlgorithmParamValue::Float(f)
            } else {
                return Err(anyhow!("unsupported number format"));
            }
        }
        serde_json::Value::String(s) => AlgorithmParamValue::Text(s),
        serde_json::Value::Array(items) => infer_array_param(items)?,
        serde_json::Value::Object(map) => AlgorithmParamValue::Json(serde_json::Value::Object(map)),
    })
}

fn infer_array_param(items: Vec<serde_json::Value>) -> Result<AlgorithmParamValue> {
    if items.is_empty() {
        return Ok(AlgorithmParamValue::Json(serde_json::Value::Array(
            Vec::new(),
        )));
    }

    if items.iter().all(|v| v.is_boolean()) {
        let values = items
            .into_iter()
            .map(|v| v.as_bool().unwrap())
            .collect::<Vec<bool>>();
        return Ok(AlgorithmParamValue::BoolList(values));
    }

    if items.iter().all(|v| v.is_string()) {
        let values = items
            .into_iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect::<Vec<String>>();
        return Ok(AlgorithmParamValue::TextList(values));
    }

    if items.iter().all(|v| v.is_number() && v.as_i64().is_some()) {
        let values = items
            .into_iter()
            .map(|v| v.as_i64().unwrap())
            .collect::<Vec<i64>>();
        return Ok(AlgorithmParamValue::IntList(values));
    }

    if items.iter().all(|v| v.is_number()) {
        let values = items
            .into_iter()
            .map(|v| v.as_f64().unwrap())
            .collect::<Vec<f64>>();
        return Ok(AlgorithmParamValue::FloatList(values));
    }

    Ok(AlgorithmParamValue::Json(serde_json::Value::Array(items)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::steps::StepScope;
    use crate::api::graph::Graph;
    use crate::ownership::OwnerCell;
    use crate::subgraphs::Subgraph;
    use std::collections::HashSet;
    use std::sync::Arc;

    #[test]
    fn cancellation_after_attachment_discards_staging_and_context_can_be_reused() {
        use crate::algorithms::steps::{AttachNodeAttrStep, InitNodesStep};
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;
        use std::sync::Arc;
        struct Cancel(Arc<AtomicBool>);
        impl Step for Cancel {
            fn supports_atomic_properties(&self) -> bool {
                true
            }
            fn id(&self) -> &'static str {
                "test.cancel"
            }
            fn apply(&self, _: &mut Context, _: &mut StepScope<'_>) -> Result<()> {
                self.0.store(true, Ordering::Relaxed);
                Ok(())
            }
        }
        let mut graph = Graph::new_publishing();
        graph.insert_nodes(1).expect("node");
        let shared = Arc::new(OwnerCell::new(graph));
        let sg = Subgraph::from_nodes(shared.clone(), [0].into_iter().collect(), "cancel".into())
            .expect("selection");
        let token = Arc::new(AtomicBool::new(false));
        let mut ctx = Context::with_cancel_token(token.clone());
        let mut algorithm = StepPipelineAlgorithm {
            display_name: "cancel".into(),
            atomic: true,
            steps: vec![
                Box::new(InitNodesStep::new("values", AlgorithmParamValue::Int(2))),
                Box::new(AttachNodeAttrStep::new("values", "x".into())),
                Box::new(Cancel(token.clone())),
            ],
        };
        assert!(algorithm.execute(&mut ctx, sg.clone()).is_err());
        assert!(ctx.property_batch.is_none());
        assert_eq!(shared.borrow().current_state_id(), 1);
        assert_eq!(
            shared.borrow().get_node_attr(0, &"x".into()).expect("x"),
            None
        );
        token.store(false, Ordering::Relaxed);
        algorithm.steps.pop();
        algorithm.execute(&mut ctx, sg).expect("reuse context");
        assert!(ctx.property_batch.is_none());
        assert_eq!(shared.borrow().current_state_id(), 2);
    }

    #[test]
    fn json_array_inference_detects_ints() {
        let value = serde_json::json!([1, 2, 3]);
        let param = json_to_param(value).unwrap();
        assert_eq!(param, AlgorithmParamValue::IntList(vec![1, 2, 3]));
    }

    #[test]
    fn json_array_inference_falls_back_to_json() {
        let value = serde_json::json!([1, "two", true]);
        let param = json_to_param(value).unwrap();
        assert!(matches!(param, AlgorithmParamValue::Json(_)));
    }

    #[test]
    fn definition_parses_steps_array_only() {
        let spec = AlgorithmSpec {
            id: "builder.step_pipeline".into(),
            params: {
                let mut params = AlgorithmParams::new();
                params.insert(
                    "steps",
                    AlgorithmParamValue::Json(serde_json::json!([
                        {"id": "core.init_nodes", "params": {"target": "x"}}
                    ])),
                );
                params
            },
        };

        let def = extract_definition(&spec).unwrap();
        assert_eq!(def.steps.len(), 1);
    }

    #[test]
    fn register_algorithm_allows_instantiation() {
        ensure_core_steps_registered();

        let registry = Registry::default();
        register_algorithms(&registry).unwrap();

        let mut params = AlgorithmParams::new();
        params.insert(
            "steps",
            AlgorithmParamValue::Json(serde_json::json!([
                {
                    "id": "core.init_nodes",
                    "params": {"target": "labels", "value": 1}
                },
                {
                    "id": "core.attach_node_attr",
                    "params": {"source": "labels", "attr": "label"}
                }
            ])),
        );

        let spec = AlgorithmSpec {
            id: "builder.step_pipeline".to_string(),
            params,
        };

        let algo = registry.instantiate(&spec).unwrap();

        let mut graph = Graph::new_manual();
        let node = graph.add_node().unwrap();
        let nodes: HashSet<_> = [node].into_iter().collect();
        let sg =
            Subgraph::from_nodes(Arc::new(OwnerCell::new(graph)), nodes, "test".into()).unwrap();

        let mut ctx = Context::new();
        let result = algo.execute(&mut ctx, sg).unwrap();
        assert!(result.has_node(node));
    }
}
