use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyList, PyNone};

use crate::ffi::types::PyAttrValue;

#[pyclass]
pub struct PyPipelineHandle {
    handle_id: usize,
}

#[pyclass]
pub struct PySamplePipelineHandle {
    handle_id: usize,
}

struct PipelineEntry {
    pipeline: Arc<groggy::algorithms::Pipeline>,
    build_time_seconds: f64,
}

struct SamplePipelineEntry {
    pipeline: Arc<groggy::algorithms::builder::StepSamplePipeline>,
    build_time_seconds: f64,
}

// Global pipeline registry using OnceLock for thread-safe initialization
static PIPELINE_REGISTRY: OnceLock<Mutex<HashMap<usize, PipelineEntry>>> = OnceLock::new();
static SAMPLE_PIPELINE_REGISTRY: OnceLock<Mutex<HashMap<usize, SamplePipelineEntry>>> =
    OnceLock::new();
static NEXT_ID: OnceLock<Mutex<usize>> = OnceLock::new();

fn registry() -> &'static Mutex<HashMap<usize, PipelineEntry>> {
    PIPELINE_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn sample_registry() -> &'static Mutex<HashMap<usize, SamplePipelineEntry>> {
    SAMPLE_PIPELINE_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_id() -> usize {
    let next_id_mutex = NEXT_ID.get_or_init(|| Mutex::new(1));
    let mut id = next_id_mutex.lock().unwrap();
    let current = *id;
    *id += 1;
    current
}

// Algorithm configuration floats are f64. Explicit AttrValue inputs retain
// their property-storage precision; do not narrow raw Python floats first.
fn algorithm_params_from_python(
    input: &PyAny,
) -> PyResult<HashMap<String, groggy::algorithms::AlgorithmParamValue>> {
    use groggy::algorithms::AlgorithmParamValue as Param;
    let mut params = HashMap::new();
    if input.is_none() {
        return Ok(params);
    }
    for (key, raw) in input.downcast::<PyDict>()?.iter() {
        let key: String = key.extract()?;
        if raw.is_instance_of::<PyFloat>() {
            params.insert(key, Param::Float(raw.extract::<f64>()?));
            continue;
        }
        let value: PyAttrValue = raw.extract()?;
        let param = Param::from_attr_value(value.inner).unwrap_or(Param::None);
        params.insert(key, param);
    }
    Ok(params)
}

#[pyfunction]
#[pyo3(name = "build_pipeline")]
pub fn py_build_pipeline(py: Python, spec: &PyAny) -> PyResult<PyPipelineHandle> {
    groggy::algorithms::ensure_algorithms_registered();
    let mut builder = groggy::algorithms::PipelineBuilder::new();

    // Expect spec as iterable of dicts {"id": str, "params": dict}
    for item in spec.iter()? {
        let item = item?;
        let id: String = item.get_item("id")?.extract()?;
        let params_any = item
            .get_item("params")
            .unwrap_or_else(|_| PyNone::get(py).into());
        let params_dict = algorithm_params_from_python(params_any)?;
        builder = builder.with_algorithm(id, |params| {
            for (key, value) in &params_dict {
                params.insert(key.clone(), value.clone());
            }
        });
    }

    let algo_registry = groggy::algorithms::global_registry();
    let build_start = Instant::now();
    let pipeline = builder
        .build(algo_registry)
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let build_elapsed = build_start.elapsed();
    let build_time_seconds = build_elapsed.as_secs_f64();
    let id = next_id();
    registry().lock().unwrap().insert(
        id,
        PipelineEntry {
            pipeline: Arc::new(pipeline),
            build_time_seconds,
        },
    );
    Ok(PyPipelineHandle { handle_id: id })
}

#[pyfunction]
#[pyo3(name = "build_sample_pipeline")]
pub fn py_build_sample_pipeline(py: Python, spec: &PyAny) -> PyResult<PySamplePipelineHandle> {
    groggy::algorithms::ensure_algorithms_registered();

    let id: String = spec.get_item("id")?.extract()?;
    let params_any = spec
        .get_item("params")
        .unwrap_or_else(|_| PyNone::get(py).into());
    let values = algorithm_params_from_python(params_any)?;
    let mut params = groggy::algorithms::AlgorithmParams::new();
    for (key, value) in values {
        params.insert(key, value);
    }

    let spec = groggy::algorithms::AlgorithmSpec { id, params };
    let build_start = Instant::now();
    let pipeline = groggy::algorithms::builder::StepSamplePipeline::try_from_spec(&spec)
        .map_err(|e| PyRuntimeError::new_err(format!("failed to build sample pipeline: {e}")))?;
    let build_time_seconds = build_start.elapsed().as_secs_f64();

    let handle_id = next_id();
    sample_registry().lock().unwrap().insert(
        handle_id,
        SamplePipelineEntry {
            pipeline: Arc::new(pipeline),
            build_time_seconds,
        },
    );

    Ok(PySamplePipelineHandle { handle_id })
}

fn outputs_to_python<'py>(
    py: Python<'py>,
    outputs: HashMap<String, groggy::algorithms::AlgorithmOutput>,
) -> PyResult<&'py PyDict> {
    let py_outputs = PyDict::new(py);
    for (key, output) in outputs {
        match output {
            groggy::algorithms::AlgorithmOutput::GraphView(inner) => {
                py_outputs.set_item(
                    key,
                    Py::new(py, crate::ffi::subgraphs::view::PyGraphView { inner })?,
                )?;
            }
            groggy::algorithms::AlgorithmOutput::Table(table) => {
                py_outputs.set_item(
                    key,
                    Py::new(
                        py,
                        crate::ffi::storage::table::PyBaseTable::from_table((*table).clone()),
                    )?,
                )?;
            }
            groggy::algorithms::AlgorithmOutput::Histogram(counts) => {
                py_outputs.set_item(key, counts)?;
            }
            groggy::algorithms::AlgorithmOutput::NodeAttributes(values)
            | groggy::algorithms::AlgorithmOutput::EdgeAttributes(values) => {
                let rows = PyList::empty(py);
                for (id, value) in values {
                    rows.append((
                        id,
                        crate::ffi::utils::attr_value_to_python_value(py, &value)?,
                    ))?;
                }
                py_outputs.set_item(key, rows)?;
            }
            groggy::algorithms::AlgorithmOutput::NodeIntegers(values) => {
                py_outputs.set_item(key, values)?;
            }
            groggy::algorithms::AlgorithmOutput::NodeScores(scores) => {
                py_outputs.set_item(key, scores)?;
            }
            groggy::algorithms::AlgorithmOutput::Components(components) => {
                let py_components = PyList::empty(py);
                for component in components {
                    let py_nodes = PyList::empty(py);
                    for node in component {
                        py_nodes.append(node)?;
                    }
                    py_components.append(py_nodes)?;
                }
                py_outputs.set_item(key, py_components)?;
            }
        }
    }
    Ok(py_outputs)
}

/// Execute owned native preparation without the GIL; durable acceptance stays
/// on the creator thread. All semantic dispatch lives in the Rust core.
#[pyfunction]
#[pyo3(name = "run_durable_pipeline", signature = (handle, store, selected = None, *, schema = None))]
pub fn py_run_durable_pipeline(
    py: Python<'_>,
    handle: &PyPipelineHandle,
    store: &mut super::durable::PyDurableGraph,
    selected: Option<&crate::ffi::subgraphs::view::PyGraphView>,
    schema: Option<&PyDict>,
) -> PyResult<(crate::ffi::subgraphs::view::PyGraphView, PyObject)> {
    let (pipeline, build_time) = {
        let guard = registry()
            .lock()
            .map_err(|_| PyRuntimeError::new_err("pipeline registry poisoned"))?;
        let entry = guard
            .get(&handle.handle_id)
            .ok_or_else(|| PyRuntimeError::new_err("invalid pipeline handle"))?;
        (Arc::clone(&entry.pipeline), entry.build_time_seconds)
    };
    let selected = match selected {
        Some(view) => view.inner.clone(),
        None => store
            .core()?
            .read_view()
            .map_err(crate::ffi::utils::graph_error_to_py_err)?,
    };
    let schema = schema.map(super::graph::parse_schema).transpose()?;
    let plan = pipeline
        .prepare_durable(store.core()?, &selected)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let started = Instant::now();
    let (prepared, mut context) = py.allow_threads(move || {
        let mut context = groggy::algorithms::Context::new();
        let prepared = plan.execute(&mut context);
        (prepared, context)
    });
    let prepared = prepared.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let result = match schema.as_ref() {
        Some(schema) => prepared.accept_with_schema(store.core_mut()?, schema),
        None => prepared.accept(store.core_mut()?),
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let profile = PyDict::new(py);
    profile.set_item("build_time", build_time)?;
    profile.set_item("run_time", started.elapsed().as_secs_f64())?;
    profile.set_item("atomic", true)?;
    profile.set_item("persist_results", true)?;
    profile.set_item("outputs", outputs_to_python(py, context.take_outputs())?)?;
    Ok((
        crate::ffi::subgraphs::view::PyGraphView { inner: result },
        profile.into(),
    ))
}

#[pyfunction]
#[pyo3(name = "run_pipeline", signature = (handle, subgraph, *, persist_results = true, atomic = false))]
pub fn py_run_pipeline(
    py: Python,
    handle: &PyPipelineHandle,
    subgraph: &crate::ffi::subgraphs::subgraph::PySubgraph,
    persist_results: bool,
    atomic: bool,
) -> PyResult<(crate::ffi::subgraphs::subgraph::PySubgraph, PyObject)> {
    let total_start = Instant::now();

    // Get the pipeline from registry
    let (pipeline, build_time_seconds) = {
        let registry_guard = registry().lock().unwrap();
        let entry = registry_guard
            .get(&handle.handle_id)
            .ok_or_else(|| PyRuntimeError::new_err("invalid pipeline handle"))?;
        (Arc::clone(&entry.pipeline), entry.build_time_seconds)
    };

    // Clone the inner subgraph for processing
    let clone_start = Instant::now();
    let subgraph_inner = subgraph.inner.clone();
    let clone_elapsed = clone_start.elapsed();

    let context_start = Instant::now();
    // Shared ownership is Send, but live borrowing remains creator-thread bound.
    // Keep this connected pipeline on its owner; detached read plans retain their
    // separately certified GIL-release paths. Safe destruction does not authorize
    // concurrent mutation or general pipeline scheduling on worker threads.

    let mut context = groggy::algorithms::Context::new();
    context.set_persist_results(persist_results);
    let context_elapsed = context_start.elapsed();

    let run_start = Instant::now();
    let result = if atomic {
        pipeline.run_atomic_properties(&mut context, subgraph_inner)
    } else {
        pipeline.run(&mut context, subgraph_inner)
    }
    .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let run_elapsed = run_start.elapsed();
    let run_time_seconds = run_elapsed.as_secs_f64();

    let post_run_start = Instant::now();

    let timers = context.timer_snapshot();
    let py_timers = PyDict::new(py);
    for (key, duration) in timers {
        py_timers.set_item(key, duration.as_secs_f64())?;
    }

    let call_counters = context.call_counter_snapshot();
    let py_calls = PyDict::new(py);
    for (key, counter) in call_counters {
        let sub = PyDict::new(py);
        sub.set_item("count", counter.count())?;
        sub.set_item("total", counter.total_duration().as_secs_f64())?;
        if let Some(avg) = counter.avg_duration() {
            sub.set_item("avg", avg.as_secs_f64())?;
        }
        py_calls.set_item(key, sub)?;
    }

    let stats_map = context.stat_snapshot();
    let py_stats = PyDict::new(py);
    for (key, value) in stats_map {
        py_stats.set_item(key, value)?;
    }

    let stats = PyDict::new(py);
    stats.set_item("build_time", build_time_seconds)?;
    stats.set_item("run_time", run_time_seconds)?;
    stats.set_item("timers", py_timers)?;
    stats.set_item("call_counters", py_calls)?;
    stats.set_item("stats", py_stats)?;
    stats.set_item("subgraph_clone_time", clone_elapsed.as_secs_f64())?;
    stats.set_item("persist_results", persist_results)?;
    stats.set_item("atomic", atomic)?;

    let py_outputs = outputs_to_python(py, context.take_outputs())?;
    stats.set_item("outputs", py_outputs)?;

    let py_subgraph = crate::ffi::subgraphs::subgraph::PySubgraph::from_core_subgraph(result)?;
    let post_run_elapsed = post_run_start.elapsed();

    let total_elapsed = total_start.elapsed();
    let total_secs = total_elapsed.as_secs_f64();
    let clone_secs = clone_elapsed.as_secs_f64();
    let context_secs = context_elapsed.as_secs_f64();
    let outputs_secs = post_run_elapsed.as_secs_f64();
    let overhead_secs =
        (total_secs - clone_secs - context_secs - run_time_seconds - outputs_secs).max(0.0);

    let ffi_timers = PyDict::new(py);
    ffi_timers.set_item("ffi.total", total_secs)?;
    ffi_timers.set_item("ffi.clone_subgraph", clone_secs)?;
    ffi_timers.set_item("ffi.context_setup", context_secs)?;
    ffi_timers.set_item("ffi.pipeline_run", run_time_seconds)?;
    ffi_timers.set_item("ffi.outputs_marshalling", outputs_secs)?;
    ffi_timers.set_item("ffi.overhead_misc", overhead_secs)?;
    stats.set_item("ffi_timers", ffi_timers)?;

    Ok((py_subgraph, stats.into()))
}

#[pyfunction]
#[pyo3(name = "run_durable_sample_pipeline", signature = (handle, store, selected = None, *, schema = None))]
pub fn py_run_durable_sample_pipeline(
    py: Python<'_>,
    handle: &PySamplePipelineHandle,
    store: &mut super::durable::PyDurableGraph,
    selected: Option<&crate::ffi::subgraphs::view::PyGraphView>,
    schema: Option<&PyDict>,
) -> PyResult<(Vec<crate::ffi::subgraphs::view::PyGraphView>, PyObject)> {
    let (pipeline, build_time) = {
        let guard = sample_registry()
            .lock()
            .map_err(|_| PyRuntimeError::new_err("sample pipeline registry poisoned"))?;
        let entry = guard
            .get(&handle.handle_id)
            .ok_or_else(|| PyRuntimeError::new_err("invalid sample pipeline handle"))?;
        (Arc::clone(&entry.pipeline), entry.build_time_seconds)
    };
    let selected = match selected {
        Some(view) => view.inner.clone(),
        None => store
            .core()?
            .read_view()
            .map_err(crate::ffi::utils::graph_error_to_py_err)?,
    };
    let schema = schema.map(super::graph::parse_schema).transpose()?;
    let plan = pipeline
        .prepare_durable(store.core()?, &selected)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let started = Instant::now();
    let (prepared, mut context) = py.allow_threads(move || {
        let mut context = groggy::algorithms::Context::new();
        let prepared = plan.execute(&mut context);
        (prepared, context)
    });
    let prepared = prepared.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let samples = match schema.as_ref() {
        Some(schema) => prepared.accept_with_schema(store.core_mut()?, schema),
        None => prepared.accept(store.core_mut()?),
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let profile = PyDict::new(py);
    profile.set_item("build_time", build_time)?;
    profile.set_item("run_time", started.elapsed().as_secs_f64())?;
    profile.set_item("atomic", true)?;
    profile.set_item("persist_results", true)?;
    profile.set_item("outputs", outputs_to_python(py, context.take_outputs())?)?;
    Ok((
        samples
            .into_iter()
            .map(|inner| crate::ffi::subgraphs::view::PyGraphView { inner })
            .collect(),
        profile.into(),
    ))
}

#[pyfunction]
#[pyo3(name = "run_sample_pipeline", signature = (handle, subgraph))]
pub fn py_run_sample_pipeline(
    py: Python,
    handle: &PySamplePipelineHandle,
    subgraph: &crate::ffi::subgraphs::subgraph::PySubgraph,
) -> PyResult<crate::ffi::storage::subgraph_array::PySubgraphArray> {
    let pipeline = {
        let registry_guard = sample_registry().lock().unwrap();
        let entry = registry_guard
            .get(&handle.handle_id)
            .ok_or_else(|| PyRuntimeError::new_err("invalid sample pipeline handle"))?;
        Arc::clone(&entry.pipeline)
    };

    let mut ctx = groggy::algorithms::Context::new();
    let subgraphs = pipeline
        .run(
            &mut ctx,
            subgraph
                .inner
                .execution_scope(true)
                .map_err(crate::ffi::utils::graph_error_to_py_err)?,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let py_subgraphs = subgraphs
        .into_iter()
        .map(crate::ffi::subgraphs::subgraph::PySubgraph::from_core_subgraph)
        .collect::<PyResult<Vec<_>>>()?;
    Ok(crate::ffi::storage::subgraph_array::PySubgraphArray::new(
        py_subgraphs,
    ))
}

#[pyfunction]
#[pyo3(name = "get_pipeline_context_info")]
pub fn py_get_pipeline_context_info() -> PyResult<HashMap<String, PyAttrValue>> {
    // Return information about pipeline execution capabilities
    let mut info = HashMap::new();

    info.insert(
        "supports_gil_release".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Bool(false)),
    );
    info.insert(
        "reason".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Text(
            "Connected pipeline execution retains creator-thread graph access. \
             Detached read plans have separately supported GIL-release paths."
                .to_string(),
        )),
    );
    info.insert(
        "incremental_updates".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Bool(true)),
    );
    info.insert(
        "bulk_attribute_optimization".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Bool(true)),
    );

    Ok(info)
}

#[pyfunction]
#[pyo3(name = "drop_pipeline")]
pub fn py_drop_pipeline(handle: &PyPipelineHandle) {
    registry().lock().unwrap().remove(&handle.handle_id);
}

#[pyfunction]
#[pyo3(name = "drop_sample_pipeline")]
pub fn py_drop_sample_pipeline(handle: &PySamplePipelineHandle) {
    sample_registry().lock().unwrap().remove(&handle.handle_id);
}

#[pyfunction]
#[pyo3(name = "get_algorithm_metadata")]
pub fn py_get_algorithm_metadata(algorithm_id: &str) -> PyResult<HashMap<String, PyAttrValue>> {
    groggy::algorithms::ensure_algorithms_registered();
    let registry = groggy::algorithms::global_registry();

    let metadata = registry.metadata(algorithm_id).ok_or_else(|| {
        PyRuntimeError::new_err(format!("Algorithm '{}' not found", algorithm_id))
    })?;

    let mut map = HashMap::new();
    map.insert(
        "id".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Text(metadata.id)),
    );
    map.insert(
        "name".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Text(metadata.name)),
    );
    map.insert(
        "description".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Text(metadata.description)),
    );
    map.insert(
        "version".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Text(metadata.version)),
    );
    map.insert(
        "supports_cancellation".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Bool(
            metadata.supports_cancellation,
        )),
    );
    map.insert(
        "cost_hint".to_string(),
        PyAttrValue::new(groggy::types::AttrValue::Text(format!(
            "{:?}",
            metadata.cost_hint
        ))),
    );

    // Return structured parameter metadata
    if !metadata.parameters.is_empty() {
        // Build a JSON representation of parameters manually
        let params_json_parts: Vec<String> = metadata
            .parameters
            .iter()
            .map(|param| {
                let mut fields = vec![
                    format!(r#""name":"{}""#, param.name),
                    format!(
                        r#""description":"{}""#,
                        param.description.replace('"', r#"\""#)
                    ),
                    format!(r#""type":"{}""#, format!("{:?}", param.value_type)),
                    format!(r#""required":{}"#, param.required),
                ];

                // Include default value if present
                if let Some(ref default) = param.default_value {
                    let default_text = match default {
                        groggy::algorithms::AlgorithmParamValue::Int(i) => i.to_string(),
                        groggy::algorithms::AlgorithmParamValue::Float(f) => f.to_string(),
                        groggy::algorithms::AlgorithmParamValue::Bool(b) => b.to_string(),
                        groggy::algorithms::AlgorithmParamValue::Text(s) => {
                            format!(r#""{}""#, s.replace('"', r#"\""#))
                        }
                        groggy::algorithms::AlgorithmParamValue::IntList(v) => format!("{:?}", v),
                        groggy::algorithms::AlgorithmParamValue::FloatList(v) => format!("{:?}", v),
                        groggy::algorithms::AlgorithmParamValue::BoolList(v) => format!("{:?}", v),
                        groggy::algorithms::AlgorithmParamValue::TextList(v) => format!("{:?}", v),
                        groggy::algorithms::AlgorithmParamValue::Json(v) => v.to_string(),
                        groggy::algorithms::AlgorithmParamValue::None => "null".to_string(),
                    };
                    fields.push(format!(r#""default":{}"#, default_text));
                }

                format!("{{{}}}", fields.join(","))
            })
            .collect();

        let params_json = format!("[{}]", params_json_parts.join(","));
        map.insert(
            "parameters".to_string(),
            PyAttrValue::new(groggy::types::AttrValue::Text(params_json)),
        );
    }

    Ok(map)
}

#[pyfunction]
#[pyo3(name = "validate_algorithm_params")]
pub fn py_validate_algorithm_params(algorithm_id: &str, params: &PyAny) -> PyResult<Vec<String>> {
    let params = algorithm_params_from_python(params)?;
    groggy::algorithms::ensure_algorithms_registered();
    let registry = groggy::algorithms::global_registry();

    let metadata = registry.metadata(algorithm_id).ok_or_else(|| {
        PyRuntimeError::new_err(format!("Algorithm '{}' not found", algorithm_id))
    })?;

    let mut errors = Vec::new();

    // Check for missing required parameters
    for param_meta in &metadata.parameters {
        if param_meta.required && !params.contains_key(&param_meta.name) {
            errors.push(format!(
                "Missing required parameter '{}' (type: {:?})",
                param_meta.name, param_meta.value_type
            ));
        }
    }

    // Check for unknown parameters
    let valid_param_names: std::collections::HashSet<String> =
        metadata.parameters.iter().map(|p| p.name.clone()).collect();

    for param_name in params.keys() {
        if !valid_param_names.contains(param_name) {
            errors.push(format!("Unknown parameter '{}'", param_name));
        }
    }

    // Type validation (basic)
    for param_meta in &metadata.parameters {
        if let Some(value) = params.get(&param_meta.name) {
            use groggy::algorithms::{AlgorithmParamValue as Param, ParameterType as Kind};
            // Match Rust AlgorithmParams::get_float numeric widening; bool stays distinct.
            let type_matches = matches!(
                (&param_meta.value_type, value),
                (Kind::Int, Param::Int(_))
                    | (Kind::Float, Param::Float(_) | Param::Int(_))
                    | (Kind::Bool, Param::Bool(_))
                    | (Kind::Text, Param::Text(_))
                    | (Kind::IntList, Param::IntList(_))
                    | (Kind::FloatList, Param::FloatList(_))
                    | (Kind::BoolList, Param::BoolList(_))
                    | (Kind::TextList, Param::TextList(_))
                    | (Kind::Json, Param::Json(_))
            );
            let actual_kind = match value {
                Param::Int(_) => "Int",
                Param::Float(_) => "Float",
                Param::Bool(_) => "Bool",
                Param::Text(_) => "Text",
                Param::IntList(_) => "IntList",
                Param::FloatList(_) => "FloatList",
                Param::BoolList(_) => "BoolList",
                Param::TextList(_) => "TextList",
                Param::Json(_) => "Json",
                Param::None => "None",
            };

            if !type_matches {
                errors.push(format!(
                    "Parameter '{}' has wrong type: expected {:?}, got {:?}",
                    param_meta.name, param_meta.value_type, actual_kind
                ));
            }
        }
    }

    Ok(errors)
}

#[pyfunction]
#[pyo3(name = "list_algorithm_categories")]
pub fn py_list_algorithm_categories() -> PyResult<HashMap<String, Vec<String>>> {
    groggy::algorithms::ensure_algorithms_registered();
    let registry = groggy::algorithms::global_registry();

    let mut categories: HashMap<String, Vec<String>> = HashMap::new();

    for metadata in registry.list() {
        // Extract category from algorithm ID (e.g., "centrality.pagerank" -> "centrality")
        let parts: Vec<&str> = metadata.id.split('.').collect();
        if parts.len() >= 2 {
            let category = parts[0].to_string();
            categories
                .entry(category)
                .or_default()
                .push(metadata.id.clone());
        } else {
            // Uncategorized algorithms go into "other"
            categories
                .entry("other".to_string())
                .or_default()
                .push(metadata.id.clone());
        }
    }

    Ok(categories)
}

#[pyfunction]
#[pyo3(name = "list_algorithms")]
pub fn py_list_algorithms() -> PyResult<Vec<HashMap<String, PyAttrValue>>> {
    groggy::algorithms::ensure_algorithms_registered();
    let registry = groggy::algorithms::global_registry();
    let mut result = Vec::new();
    for metadata in registry.list() {
        let mut map = HashMap::new();
        map.insert(
            "id".to_string(),
            PyAttrValue::new(groggy::types::AttrValue::Text(metadata.id.to_string())),
        );
        map.insert(
            "name".to_string(),
            PyAttrValue::new(groggy::types::AttrValue::Text(metadata.name.to_string())),
        );
        map.insert(
            "description".to_string(),
            PyAttrValue::new(groggy::types::AttrValue::Text(
                metadata.description.to_string(),
            )),
        );
        map.insert(
            "version".to_string(),
            PyAttrValue::new(groggy::types::AttrValue::Text(metadata.version.to_string())),
        );
        map.insert(
            "supports_cancellation".to_string(),
            PyAttrValue::new(groggy::types::AttrValue::Bool(
                metadata.supports_cancellation,
            )),
        );

        if !metadata.parameters.is_empty() {
            let params_text = metadata
                .parameters
                .iter()
                .map(|param| {
                    format!(
                        "{}:{:?} ({}required)",
                        param.name,
                        param.value_type,
                        if param.required { "" } else { "not " }
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            map.insert(
                "parameters".to_string(),
                PyAttrValue::new(groggy::types::AttrValue::Text(params_text)),
            );
        }
        result.push(map);
    }
    Ok(result)
}

#[pymodule]
pub fn pipeline(_py: Python<'_>, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyPipelineHandle>()?;
    m.add_class::<PySamplePipelineHandle>()?;
    m.add_function(wrap_pyfunction!(py_build_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_run_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_run_durable_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_drop_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_sample_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_run_sample_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_run_durable_sample_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_drop_sample_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(py_list_algorithms, m)?)?;
    m.add_function(wrap_pyfunction!(py_get_algorithm_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_algorithm_params, m)?)?;
    m.add_function(wrap_pyfunction!(py_list_algorithm_categories, m)?)?;
    m.add_function(wrap_pyfunction!(py_get_pipeline_context_info, m)?)?;
    Ok(())
}
