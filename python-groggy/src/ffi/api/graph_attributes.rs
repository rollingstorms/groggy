//! Graph Attribute Operations - Clean 12-Method Interface
//!
//! Simple, structured attribute operations with pure delegation to core.

use crate::ffi::storage::array::PyBaseArray;
// use crate::ffi::storage::table::PyBaseTable; // Temporarily disabled
use crate::ffi::utils::{graph_error_to_py_err, python_value_to_attr_value};
use groggy::{AttrName, AttrValue, EdgeId, NodeId};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3::PyObject;
use std::collections::HashMap;

/// Partially decoded input retained only for read-only validation and diagnostics.
struct ParsedAttributeColumn<T> {
    values: Vec<(T, AttrValue)>,
    positions: Vec<usize>,
    errors: Vec<String>,
}

/// Clean attribute operations - 12 essential methods only
/// Immutable attribute access (getters/utilities)
pub struct PyGraphAttr {
    pub graph: std::sync::Arc<groggy::ownership::OwnerCell<groggy::Graph>>,
}

impl PyGraphAttr {
    pub fn new(graph: std::sync::Arc<groggy::ownership::OwnerCell<groggy::Graph>>) -> Self {
        Self { graph }
    }

    // === FOUR CORE GETTERS ===

    pub fn get_node_attr(
        &self,
        py: Python,
        node: NodeId,
        attr: String,
        default: Option<&PyAny>,
    ) -> PyResult<PyObject> {
        match self.graph.borrow().get_node_attr(node, &attr) {
            Ok(Some(attr_value)) => crate::ffi::utils::attr_value_to_python_value(py, &attr_value),
            Ok(None) => {
                if let Some(default_val) = default {
                    Ok(default_val.to_object(py))
                } else {
                    Ok(py.None())
                }
            }
            Err(e) => Err(graph_error_to_py_err(e)),
        }
    }

    pub fn get_node_attrs(
        &self,
        py: Python,
        nodes: Vec<NodeId>,
        attrs: Vec<AttrName>,
    ) -> PyResult<PyObject> {
        let result = self
            .graph
            .borrow()
            .get_node_attrs_bulk(nodes, attrs)
            .map_err(graph_error_to_py_err)?;
        let py_dict = PyDict::new(py);
        for (node_id, node_attrs) in result {
            let node_dict = PyDict::new(py);
            for (attr_name, attr_value) in node_attrs {
                let py_value = crate::ffi::utils::attr_value_to_python_value(py, &attr_value)?;
                node_dict.set_item(attr_name, py_value)?;
            }
            py_dict.set_item(node_id, node_dict)?;
        }
        Ok(py_dict.to_object(py))
    }

    pub fn get_edge_attr(
        &self,
        py: Python,
        edge: EdgeId,
        attr: String,
        default: Option<&PyAny>,
    ) -> PyResult<PyObject> {
        match self.graph.borrow().get_edge_attr(edge, &attr) {
            Ok(Some(attr_value)) => crate::ffi::utils::attr_value_to_python_value(py, &attr_value),
            Ok(None) => {
                if let Some(default_val) = default {
                    Ok(default_val.to_object(py))
                } else {
                    Ok(py.None())
                }
            }
            Err(e) => Err(graph_error_to_py_err(e)),
        }
    }

    pub fn get_edge_attrs(
        &self,
        py: Python,
        edges: Vec<EdgeId>,
        attrs: Vec<String>,
    ) -> PyResult<PyObject> {
        let result = self
            .graph
            .borrow()
            .get_edge_attrs_bulk(edges, attrs)
            .map_err(graph_error_to_py_err)?;
        let py_dict = PyDict::new(py);
        for (edge_id, edge_attrs) in result {
            let edge_dict = PyDict::new(py);
            for (attr_name, attr_value) in edge_attrs {
                let py_value = crate::ffi::utils::attr_value_to_python_value(py, &attr_value)?;
                edge_dict.set_item(attr_name, py_value)?;
            }
            py_dict.set_item(edge_id, edge_dict)?;
        }
        Ok(py_dict.to_object(py))
    }

    // === FOUR UTILITY METHODS ===

    pub fn has_node_attribute(&self, _py: Python, node_id: NodeId, attr_name: &str) -> bool {
        self.graph
            .borrow()
            .get_node_attr(node_id, &attr_name.to_string())
            .map(|opt| opt.is_some())
            .unwrap_or(false)
    }

    pub fn has_edge_attribute(&self, _py: Python, edge_id: EdgeId, attr_name: &str) -> bool {
        self.graph
            .borrow()
            .get_edge_attr(edge_id, &attr_name.to_string())
            .map(|opt| opt.is_some())
            .unwrap_or(false)
    }

    pub fn node_attribute_keys(&self, _py: Python, node_id: NodeId) -> Vec<String> {
        self.graph
            .borrow()
            .get_node_attrs(node_id)
            .map(|attrs| attrs.keys().cloned().collect())
            .unwrap_or_else(|_| vec![])
    }

    pub fn edge_attribute_keys(&self, _py: Python, edge_id: EdgeId) -> Vec<String> {
        self.graph
            .borrow()
            .get_edge_attrs(edge_id)
            .map(|attrs| attrs.keys().cloned().collect())
            .unwrap_or_else(|_| vec![])
    }
}

/// Mutable attribute access (setters)
pub struct PyGraphAttrMut {
    pub graph: std::sync::Arc<groggy::ownership::OwnerCell<groggy::Graph>>,
}

impl PyGraphAttrMut {
    pub fn new(graph: std::sync::Arc<groggy::ownership::OwnerCell<groggy::Graph>>) -> Self {
        Self { graph }
    }

    pub fn set_node_attr(
        &mut self,
        _py: Python,
        node: NodeId,
        attr: String,
        value: &PyAny,
    ) -> PyResult<()> {
        let attr_value = python_value_to_attr_value(value)?;
        self.graph
            .borrow_mut()
            .set_node_attr(node, attr, attr_value)
            .map_err(graph_error_to_py_err)
    }

    pub fn set_node_attrs(&mut self, py: Python, attrs_dict: &PyDict) -> PyResult<()> {
        let standardized_attrs = self.parse_node_attrs(py, attrs_dict)?;
        self.graph
            .borrow_mut()
            .set_node_attrs(standardized_attrs)
            .map_err(graph_error_to_py_err)
    }

    pub fn set_edge_attr(
        &mut self,
        _py: Python,
        edge: EdgeId,
        attr: String,
        value: &PyAny,
    ) -> PyResult<()> {
        let attr_value = python_value_to_attr_value(value)?;
        self.graph
            .borrow_mut()
            .set_edge_attr(edge, attr, attr_value)
            .map_err(graph_error_to_py_err)
    }

    pub fn set_edge_attrs(&mut self, py: Python, attrs_dict: &PyDict) -> PyResult<()> {
        let standardized_attrs = self.parse_edge_attrs(py, attrs_dict)?;
        self.graph
            .borrow_mut()
            .set_edge_attrs(standardized_attrs)
            .map_err(graph_error_to_py_err)
    }

    /// Decode supported Python forms once; the native caller owns write validation.
    pub(crate) fn parse_node_attrs(
        &self,
        py: Python,
        attrs_dict: &PyDict,
    ) -> PyResult<HashMap<AttrName, Vec<(NodeId, AttrValue)>>> {
        self.normalize_attrs_format(py, attrs_dict, true, |values, positions| {
            self.graph
                .borrow()
                .validate_node_attrs(values, Some(positions))
        })
    }

    /// Edge counterpart, retaining the shared parser's malformed-input diagnostics.
    pub(crate) fn parse_edge_attrs(
        &self,
        py: Python,
        attrs_dict: &PyDict,
    ) -> PyResult<HashMap<AttrName, Vec<(EdgeId, AttrValue)>>> {
        self.normalize_attrs_format(py, attrs_dict, false, |values, positions| {
            self.graph
                .borrow()
                .validate_edge_attrs(values, Some(positions))
        })
    }

    // === FORMAT DETECTION AND NORMALIZATION ===

    /// Intelligently detect and normalize various bulk attribute formats
    ///
    /// Supports multiple input formats:
    /// 1. Node-centric: {"attr": {node_id: value, node_id: value}}
    /// 2. Column-centric: {"attr": {"nodes": [node_ids], "values": [values]}}
    /// 3. GraphArray: {"attr": GraphArray([values])} (with matching node order)
    /// 4. GraphTable: GraphTable with node_id column + attribute columns
    fn normalize_attrs_format<T>(
        &self,
        py: Python,
        attrs_dict: &PyDict,
        is_nodes: bool,
        validate: impl FnOnce(
            &HashMap<String, Vec<(T, AttrValue)>>,
            &HashMap<String, Vec<usize>>,
        ) -> Result<(), groggy::GraphError>,
    ) -> PyResult<HashMap<String, Vec<(T, AttrValue)>>>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        let mut normalized_attrs: HashMap<String, Vec<(T, AttrValue)>> = HashMap::new();

        let mut errors = Vec::new();
        let mut input_positions = HashMap::new();
        for (position, (attr_name_py, attr_data_py)) in attrs_dict.iter().enumerate() {
            match attr_name_py.extract::<String>() {
                Ok(name) => match self.parse_attribute_format::<T>(py, attr_data_py, is_nodes) {
                    Ok(parsed) => {
                        errors.extend(
                            parsed
                                .errors
                                .into_iter()
                                .map(|error| format!("{name}: {error}")),
                        );
                        input_positions.insert(name.clone(), parsed.positions);
                        normalized_attrs.insert(name, parsed.values);
                    }
                    Err(error) => errors.push(format!("{name}: {error}")),
                },
                Err(error) => errors.push(format!("attribute[{position}].name: {error}")),
            }
        }
        if !errors.is_empty() {
            // Include semantic failures from decodable targets in the rejected call.
            // Successful input is validated once by the core writer instead.
            if let Err(error) = validate(&normalized_attrs, &input_positions) {
                errors.push(error.to_string());
            }
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid bulk attribute input: {}",
                errors.join("; ")
            )));
        }

        Ok(normalized_attrs)
    }

    /// Parse a single attribute's data from any supported format
    fn parse_attribute_format<T>(
        &self,
        py: Python,
        attr_data: &PyAny,
        is_nodes: bool,
    ) -> PyResult<ParsedAttributeColumn<T>>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        // Format 1: Node-centric dict {node_id: value, node_id: value}
        if let Ok(node_dict) = attr_data.extract::<&PyDict>() {
            // Check if it looks like column-centric format {"nodes": [...], "values": [...]}
            if node_dict.contains("nodes")? && node_dict.contains("values")? {
                return self.parse_column_centric_format::<T>(py, node_dict);
            }
            // Otherwise treat as node-centric format
            return self.parse_node_centric_format::<T>(py, node_dict);
        }

        // Format 3: BaseArray
        if let Ok(base_array) = attr_data.extract::<PyRef<PyBaseArray>>() {
            return self
                .parse_base_array_format::<T>(py, &base_array, is_nodes)
                .map(|values| {
                    let positions = (0..values.len()).collect();
                    ParsedAttributeColumn {
                        values,
                        positions,
                        errors: Vec::new(),
                    }
                });
        }

        // Format 4: GraphTable - Temporarily disabled
        // if let Ok(graph_table) = attr_data.extract::<PyRef<PyGraphTable>>() {
        //     return self.parse_graph_table_format::<T>(py, &graph_table, is_nodes);
        // }

        Err(pyo3::exceptions::PyTypeError::new_err(
            format!(
                "Unsupported attribute format. Expected: dict {{id: value}}, dict {{\"nodes\": [...], \"values\": [...]}}, BaseArray, or BaseTable. Got: {}",
                attr_data.get_type().name()?
            )
        ))
    }

    /// Parse node-centric format: {node_id: value, node_id: value}  
    fn parse_node_centric_format<T>(
        &self,
        py: Python,
        node_dict: &PyDict,
    ) -> PyResult<ParsedAttributeColumn<T>>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        let mut attr_values = Vec::new();
        let mut positions = Vec::new();
        let mut errors = Vec::new();
        for (position, (id_py, value_py)) in node_dict.iter().enumerate() {
            let id = self.extract_entity_id::<T>(py, id_py);
            let value = python_value_to_attr_value(value_py);
            match id {
                Ok(id) => {
                    positions.push(position);
                    match value {
                        Ok(value) => attr_values.push((id, value)),
                        Err(error) => {
                            errors.push(format!("[{position}].value: {error}"));
                            // Used only by read-only validation; errors prohibit the write.
                            attr_values.push((id, AttrValue::Null));
                        }
                    }
                }
                Err(error) => {
                    errors.push(format!("[{position}].id: {error}"));
                    if let Err(error) = value {
                        errors.push(format!("[{position}].value: {error}"));
                    }
                }
            }
        }
        Ok(ParsedAttributeColumn {
            values: attr_values,
            positions,
            errors,
        })
    }

    /// Parse column-centric format: {"nodes": [node_ids], "values": [values]}
    fn parse_column_centric_format<T>(
        &self,
        py: Python,
        data_dict: &PyDict,
    ) -> PyResult<ParsedAttributeColumn<T>>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        let ids_list = data_dict.get_item("nodes")?.ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err("Missing 'nodes' key in column-centric format")
        })?;
        let values_list = data_dict.get_item("values")?.ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err("Missing 'values' key in column-centric format")
        })?;

        let ids_objects: Vec<PyObject> = ids_list.extract()?;
        let values: &PyList = values_list.extract()?;

        if ids_objects.len() != values.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Length mismatch: {} nodes vs {} values",
                ids_objects.len(),
                values.len()
            )));
        }

        let mut attr_values = Vec::new();
        let mut positions = Vec::new();
        let mut errors = Vec::new();
        for (position, (id_obj, value_py)) in ids_objects.iter().zip(values.iter()).enumerate() {
            let id = self.extract_entity_id::<T>(py, id_obj.as_ref(py));
            let value = python_value_to_attr_value(value_py);
            match id {
                Ok(id) => {
                    positions.push(position);
                    match value {
                        Ok(value) => attr_values.push((id, value)),
                        Err(error) => {
                            errors.push(format!("[{position}].value: {error}"));
                            // Used only by read-only validation; errors prohibit the write.
                            attr_values.push((id, AttrValue::Null));
                        }
                    }
                }
                Err(error) => {
                    errors.push(format!("[{position}].id: {error}"));
                    if let Err(error) = value {
                        errors.push(format!("[{position}].value: {error}"));
                    }
                }
            }
        }
        Ok(ParsedAttributeColumn {
            values: attr_values,
            positions,
            errors,
        })
    }

    /// Parse BaseArray format: values correspond to graph order
    /// Note: Complex type conversion deferred to next phase
    fn parse_base_array_format<T>(
        &self,
        _py: Python,
        _base_array: &PyRef<PyBaseArray>,
        is_nodes: bool,
    ) -> PyResult<Vec<(T, AttrValue)>>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        // BaseArray support requires complex type conversion between NodeId/EdgeId and T
        // This will be implemented in the next phase once we have proper type mappings
        Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "BaseArray format for {} not yet implemented - complex type conversion needed",
            if is_nodes { "nodes" } else { "edges" }
        )))
    }

    // Parse GraphTable format: table with id column + attribute columns
    /*
    fn parse_graph_table_format<T>(
        &self,
        _py: Python,
        _graph_table: &PyRef<PyGraphTable>,
        _is_nodes: bool,
    ) -> PyResult<Vec<(T, AttrValue)>>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        // GraphTable support will be implemented in the next phase
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "GraphTable format support coming in next phase",
        ))
    }
    */
}

impl PyGraphAttrMut {
    fn extract_entity_id<T>(&self, py: Python, id_py: &PyAny) -> PyResult<T>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        if let Ok(id) = id_py.extract::<T>() {
            return Ok(id);
        }

        if let Ok(int_id) = id_py.extract::<i64>() {
            return self.convert_int_to_target::<T>(py, int_id);
        }

        if let Ok(float_id) = id_py.extract::<f64>() {
            if float_id.fract().abs() <= f64::EPSILON {
                return self.convert_int_to_target::<T>(py, float_id as i64);
            }
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "ID value {} must be an integer-compatible float",
                float_id
            )));
        }

        if let Ok(str_id) = id_py.extract::<String>() {
            if let Ok(parsed_int) = str_id.parse::<i64>() {
                return self.convert_int_to_target::<T>(py, parsed_int);
            }
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot parse string key '{}' as integer",
                str_id
            )));
        }

        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "Key type '{}' cannot be converted to ID type",
            id_py.get_type().name()?
        )))
    }

    fn convert_int_to_target<T>(&self, py: Python, int_id: i64) -> PyResult<T>
    where
        T: for<'py> FromPyObject<'py> + Copy + std::fmt::Display,
    {
        if int_id < 0 {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "ID value {} must be non-negative",
                int_id
            )));
        }

        let py_int = int_id.to_object(py);
        py_int.extract::<T>(py).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot convert integer key '{}' to expected ID type",
                int_id
            ))
        })
    }
}
