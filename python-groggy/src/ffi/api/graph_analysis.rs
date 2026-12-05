//! Graph Analysis Operations - Internal Helper Class
//!
//! PyGraphAnalysis helper class that handles all graph analysis operations.

use crate::ffi::storage::array::PyBaseArray;
use crate::ffi::storage::num_array::PyNumArray;
use crate::ffi::storage::table::PyBaseTable;
use crate::ffi::subgraphs::neighborhood::PyNeighborhoodArray;
use crate::ffi::utils::graph_error_to_py_err;
use groggy::subgraphs::{NeighborhoodResult, NeighborhoodSubgraph};
use groggy::traits::{NeighborhoodOperations, SubgraphOperations};
use groggy::{AttrName, GraphError, NodeId};
use pyo3::prelude::*;
use pyo3::types::PyList;

use super::graph::PyGraph;

/// Internal helper for graph analysis operations (not exposed to Python)
pub struct PyGraphAnalysis {
    pub graph: Py<PyGraph>,
}

impl PyGraphAnalysis {
    /// Create new PyGraphAnalysis instance
    pub fn new(graph: Py<PyGraph>) -> PyResult<PyGraphAnalysis> {
        Ok(PyGraphAnalysis { graph })
    }
    fn checked_node_id(row: usize, id: i64) -> PyResult<NodeId> {
        NodeId::try_from(id).map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "nodes[{row}] must be a nonnegative integer ID"
            ))
        })
    }

    /// Translate a complete integer-ID column before invoking any graph read.
    fn node_ids_from_array(array: &PyBaseArray) -> PyResult<Vec<NodeId>> {
        array
            .inner
            .as_slice()
            .iter()
            .enumerate()
            .map(|(row, value)| {
                let id = value.as_int().ok_or_else(|| {
                    pyo3::exceptions::PyTypeError::new_err(format!(
                        "nodes[{row}] must be an integer ID"
                    ))
                })?;
                Self::checked_node_id(row, id)
            })
            .collect()
    }

    /// Get one neighbor list or a bulk (node_id, neighbor_id) table.
    pub fn neighbors(&mut self, py: Python, nodes: Option<&PyAny>) -> PyResult<PyObject> {
        let nodes = nodes.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("nodes parameter is required")
        })?;
        if let Ok(node) = nodes.extract::<NodeId>() {
            let graph = self.graph.borrow(py);
            let neighbors = graph
                .inner
                .borrow()
                .neighbors(node)
                .map_err(graph_error_to_py_err)?;
            return Ok(PyList::new(py, neighbors).to_object(py));
        }
        let node_ids = if let Ok(array) = nodes.extract::<PyRef<PyBaseArray>>() {
            Self::node_ids_from_array(&array)?
        } else if let Ok(array) = nodes.extract::<PyRef<PyNumArray>>() {
            if !matches!(array.get_dtype(), "int32" | "int64") {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "nodes NumArray must have an integer dtype",
                ));
            }
            array
                .to_int64_vec()?
                .into_iter()
                .enumerate()
                .map(|(row, id)| Self::checked_node_id(row, id))
                .collect::<PyResult<Vec<_>>>()?
        } else if let Ok(ids) = nodes.extract::<Vec<NodeId>>() {
            ids
        } else if let Ok(base) = nodes
            .getattr("base")
            .and_then(|base| base.extract::<PyRef<PyBaseArray>>())
        {
            // Retain the historical BaseArray adapter protocol, with strict rows.
            Self::node_ids_from_array(&base)?
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "nodes must be a NodeId, list of NodeIds, BaseArray, or NumArray",
            ));
        };
        let table = {
            let graph = self.graph.borrow(py);
            let result = graph
                .inner
                .borrow()
                .neighbors_bulk(&node_ids)
                .map_err(graph_error_to_py_err);
            result
        }?;
        Ok(Py::new(py, PyBaseTable::from_table(table))?.to_object(py))
    }

    /// Get neighborhood sampling - PURE DELEGATION to core
    pub fn neighborhood(
        &mut self,
        py: Python,
        center_nodes: Vec<NodeId>,
        radius: Option<usize>,
        max_nodes: Option<usize>,
    ) -> PyResult<PyNeighborhoodArray> {
        let radius = radius.unwrap_or(1);
        if max_nodes.is_some() {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "neighborhood max_nodes is not implemented; use bfs(max_depth=..., max_nodes=...) for a bounded discovery tree",
            ));
        }

        let graph_handle = {
            let graph = self.graph.borrow(py);
            graph.inner.clone()
        };

        // DELEGATION: Choose appropriate core method based on input parameters
        let mut result = match center_nodes.len() {
            0 => Err(GraphError::EmptyGraph {
                operation: "neighborhood: No center nodes provided".to_string(),
            }),
            1 => {
                let node_id = center_nodes[0];
                if radius == 1 {
                    let mut graph_mut = graph_handle.borrow_mut();
                    let subgraph = graph_mut.neighborhood(node_id);
                    drop(graph_mut);
                    subgraph.map(|subgraph| {
                        let size = subgraph.node_set().len();
                        NeighborhoodResult {
                            neighborhoods: vec![subgraph],
                            total_neighborhoods: 1,
                            largest_neighborhood_size: size,
                            execution_time: std::time::Duration::from_millis(0),
                        }
                    })
                } else {
                    let mut graph_mut = graph_handle.borrow_mut();
                    let subgraph = graph_mut.k_hop_neighborhood(node_id, radius);
                    drop(graph_mut);
                    subgraph.map(|subgraph| {
                        let size = subgraph.node_set().len();
                        NeighborhoodResult {
                            neighborhoods: vec![subgraph],
                            total_neighborhoods: 1,
                            largest_neighborhood_size: size,
                            execution_time: std::time::Duration::from_millis(0),
                        }
                    })
                }
            }
            _ => {
                if radius == 1 {
                    let mut graph_mut = graph_handle.borrow_mut();
                    let result = graph_mut.multi_neighborhood(&center_nodes);
                    drop(graph_mut);
                    result
                } else {
                    let mut graph_mut = graph_handle.borrow_mut();
                    let subgraph = graph_mut.unified_neighborhood(&center_nodes, radius);
                    drop(graph_mut);
                    subgraph.map(|subgraph| {
                        let size = subgraph.node_set().len();
                        NeighborhoodResult {
                            neighborhoods: vec![subgraph],
                            total_neighborhoods: 1,
                            largest_neighborhood_size: size,
                            execution_time: std::time::Duration::from_millis(0),
                        }
                    })
                }
            }
        }
        .map_err(graph_error_to_py_err)?;

        // Rehydrate neighborhoods so their graph references point at the live graph handle
        let neighborhoods = result
            .neighborhoods
            .into_iter()
            .map(|neighborhood| {
                NeighborhoodSubgraph::from_stored(
                    graph_handle.clone(),
                    neighborhood.node_set().clone(),
                    neighborhood.edge_set().clone(),
                    neighborhood.central_nodes().to_vec(),
                    neighborhood.hops(),
                )
            })
            .collect();
        result.neighborhoods = neighborhoods;

        PyNeighborhoodArray::from_result(result)
    }

    /// Get shortest path - PURE DELEGATION to core
    pub fn shortest_path(
        &self,
        py: Python,
        source: NodeId,
        target: NodeId,
        weight_attribute: Option<AttrName>,
        inplace: Option<bool>,
        attr_name: Option<String>,
        max_path_length: Option<usize>,
        inplace_output: &str,
    ) -> PyResult<PyObject> {
        use groggy::query::PathNodeOutput;
        let output = match inplace_output {
            "order" => PathNodeOutput::Order,
            "cumulative_weight" => PathNodeOutput::CumulativeWeight,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "inplace_output must be 'order' or 'cumulative_weight'",
                ))
            }
        };
        let inplace = inplace.unwrap_or(false);
        // DELEGATION: Use core shortest_path implementation with proper options
        let path = {
            let options = groggy::query::PathFindingOptions {
                weight_attribute,
                max_path_length,
                heuristic: None,
            };

            let graph_ref = self.graph.borrow_mut(py);
            let mut graph = graph_ref.inner.borrow_mut();
            let result = if inplace {
                graph
                    .shortest_path_with_node_values(source, target, options, output)
                    .and_then(|result| {
                        result
                            .map(|result| {
                                let name = attr_name.unwrap_or_else(|| match output {
                                    PathNodeOutput::Order => "path_order".into(),
                                    PathNodeOutput::CumulativeWeight => {
                                        "path_cumulative_weight".into()
                                    }
                                });
                                graph.set_node_attrs(std::collections::HashMap::from([(
                                    name,
                                    result.values,
                                )]))?;
                                Ok(result.path)
                            })
                            .transpose()
                    })
            } else {
                graph.shortest_path(source, target, options)
            }
            .map_err(graph_error_to_py_err);
            drop(graph);
            drop(graph_ref);
            result
        }?;

        match path {
            Some(path) => {
                // Create a subgraph from the path nodes and edges
                use crate::ffi::subgraphs::subgraph::PySubgraph;
                use groggy::subgraphs::Subgraph;

                let graph_ref = self.graph.borrow(py);
                let core_graph = graph_ref.inner.clone();
                drop(graph_ref);

                // Create subgraph with path nodes and edges
                let mut node_set = std::collections::HashSet::new();
                for &node_id in &path.nodes {
                    node_set.insert(node_id);
                }

                let mut edge_set = std::collections::HashSet::new();
                for &edge_id in &path.edges {
                    edge_set.insert(edge_id);
                }

                let subgraph =
                    Subgraph::new(core_graph, node_set, edge_set, "shortest_path".to_string());

                let py_subgraph = PySubgraph::from_core_subgraph(subgraph)?;
                Ok(Py::new(py, py_subgraph)?.to_object(py))
            }
            None => Ok(py.None()),
        }
    }

    /// Perform breadth-first search traversal
    pub fn bfs(
        &mut self,
        py: Python,
        start: NodeId,
        max_depth: Option<usize>,
        inplace: Option<bool>,
        attr_name: Option<String>,
        max_nodes: Option<usize>,
        target: Option<NodeId>,
    ) -> PyResult<PyObject> {
        use crate::ffi::subgraphs::subgraph::PySubgraph;
        use groggy::query::TraversalOptions;
        use groggy::subgraphs::Subgraph;

        let inplace = inplace.unwrap_or(false);
        let graph_ref = self.graph.borrow_mut(py);

        // Create traversal options
        let options = TraversalOptions {
            node_filter: None,
            edge_filter: None,
            max_depth,
            max_nodes,
            target_node: target,
        };

        // Perform BFS traversal using core API
        let result = graph_ref
            .inner
            .borrow_mut()
            .bfs(start, options)
            .map_err(graph_error_to_py_err)?;

        // If inplace=True, set distance/order attributes on nodes
        if inplace {
            let attr_name = attr_name.unwrap_or_else(|| "bfs_distance".to_string());

            // Use bulk attribute setting for performance
            let mut attrs_values = std::collections::HashMap::new();
            let node_value_pairs: Vec<(NodeId, groggy::AttrValue)> =
                result.attribute_values().map_err(graph_error_to_py_err)?;
            attrs_values.insert(attr_name, node_value_pairs);

            graph_ref
                .inner
                .borrow_mut()
                .set_node_attrs(attrs_values)
                .map_err(graph_error_to_py_err)?;
        }

        // Create subgraph from result
        let core_graph = graph_ref.inner.clone();
        drop(graph_ref);

        let mut node_set = std::collections::HashSet::new();
        for &node_id in &result.nodes {
            node_set.insert(node_id);
        }

        let mut edge_set = std::collections::HashSet::new();
        for &edge_id in &result.edges {
            edge_set.insert(edge_id);
        }

        let subgraph = Subgraph::new(core_graph, node_set, edge_set, "bfs_traversal".to_string());
        let py_subgraph = PySubgraph::from_core_subgraph(subgraph)?;
        Ok(Py::new(py, py_subgraph)?.to_object(py))
    }

    /// Perform depth-first search traversal
    pub fn dfs(
        &mut self,
        py: Python,
        start: NodeId,
        max_depth: Option<usize>,
        inplace: Option<bool>,
        attr_name: Option<String>,
        max_nodes: Option<usize>,
        target: Option<NodeId>,
    ) -> PyResult<PyObject> {
        use crate::ffi::subgraphs::subgraph::PySubgraph;
        use groggy::query::TraversalOptions;
        use groggy::subgraphs::Subgraph;

        let inplace = inplace.unwrap_or(false);
        let graph_ref = self.graph.borrow_mut(py);

        // Create traversal options
        let options = TraversalOptions {
            node_filter: None,
            edge_filter: None,
            max_depth,
            max_nodes,
            target_node: target,
        };

        // Perform DFS traversal using core API
        let result = graph_ref
            .inner
            .borrow_mut()
            .dfs(start, options)
            .map_err(graph_error_to_py_err)?;

        // If inplace=True, set distance/order attributes on nodes
        if inplace {
            let attr_name = attr_name.unwrap_or_else(|| "dfs_order".to_string());

            // Use bulk attribute setting for performance
            let mut attrs_values = std::collections::HashMap::new();
            let node_value_pairs: Vec<(NodeId, groggy::AttrValue)> =
                result.attribute_values().map_err(graph_error_to_py_err)?;
            attrs_values.insert(attr_name, node_value_pairs);

            graph_ref
                .inner
                .borrow_mut()
                .set_node_attrs(attrs_values)
                .map_err(graph_error_to_py_err)?;
        }

        // Create subgraph from result
        let core_graph = graph_ref.inner.clone();
        drop(graph_ref);

        let mut node_set = std::collections::HashSet::new();
        for &node_id in &result.nodes {
            node_set.insert(node_id);
        }

        let mut edge_set = std::collections::HashSet::new();
        for &edge_id in &result.edges {
            edge_set.insert(edge_id);
        }

        let subgraph = Subgraph::new(core_graph, node_set, edge_set, "dfs_traversal".to_string());
        let py_subgraph = PySubgraph::from_core_subgraph(subgraph)?;
        Ok(Py::new(py, py_subgraph)?.to_object(py))
    }

}
