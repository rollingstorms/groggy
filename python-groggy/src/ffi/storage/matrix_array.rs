//! Matrix-collection marshalling and Python callback translation only.
use crate::ffi::storage::matrix::{computation, PyGraphMatrix};
use crate::ffi::storage::subgraph_array::PySubgraphArray;
use crate::ffi::storage::table_array::PyTableArray;
use groggy::storage::array::StatsSummary;
use groggy::storage::matrix::collection::MatrixArray;
use groggy::storage::GraphMatrix;
use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

/// Owned collection of GraphMatrix values with native numerical operations.
#[pyclass(name = "MatrixArray")]
pub struct PyMatrixArray {
    inner: MatrixArray,
}
impl PyMatrixArray {
    fn from_core(inner: MatrixArray) -> Self {
        Self { inner }
    }
    fn inputs(&self) -> Vec<&GraphMatrix> {
        self.inner.as_slice().iter().collect()
    }
}
fn error(error: groggy::GraphError) -> PyErr {
    PyValueError::new_err(error.to_string())
}
fn wrap(inner: GraphMatrix) -> PyGraphMatrix {
    PyGraphMatrix::from_graph_matrix(inner)
}
fn summary(py: Python<'_>, stats: Option<StatsSummary>, sizes: bool) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    if let Some(s) = stats {
        if sizes {
            dict.set_item("matrix_count", s.count)?;
            dict.set_item("mean_size", s.mean)?;
            dict.set_item("std_dev_size", s.std_dev)?;
            dict.set_item("min_size", s.min)?;
            dict.set_item("max_size", s.max)?;
            dict.set_item("median_size", s.median)?;
        } else {
            dict.set_item("count", s.count)?;
            dict.set_item("mean", s.mean)?;
            dict.set_item("std_dev", s.std_dev)?;
            dict.set_item("min", s.min)?;
            dict.set_item("max", s.max)?;
            dict.set_item("median", s.median)?;
        }
    }
    Ok(dict.into())
}
fn filter(py: Python<'_>, inner: &MatrixArray, predicate: &PyAny) -> PyResult<MatrixArray> {
    let mut selected = Vec::new();
    for (i, matrix) in inner.as_slice().iter().enumerate() {
        let value = Py::new(py, wrap(matrix.clone()))?;
        if predicate.call1((value,))?.is_true()? {
            selected.push(i);
        }
    }
    inner.select(&selected).map_err(error)
}
#[pymethods]
impl PyMatrixArray {
    #[new]
    pub fn new(matrices: Vec<PyGraphMatrix>) -> Self {
        Self::from_core(MatrixArray::new(
            matrices.into_iter().map(|m| m.inner).collect(),
        ))
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    fn __getitem__(&self, index: isize) -> PyResult<PyGraphMatrix> {
        self.inner
            .get(index)
            .cloned()
            .map(wrap)
            .map_err(|e| PyIndexError::new_err(e.to_string()))
    }
    fn first(&self) -> Option<PyGraphMatrix> {
        self.inner.as_slice().first().cloned().map(wrap)
    }
    fn last(&self) -> Option<PyGraphMatrix> {
        self.inner.as_slice().last().cloned().map(wrap)
    }
    fn to_list(&self) -> Vec<PyGraphMatrix> {
        self.inner.as_slice().iter().cloned().map(wrap).collect()
    }
    /// Mean of actual real symmetric eigenvalues, weighted by eigenvalue count.
    fn mean_eigenvalue(&self, py: Python<'_>) -> PyResult<f64> {
        computation::run_many(py, &self.inputs(), |m| {
            MatrixArray::new(m).mean_eigenvalue()
        })
        .map_err(error)
    }
    fn dimension_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        summary(py, self.inner.dimension_stats(), false)
    }
    /// Owned pairwise Pearson matrix; undefined correlations are NaN.
    fn correlation_matrix(&self, py: Python<'_>) -> PyResult<PyGraphMatrix> {
        computation::run_many(py, &self.inputs(), |m| {
            MatrixArray::new(m).correlation_matrix()
        })
        .map(wrap)
        .map_err(error)
    }
    fn stats_summary(&self, py: Python<'_>) -> PyResult<PyObject> {
        summary(py, self.inner.size_stats().map_err(error)?, true)
    }
    /// Vertically concatenate matching-column matrices, preserving all-CSR storage.
    fn stack(&self, py: Python<'_>) -> PyResult<PyGraphMatrix> {
        computation::run_many(py, &self.inputs(), |m| MatrixArray::new(m).stack())
            .map(wrap)
            .map_err(error)
    }
    fn filter(&self, py: Python<'_>, predicate: &PyAny) -> PyResult<Self> {
        filter(py, &self.inner, predicate).map(Self::from_core)
    }
    fn filter_by_size(&self, min_size: usize) -> PyResult<Self> {
        self.inner
            .filter_by_size(min_size)
            .map(Self::from_core)
            .map_err(error)
    }
    /// Matrix values alone do not define graph identity or direction.
    fn subgraphs(&self) -> PyResult<PySubgraphArray> {
        Err(PyNotImplementedError::new_err(
            "MatrixArray.subgraphs requires an explicit graph interpretation",
        ))
    }
    /// Owned row/column/value tables, one per source matrix, including zeros.
    fn table(&self, py: Python<'_>) -> PyResult<PyTableArray> {
        let data = computation::run_many(py, &self.inputs(), |m| MatrixArray::new(m).table_data())
            .map_err(error)?;
        let tables = data
            .into_iter()
            .map(|data| {
                data.into_table().map_err(error).map(|table| {
                    crate::ffi::storage::table::PyBaseTable::from_table(table).into_py(py)
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTableArray::new(tables))
    }
    fn iter(&self) -> PyMatrixArrayIterator {
        PyMatrixArrayIterator {
            inner: self.inner.clone(),
        }
    }
    fn __repr__(&self) -> String {
        format!("MatrixArray(length={})", self.inner.len())
    }
    fn __str__(&self) -> PyResult<String> {
        if self.inner.is_empty() {
            Ok("MatrixArray[]".into())
        } else {
            Ok(format!(
                "MatrixArray[{} matrices, {} total elements]",
                self.inner.len(),
                self.inner.total_elements().map_err(error)?
            ))
        }
    }
}
/// Non-consuming method-chaining wrapper over owned matrix values.
#[pyclass(name = "MatrixArrayIterator")]
pub struct PyMatrixArrayIterator {
    inner: MatrixArray,
}
impl PyMatrixArrayIterator {
    pub fn new(matrices: Vec<PyGraphMatrix>) -> Self {
        Self {
            inner: PyMatrixArray::new(matrices).inner,
        }
    }
}
#[pymethods]
impl PyMatrixArrayIterator {
    /// Pairwise elementwise multiplication; neither source is consumed.
    fn multiply(&mut self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        let count = self.inner.len();
        let inputs = self
            .inner
            .as_slice()
            .iter()
            .chain(other.inner.as_slice())
            .collect::<Vec<_>>();
        computation::run_many(py, &inputs, move |mut m| {
            let other = m.split_off(count);
            MatrixArray::new(m).multiply(&MatrixArray::new(other))
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }
    /// Flatten real symmetric eigenvalues, descending within each matrix.
    fn eigen(&mut self, py: Python<'_>) -> PyResult<Vec<f64>> {
        let inputs = self.inner.as_slice().iter().collect::<Vec<_>>();
        computation::run_many(py, &inputs, |m| MatrixArray::new(m).eigenvalues()).map_err(error)
    }
    /// Apply a supported native unary operation; unknown operations reject.
    fn transform(&mut self, py: Python<'_>, operation: String) -> PyResult<Self> {
        let inputs = self.inner.as_slice().iter().collect::<Vec<_>>();
        computation::run_many(py, &inputs, move |m| {
            MatrixArray::new(m).transform(&operation)
        })
        .map(|inner| Self { inner })
        .map_err(error)
    }
    fn filter(&mut self, py: Python<'_>, predicate: &PyAny) -> PyResult<Self> {
        filter(py, &self.inner, predicate).map(|inner| Self { inner })
    }
    fn collect(&mut self) -> PyMatrixArray {
        PyMatrixArray::from_core(self.inner.clone())
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
}
