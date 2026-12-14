//! Owned f64 matrix collections, sharing the existing checked matrix kernels.
use super::*;
use crate::storage::array::{NumArray, StatsSummary};
use crate::storage::matrix::unified_matrix::MatrixStorage;

/// Owned collection backing the existing Python MatrixArray surface.
#[derive(Debug, Clone)]
pub struct MatrixArray {
    matrices: Vec<GraphMatrix>,
}
impl MatrixArray {
    /// Own existing matrices without changing their labels or tracking metadata.
    pub fn new(matrices: Vec<GraphMatrix>) -> Self {
        Self { matrices }
    }
    /// Borrow the matrices in their original order.
    pub fn as_slice(&self) -> &[GraphMatrix] {
        &self.matrices
    }
    /// Number of matrices, including matrices with empty dimensions.
    pub fn len(&self) -> usize {
        self.matrices.len()
    }
    /// Whether there are no matrices.
    pub fn is_empty(&self) -> bool {
        self.matrices.is_empty()
    }
    /// Resolve a signed collection position without wrapping extreme indices.
    pub fn get(&self, index: isize) -> GraphResult<&GraphMatrix> {
        let index = if index < 0 {
            self.len().checked_add_signed(index)
        } else {
            usize::try_from(index).ok()
        };
        index
            .and_then(|i| self.matrices.get(i))
            .ok_or_else(|| GraphError::InvalidInput("MatrixArray index out of range".into()))
    }
    /// Select existing positions; invalid input rejects before producing output.
    pub fn select(&self, indices: &[usize]) -> GraphResult<Self> {
        if indices.iter().any(|&i| i >= self.len()) {
            return Err(GraphError::InvalidInput(
                "MatrixArray position out of range".into(),
            ));
        }
        Ok(Self::new(
            indices.iter().map(|&i| self.matrices[i].clone()).collect(),
        ))
    }
    /// Checked total declared element count, not an estimate of heap usage.
    pub fn total_elements(&self) -> GraphResult<usize> {
        self.sizes()?.into_iter().try_fold(0usize, |sum, size| {
            sum.checked_add(size)
                .ok_or_else(|| GraphError::InvalidInput("MatrixArray size overflow".into()))
        })
    }
    fn sizes(&self) -> GraphResult<Vec<usize>> {
        self.matrices
            .iter()
            .map(|m| {
                let (r, c) = m.shape();
                r.checked_mul(c)
                    .ok_or_else(|| GraphError::InvalidInput("Matrix size overflow".into()))
            })
            .collect()
    }
    /// Statistical summary of row counts; an empty collection has no summary.
    pub fn dimension_stats(&self) -> Option<StatsSummary> {
        (!self.is_empty()).then(|| {
            NumArray::new(self.matrices.iter().map(|m| m.shape().0 as f64).collect()).describe()
        })
    }
    /// Statistical summary of checked element counts.
    pub fn size_stats(&self) -> GraphResult<Option<StatsSummary>> {
        let sizes = self.sizes()?;
        Ok((!sizes.is_empty())
            .then(|| NumArray::new(sizes.into_iter().map(|s| s as f64).collect()).describe()))
    }
    /// Keep matrices whose checked element count is at least the supplied bound.
    pub fn filter_by_size(&self, minimum: usize) -> GraphResult<Self> {
        let indices = self
            .sizes()?
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s >= minimum).then_some(i))
            .collect::<Vec<_>>();
        self.select(&indices)
    }
    /// Vertically concatenate once, retaining canonical CSR when all inputs use it.
    /// Requires matching column counts; tracked concatenation is unsupported.
    pub fn stack(&self) -> GraphResult<GraphMatrix> {
        let first = self
            .matrices
            .first()
            .ok_or_else(|| GraphError::InvalidInput("Cannot stack empty MatrixArray".into()))?;
        let cols = first.shape().1;
        let mut rows = 0usize;
        let mut nnz = 0usize;
        let mut all_sparse = true;
        for m in &self.matrices {
            if m.requires_grad_enabled() {
                return Err(GraphError::InvalidInput(
                    "MatrixArray.stack does not support tracked matrices".into(),
                ));
            }
            if m.shape().1 != cols
                || m.column_names.len() != cols
                || m.row_labels
                    .as_ref()
                    .is_some_and(|labels| labels.len() != m.shape().0)
            {
                return Err(GraphError::InvalidInput(
                    "Stack requires matching columns and valid positional labels".into(),
                ));
            }
            rows = rows
                .checked_add(m.shape().0)
                .ok_or_else(|| GraphError::InvalidInput("Stack row count overflow".into()))?;
            match m
                .storage
                .checked_sparse()
                .map_err(|e| GraphError::InvalidInput(e.to_string()))?
            {
                Some(s) => {
                    nnz = nnz.checked_add(s.values.len()).ok_or_else(|| {
                        GraphError::InvalidInput("Stack nonzero count overflow".into())
                    })?
                }
                None => all_sparse = false,
            }
        }
        let mut result = if all_sparse {
            let mut values = reserved::<f64>(nnz)?;
            let mut columns = reserved::<usize>(nnz)?;
            let mut pointers =
                reserved::<usize>(rows.checked_add(1).ok_or_else(|| {
                    GraphError::InvalidInput("Stack pointer count overflow".into())
                })?)?;
            pointers.push(0);
            for m in &self.matrices {
                if let MatrixStorage::Sparse(s) = &m.storage.storage {
                    let offset = values.len();
                    values.extend_from_slice(&s.values);
                    columns.extend_from_slice(&s.col_indices);
                    pointers.extend(s.row_pointers.iter().skip(1).map(|p| offset + p));
                }
            }
            GraphMatrix::from_csr(rows, cols, values, columns, pointers)?
        } else {
            let count = rows
                .checked_mul(cols)
                .ok_or_else(|| GraphError::InvalidInput("Stack element count overflow".into()))?;
            let mut values = reserved::<f64>(count)?;
            for m in &self.matrices {
                values.extend(m.logical_values()?);
            }
            GraphMatrix::from_row_major_data(values, rows, cols, None)?
        };
        result.column_names = first.column_names.clone();
        if self.matrices.iter().all(|m| m.row_labels.is_some()) {
            let mut labels = reserved::<String>(rows)?;
            for m in &self.matrices {
                if let Some(source) = &m.row_labels {
                    labels.extend(source.iter().cloned());
                }
            }
            result.row_labels = Some(labels);
        }
        Ok(result)
    }
    /// Pairwise Hadamard products; length/shape errors preserve both inputs.
    pub fn multiply(&self, other: &Self) -> GraphResult<Self> {
        if self.len() != other.len() {
            return Err(GraphError::InvalidInput(
                "Cannot multiply MatrixArrays of different lengths".into(),
            ));
        }
        self.matrices
            .iter()
            .zip(&other.matrices)
            .map(|(a, b)| a.elementwise_multiply(b))
            .collect::<GraphResult<Vec<_>>>()
            .map(Self::new)
    }
    /// Flatten actual symmetric real eigenvalues in collection order, descending per matrix.
    pub fn eigenvalues(&self) -> GraphResult<Vec<f64>> {
        let mut values = Vec::new();
        for m in &self.matrices {
            let (eigenvalues, _) = m.eigenvalue_decomposition()?;
            values
                .try_reserve(eigenvalues.len())
                .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
            values.extend(eigenvalues);
        }
        Ok(values)
    }
    /// Mean across all actual eigenvalues; no observations yield zero.
    pub fn mean_eigenvalue(&self) -> GraphResult<f64> {
        Ok(NumArray::new(self.eigenvalues()?).mean().unwrap_or(0.0))
    }
    /// Pairwise Pearson correlations of equally shaped flattened matrices.
    /// Undefined correlations are NaN; tracked inputs reject explicitly.
    pub fn correlation_matrix(&self) -> GraphResult<GraphMatrix> {
        let count = self.len();
        let shape = self.matrices.first().map(GraphMatrix::shape);
        for matrix in &self.matrices {
            if matrix.requires_grad_enabled() {
                return Err(GraphError::InvalidInput(
                    "MatrixArray.correlation_matrix does not support tracked matrices".into(),
                ));
            }
            if Some(matrix.shape()) != shape {
                return Err(GraphError::InvalidInput(
                    "Correlation matrices must have equal source shapes".into(),
                ));
            }
            if matrix.is_sparse() {
                let (rows, cols) = matrix.shape();
                crate::storage::matrix::resource_policy::implicit_dense(
                    rows,
                    cols,
                    "Matrix collection correlation input",
                )
                .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
            }
        }
        let arrays = self
            .matrices
            .iter()
            .map(|matrix| matrix.logical_values().map(NumArray::new))
            .collect::<GraphResult<Vec<_>>>()?;
        let cells = count
            .checked_mul(count)
            .ok_or_else(|| GraphError::InvalidInput("Correlation output size overflow".into()))?;
        let mut values = reserved::<f64>(cells)?;
        values.resize(cells, f64::NAN);
        for row in 0..count {
            for col in row..count {
                let value = arrays[row].correlate(&arrays[col]).unwrap_or(f64::NAN);
                values[row * count + col] = value;
                values[col * count + row] = value;
            }
        }
        let mut result = GraphMatrix::from_row_major_data(values, count, count, None)?;
        let labels = (0..count)
            .map(|i| format!("matrix_{i}"))
            .collect::<Vec<_>>();
        result.column_names = labels.clone();
        result.row_labels = Some(labels);
        Ok(result)
    }
    /// Apply a named existing unary matrix operation, rejecting unknown names.
    pub fn transform(&self, operation: &str) -> GraphResult<Self> {
        let operation: fn(&GraphMatrix) -> GraphResult<GraphMatrix> = match operation {
            "transpose" => GraphMatrix::transpose,
            "abs" => GraphMatrix::abs,
            "exp" => GraphMatrix::exp,
            "log" => GraphMatrix::log,
            "sqrt" => GraphMatrix::sqrt,
            "relu" => GraphMatrix::relu,
            "sigmoid" => GraphMatrix::sigmoid,
            "tanh" => GraphMatrix::tanh,
            "gelu" => GraphMatrix::gelu,
            _ => {
                return Err(GraphError::InvalidInput(format!(
                    "Unsupported MatrixArray transform: {operation}"
                )))
            }
        };
        self.matrices
            .iter()
            .map(operation)
            .collect::<GraphResult<Vec<_>>>()
            .map(Self::new)
    }
    /// Consume the collection, retaining its matrix order.
    pub fn into_matrices(self) -> Vec<GraphMatrix> {
        self.matrices
    }
}
fn reserved<T>(count: usize) -> GraphResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
    Ok(values)
}

/// Owned coordinate columns safe to transfer before creating a table owner.
#[derive(Debug)]
pub struct MatrixTableData {
    columns: std::collections::HashMap<String, crate::storage::array::BaseArray<AttrValue>>,
}
impl MatrixTableData {
    /// Construct a table on its receiving thread, preserving f64 values and i64 coordinates.
    pub fn into_table(self) -> GraphResult<BaseTable> {
        BaseTable::from_columns(self.columns)
    }
}
impl GraphMatrix<f64> {
    /// Capture every logical cell as a row/column/value record in row-major order.
    /// This is an explicit materialization, not a graph/edge identity conversion.
    pub fn coordinate_data(&self) -> GraphResult<MatrixTableData> {
        let (rows, cols) = self.shape();
        let count = rows
            .checked_mul(cols)
            .ok_or_else(|| GraphError::InvalidInput("Coordinate table size overflow".into()))?;
        // Reject coordinates that cannot be represented before allocating output.
        if rows > 0 {
            i64::try_from(rows - 1).map_err(|_| {
                GraphError::InvalidInput("Matrix row coordinate exceeds i64".into())
            })?;
        }
        if cols > 0 {
            i64::try_from(cols - 1).map_err(|_| {
                GraphError::InvalidInput("Matrix column coordinate exceeds i64".into())
            })?;
        }
        let mut row_values = reserved::<AttrValue>(count)?;
        let mut col_values = reserved::<AttrValue>(count)?;
        let mut cell_values = reserved::<AttrValue>(count)?;
        for (i, value) in self.logical_values()?.into_iter().enumerate() {
            row_values.push(AttrValue::Int((i / cols) as i64));
            col_values.push(AttrValue::Int((i % cols) as i64));
            cell_values.push(AttrValue::Float64(value));
        }
        Ok(MatrixTableData {
            columns: [
                (
                    "row".into(),
                    crate::storage::array::BaseArray::new(row_values),
                ),
                (
                    "column".into(),
                    crate::storage::array::BaseArray::new(col_values),
                ),
                (
                    "value".into(),
                    crate::storage::array::BaseArray::new(cell_values),
                ),
            ]
            .into_iter()
            .collect(),
        })
    }
}
impl MatrixArray {
    /// Capture coordinate data for every matrix; invalid input rejects the whole output.
    pub fn table_data(&self) -> GraphResult<Vec<MatrixTableData>> {
        self.matrices
            .iter()
            .map(GraphMatrix::coordinate_data)
            .collect()
    }
}
