//! Owned, thread-transferable numerical data without graph references or tapes.
use super::*;
#[derive(Debug)]
enum Storage<T: NumericType> {
    Dense {
        values: Vec<T>,
        layout: crate::storage::matrix::MatrixLayout,
    },
    Csr {
        values: Vec<T>,
        indices: Vec<usize>,
        pointers: Vec<usize>,
    },
}
/// Validated owned numerical snapshot. Transferring it deliberately excludes
/// graph references, caches and differentiation tape ownership.
#[derive(Debug)]
pub struct NumericalMatrixData<T: NumericType> {
    rows: usize,
    cols: usize,
    columns: Vec<String>,
    labels: Option<Vec<String>>,
    storage: Storage<T>,
}
impl<T: NumericType> NumericalMatrixData<T> {
    /// Rebuild an owned, untracked matrix on the receiving thread.
    pub fn into_matrix(self) -> GraphResult<GraphMatrix<T>> {
        let storage = match self.storage {
            Storage::Dense { values, layout } => {
                UnifiedMatrix::from_data_with_layout(values, self.rows, self.cols, layout)
            }
            Storage::Csr {
                values,
                indices,
                pointers,
            } => UnifiedMatrix::from_csr(self.rows, self.cols, values, indices, pointers),
        }
        .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
        GraphMatrix::from_storage_metadata(storage, self.columns, self.labels)
    }
}
impl<T: NumericType> GraphMatrix<T> {
    /// Copy checked owned numerical data, retaining CSR and positional labels.
    /// The returned snapshot is Send; the graph/tape-bearing matrix is not.
    pub fn numerical_data(&self) -> GraphResult<NumericalMatrixData<T>> {
        let (rows, cols) = self.shape();
        if self.column_names.len() != cols
            || self
                .row_labels
                .as_ref()
                .is_some_and(|labels| labels.len() != rows)
        {
            return Err(GraphError::InvalidInput(
                "Numerical snapshot labels do not match shape".into(),
            ));
        }
        let storage = if let Some(sparse) = self
            .storage
            .checked_sparse()
            .map_err(|e| GraphError::InvalidInput(e.to_string()))?
        {
            Storage::Csr {
                values: sparse.values.clone(),
                indices: sparse.col_indices.clone(),
                pointers: sparse.row_pointers.clone(),
            }
        } else {
            Storage::Dense {
                values: self
                    .storage
                    .to_vec()
                    .map_err(|e| GraphError::InvalidInput(e.to_string()))?,
                layout: crate::storage::matrix::MatrixLayout::RowMajor,
            }
        };
        Ok(NumericalMatrixData {
            rows,
            cols,
            columns: self.column_names.clone(),
            labels: self.row_labels.clone(),
            storage,
        })
    }
}

impl NumericalMatrixData<f64> {
    // Only checked callback payloads construct column-first numerical results.
    pub(super) fn callback_result(
        rows: usize,
        cols: usize,
        columns: Vec<String>,
        labels: Option<Vec<String>>,
        values: Vec<f64>,
    ) -> Self {
        Self {
            rows,
            cols,
            columns,
            labels,
            storage: Storage::Dense {
                values,
                layout: crate::storage::matrix::MatrixLayout::ColumnMajor,
            },
        }
    }

    /// Consume a checked owned snapshot without reconstructing a matrix owner.
    pub fn into_callback_data(self) -> GraphResult<functional::MatrixCallbackData> {
        use crate::storage::matrix::MatrixLayout;
        let count = self
            .rows
            .checked_mul(self.cols)
            .ok_or_else(|| GraphError::InvalidInput("Callback matrix shape overflow".into()))?;
        let values = match self.storage {
            Storage::Dense { values, layout }
                if layout == MatrixLayout::ColumnMajor || self.rows <= 1 || self.cols <= 1 =>
            {
                values
            }
            storage => {
                let mut out = Vec::new();
                out.try_reserve_exact(count)
                    .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
                match storage {
                    Storage::Dense { values, .. } => {
                        for col in 0..self.cols {
                            for row in 0..self.rows {
                                out.push(values[row * self.cols + col]);
                            }
                        }
                    }
                    Storage::Csr {
                        values,
                        indices,
                        pointers,
                    } => {
                        out.resize(count, 0.0);
                        for row in 0..self.rows {
                            for i in pointers[row]..pointers[row + 1] {
                                out[indices[i] * self.rows + row] = values[i];
                            }
                        }
                    }
                }
                out
            }
        };
        Ok(functional::MatrixCallbackData::from_parts(
            self.rows,
            self.cols,
            self.columns,
            self.labels,
            values,
        ))
    }
}
