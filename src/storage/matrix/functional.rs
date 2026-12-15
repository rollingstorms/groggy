//! Owned callback payloads: native shape/value/label policy, with no Python dependency.
use super::*;

/// A checked matrix snapshot in the historical column-first callback order.
/// It contains no graph owner or gradient tape and can cross a worker boundary.
#[derive(Debug)]
pub struct MatrixCallbackData {
    rows: usize,
    cols: usize,
    columns: Vec<String>,
    labels: Option<Vec<String>>,
    values: Vec<f64>,
}
impl GraphMatrix<f64> {
    /// Prepare immutable values and metadata before invoking external callbacks.
    /// Arbitrary callbacks have no derivative contract, so tracked input rejects.
    pub fn callback_data(&self) -> GraphResult<MatrixCallbackData> {
        if self.requires_grad_enabled() {
            return Err(GraphError::InvalidInput(
                "Matrix callbacks do not support tracked matrices; detach explicitly".into(),
            ));
        }
        let (rows, cols) = self.shape();
        if self.column_names.len() != cols
            || self
                .row_labels
                .as_ref()
                .is_some_and(|labels| labels.len() != rows)
        {
            return Err(GraphError::InvalidInput(
                "Callback matrix labels do not match shape".into(),
            ));
        }
        let logical = self.logical_values()?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(logical.len())
            .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
        for col in 0..cols {
            for row in 0..rows {
                values.push(logical[row * cols + col]);
            }
        }
        Ok(MatrixCallbackData {
            rows,
            cols,
            columns: self.column_names.clone(),
            labels: self.row_labels.clone(),
            values,
        })
    }
}
impl MatrixCallbackData {
    /// Borrow values in column-first order, including every implicit sparse zero.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// Build an owned dense matrix from one callback value per input observation.
    pub fn apply(self, values: Vec<f64>) -> GraphResult<GraphMatrix> {
        if values.len() != self.values.len() {
            return Err(GraphError::InvalidInput(
                "Callback output must match every input cell".into(),
            ));
        }
        let mut logical = Vec::new();
        logical
            .try_reserve_exact(values.len())
            .map_err(|e| GraphError::InvalidInput(e.to_string()))?;
        logical.resize(values.len(), 0.0);
        for col in 0..self.cols {
            for row in 0..self.rows {
                logical[row * self.cols + col] = values[col * self.rows + row];
            }
        }
        let mut result = GraphMatrix::from_row_major_data(logical, self.rows, self.cols, None)?;
        result.column_names = self.columns;
        result.row_labels = self.labels;
        Ok(result)
    }
    /// Keep selected cells and replace other cells with zero, without changing shape.
    pub fn filter(self, keep: &[bool]) -> GraphResult<GraphMatrix> {
        if keep.len() != self.values.len() {
            return Err(GraphError::InvalidInput(
                "Callback mask must match every input cell".into(),
            ));
        }
        let values = self
            .values
            .iter()
            .zip(keep)
            .map(|(&value, &keep)| if keep { value } else { 0.0 })
            .collect();
        self.apply(values)
    }
}
