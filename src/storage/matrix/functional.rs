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
        self.callback_snapshot()?.into_callback_data()
    }

    /// Capture checked owned input for callback preparation on a worker thread.
    pub fn callback_snapshot(&self) -> GraphResult<NumericalMatrixData<f64>> {
        if self.requires_grad_enabled() {
            return Err(GraphError::InvalidInput(
                "Matrix callbacks do not support tracked matrices; detach explicitly".into(),
            ));
        }
        self.numerical_data()
    }
}
impl MatrixCallbackData {
    pub(super) fn from_parts(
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
            values,
        }
    }
    /// Borrow values in column-first order, including every implicit sparse zero.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// Build an owned dense matrix from one callback value per input observation.
    pub fn apply(self, values: Vec<f64>) -> GraphResult<GraphMatrix> {
        self.apply_data(values)?.into_matrix()
    }
    /// Move column-first callback outputs into owned numerical transfer data.
    pub fn apply_data(self, values: Vec<f64>) -> GraphResult<NumericalMatrixData<f64>> {
        if values.len() != self.values.len() {
            return Err(GraphError::InvalidInput(
                "Callback output must match every input cell".into(),
            ));
        }
        Ok(NumericalMatrixData::callback_result(
            self.rows,
            self.cols,
            self.columns,
            self.labels,
            values,
        ))
    }
    /// Keep selected cells and replace other cells with zero, without changing shape.
    pub fn filter(self, keep: &[bool]) -> GraphResult<GraphMatrix> {
        self.filter_data(keep)?.into_matrix()
    }
    /// Mask captured values in place and move the result through the owned wire.
    pub fn filter_data(mut self, keep: &[bool]) -> GraphResult<NumericalMatrixData<f64>> {
        if keep.len() != self.values.len() {
            return Err(GraphError::InvalidInput(
                "Callback mask must match every input cell".into(),
            ));
        }
        for (value, &keep) in self.values.iter_mut().zip(keep) {
            if !keep {
                *value = 0.0;
            }
        }
        Ok(NumericalMatrixData::callback_result(
            self.rows,
            self.cols,
            self.columns,
            self.labels,
            self.values,
        ))
    }
}
