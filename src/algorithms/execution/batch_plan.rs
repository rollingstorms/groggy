//! Batch execution plan representation.
//!
//! A BatchPlan is a compiled representation of a loop body that can be
//! executed efficiently without per-step overhead.

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

/// Slot identifier for register-based execution.
///
/// Slots are temporary storage locations that hold intermediate values
/// during batch execution. They're analogous to CPU registers.
pub type SlotId = usize;

/// A single instruction in a batch execution plan.
///
/// Instructions operate on slots rather than named variables, eliminating
/// the need for variable lookups during execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BatchInstruction {
    /// Bind a named immutable value into a register without coercion or projection.
    /// Numeric/domain checks belong to the consuming native kernel.
    LoadValue { dst: SlotId, var_name: String },

    /// Bind a register's immutable value into the caller's variable namespace.
    /// This preserves its type and identity; it does not attach a graph property.
    StoreValue { src: SlotId, var_name: String },

    /// Load a node property into a slot
    LoadNodeProp { dst: SlotId, var_name: String },

    /// Store a slot value back to a node property
    StoreNodeProp { src: SlotId, var_name: String },

    /// Load an owned numeric edge map into a typed edge register.
    LoadEdgeProp { dst: SlotId, var_name: String },

    /// Export a typed edge register (or scalar broadcast) to an owned edge map.
    /// This binds a variable; explicit graph attachment remains separate.
    StoreEdgeProp { src: SlotId, var_name: String },

    /// Load a scalar value into a slot (broadcast to all nodes)
    LoadScalar { dst: SlotId, value: f64 },

    /// Broadcast a scalar slot to a vector slot
    BroadcastScalar { dst: SlotId, scalar: SlotId },

    /// Initialize a vector slot with a scalar value
    InitNodes { dst: SlotId, value: f64 },

    /// Load a node attribute directly from the graph
    LoadNodeAttr {
        dst: SlotId,
        attr_name: String,
        default: f64,
    },

    /// Load an edge attribute directly from the graph
    LoadEdgeAttr {
        dst: SlotId,
        attr_name: String,
        default: f64,
    },

    /// Node degree vector
    NodeDegree { dst: SlotId },

    /// Graph node count (scalar)
    GraphNodeCount { dst: SlotId },

    /// Graph edge count (scalar)
    GraphEdgeCount { dst: SlotId },

    /// Element-wise addition: dst = lhs + rhs
    Add {
        dst: SlotId,
        lhs: SlotId,
        rhs: SlotId,
    },

    /// Element-wise subtraction: dst = lhs - rhs
    Sub {
        dst: SlotId,
        lhs: SlotId,
        rhs: SlotId,
    },

    /// Element-wise multiplication: dst = lhs * rhs
    Mul {
        dst: SlotId,
        lhs: SlotId,
        rhs: SlotId,
    },

    /// Element-wise division: dst = lhs / rhs
    Div {
        dst: SlotId,
        lhs: SlotId,
        rhs: SlotId,
    },

    /// Element-wise minimum: dst = min(lhs, rhs)
    Min {
        dst: SlotId,
        lhs: SlotId,
        rhs: SlotId,
    },

    /// Element-wise maximum: dst = max(lhs, rhs)
    Max {
        dst: SlotId,
        lhs: SlotId,
        rhs: SlotId,
    },

    /// Element-wise absolute value: dst = abs(src)
    Abs { dst: SlotId, src: SlotId },

    /// Element-wise clip: dst = min(max(src, min), max)
    Clip {
        dst: SlotId,
        src: SlotId,
        min: f64,
        max: f64,
    },

    /// Element-wise reciprocal: dst = 1 / (src + epsilon)
    Recip {
        dst: SlotId,
        src: SlotId,
        epsilon: f64,
    },

    /// Element-wise sqrt
    Sqrt { dst: SlotId, src: SlotId },

    /// Element-wise exp
    Exp { dst: SlotId, src: SlotId },

    /// Element-wise log
    Log { dst: SlotId, src: SlotId },

    /// Element-wise power: dst = pow(base, exp)
    Pow {
        dst: SlotId,
        base: SlotId,
        exp: SlotId,
    },

    /// Element-wise comparison: dst (bool) = lhs op rhs
    Compare {
        dst: SlotId,
        lhs: SlotId,
        op: CompareOp,
        rhs: SlotId,
    },

    /// Element-wise select: dst = if condition then if_true else if_false
    Where {
        dst: SlotId,
        condition: SlotId,
        if_true: SlotId,
        if_false: SlotId,
    },

    /// Reduce a vector to a scalar
    ReduceScalar {
        dst: SlotId,
        src: SlotId,
        operation: AggregateOp,
    },

    /// Normalize a vector by sum/min/max
    Normalize {
        dst: SlotId,
        src: SlotId,
        method: AggregateOp,
        epsilon: f64,
    },

    /// Update a target slot in place with values from source
    UpdateInPlace {
        source: SlotId,
        target: SlotId,
        ordered: bool,
    },

    /// Update labels in place by taking the mode of neighbor labels
    NeighborModeUpdate {
        target: SlotId,
        include_self: bool,
        tie_break: TieBreak,
        ordered: bool,
    },

    /// Collect neighbor values into lists
    CollectNeighborValues {
        dst: SlotId,
        src: SlotId,
        include_self: bool,
    },

    /// Compute mode of lists
    ModeList {
        dst: SlotId,
        src: SlotId,
        tie_break: TieBreak,
    },

    /// Aggregate neighbor values: dst = sum/mean/max/min(neighbors[src])
    NeighborAggregate {
        dst: SlotId,
        src: SlotId,
        operation: AggregateOp,
        direction: Direction,
    },

    /// Compute mode of neighbor values: dst = mode(neighbors[src])
    NeighborMode {
        dst: SlotId,
        src: SlotId,
        tie_break: TieBreak,
        direction: Direction,
    },

    /// Fused neighbor multiply-aggregate: dst = agg(neighbors[src] * multiplier)
    FusedNeighborMulAgg {
        dst: SlotId,
        src: SlotId,
        multiplier: SlotId,
        operation: AggregateOp,
        direction: Direction,
    },

    /// Fused multiply-add: dst = a * b + c
    #[serde(alias = "fused_madd")]
    FusedMADD {
        dst: SlotId,
        a: SlotId,
        b: SlotId,
        c: SlotId,
    },

    /// Fused axpy: dst = alpha * x + y (where alpha is scalar)
    #[serde(alias = "fused_axpy")]
    FusedAXPY {
        dst: SlotId,
        alpha: SlotId,
        x: SlotId,
        y: SlotId,
    },
}

/// Aggregation operation for neighbor values
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AggregateOp {
    Sum,
    Mean,
    Min,
    Max,
}

/// Comparison operators for Compare instruction
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Edge direction for neighbor operations
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    In,
    Out,
    Undirected,
}

/// Tie-breaking strategy for mode operations
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TieBreak {
    Lowest,
    Highest,
    First,
}

/// A compiled batch execution plan.
///
/// Contains all information needed to execute a loop body efficiently:
/// - Instruction sequence (topologically sorted)
/// - Number of slots needed (register count)
/// - Loop-carried variables (phi nodes)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchPlan {
    /// Ordered sequence of instructions to execute
    pub instructions: Vec<BatchInstruction>,

    /// Number of slots (registers) needed
    pub slot_count: usize,

    /// Variables that are carried across loop iterations
    /// Format: (from_slot, to_slot) - copy from_slot to to_slot at iteration end
    pub carried_slots: Vec<(SlotId, SlotId)>,

    /// Optional: name for debugging/telemetry
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl BatchPlan {
    /// Create a new batch plan
    pub fn new(
        instructions: Vec<BatchInstruction>,
        slot_count: usize,
        carried_slots: Vec<(SlotId, SlotId)>,
    ) -> Self {
        Self {
            instructions,
            slot_count,
            carried_slots,
            name: None,
        }
    }

    /// Create a batch plan with a name (for debugging)
    pub fn with_name(mut self, name: String) -> Self {
        self.name = Some(name);
        self
    }

    /// Validate the plan (check slot indices, detect common issues)
    pub fn validate(&self) -> Result<()> {
        // Check all slot references are within bounds
        for (i, instr) in self.instructions.iter().enumerate() {
            self.validate_instruction(i, instr)?;
        }

        // A phi destination must have exactly one source.
        let mut destinations = std::collections::HashSet::new();
        // Check carried slots
        for (from, to) in &self.carried_slots {
            if !destinations.insert(*to) {
                return Err(anyhow!("Duplicate carried slot destination {to}"));
            }
            if *from >= self.slot_count {
                return Err(anyhow!(
                    "Carried slot from={} exceeds slot_count={}",
                    from,
                    self.slot_count
                ));
            }
            if *to >= self.slot_count {
                return Err(anyhow!(
                    "Carried slot to={} exceeds slot_count={}",
                    to,
                    self.slot_count
                ));
            }
        }

        Ok(())
    }

    fn validate_instruction(&self, index: usize, instr: &BatchInstruction) -> Result<()> {
        let check_slot = |slot: SlotId, name: &str| -> Result<()> {
            if slot >= self.slot_count {
                Err(anyhow!(
                    "Instruction {}: {} slot {} exceeds slot_count {}",
                    index,
                    name,
                    slot,
                    self.slot_count
                ))
            } else {
                Ok(())
            }
        };

        let finite = |value: f64| -> Result<()> {
            if value.is_finite() {
                Ok(())
            } else {
                Err(anyhow!(
                    "Instruction {index}: numeric controls must be finite"
                ))
            }
        };
        match instr {
            BatchInstruction::LoadScalar { value, .. }
            | BatchInstruction::InitNodes { value, .. } => finite(*value)?,
            BatchInstruction::LoadNodeAttr { default, .. }
            | BatchInstruction::LoadEdgeAttr { default, .. } => finite(*default)?,
            BatchInstruction::Clip { min, max, .. } => {
                finite(*min)?;
                finite(*max)?;
                if min > max {
                    return Err(anyhow!("Instruction {index}: invalid clip range"));
                }
            }
            BatchInstruction::Recip { epsilon, .. }
            | BatchInstruction::Normalize { epsilon, .. } => {
                finite(*epsilon)?;
                if *epsilon < 0. {
                    return Err(anyhow!("Instruction {index}: epsilon must be non-negative"));
                }
            }
            _ => {}
        }
        match instr {
            BatchInstruction::LoadValue { dst, .. }
            | BatchInstruction::LoadNodeProp { dst, .. }
            | BatchInstruction::LoadEdgeProp { dst, .. } => check_slot(*dst, "dst"),
            BatchInstruction::StoreValue { src, .. }
            | BatchInstruction::StoreNodeProp { src, .. }
            | BatchInstruction::StoreEdgeProp { src, .. } => check_slot(*src, "src"),
            BatchInstruction::LoadScalar { dst, .. } => check_slot(*dst, "dst"),
            BatchInstruction::InitNodes { dst, .. } => check_slot(*dst, "dst"),
            BatchInstruction::LoadNodeAttr { dst, .. } => check_slot(*dst, "dst"),
            BatchInstruction::LoadEdgeAttr { dst, .. } => check_slot(*dst, "dst"),
            BatchInstruction::NodeDegree { dst } => check_slot(*dst, "dst"),
            BatchInstruction::GraphNodeCount { dst } => check_slot(*dst, "dst"),
            BatchInstruction::GraphEdgeCount { dst } => check_slot(*dst, "dst"),
            BatchInstruction::Add { dst, lhs, rhs }
            | BatchInstruction::Sub { dst, lhs, rhs }
            | BatchInstruction::Mul { dst, lhs, rhs }
            | BatchInstruction::Div { dst, lhs, rhs }
            | BatchInstruction::Min { dst, lhs, rhs }
            | BatchInstruction::Max { dst, lhs, rhs } => {
                check_slot(*dst, "dst")?;
                check_slot(*lhs, "lhs")?;
                check_slot(*rhs, "rhs")
            }
            BatchInstruction::Abs { dst, src }
            | BatchInstruction::Sqrt { dst, src }
            | BatchInstruction::Exp { dst, src }
            | BatchInstruction::Log { dst, src } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")
            }
            BatchInstruction::Clip { dst, src, .. } | BatchInstruction::Recip { dst, src, .. } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")
            }
            BatchInstruction::Pow { dst, base, exp } => {
                check_slot(*dst, "dst")?;
                check_slot(*base, "base")?;
                check_slot(*exp, "exp")
            }
            BatchInstruction::Compare { dst, lhs, rhs, .. } => {
                check_slot(*dst, "dst")?;
                check_slot(*lhs, "lhs")?;
                check_slot(*rhs, "rhs")
            }
            BatchInstruction::Where {
                dst,
                condition,
                if_true,
                if_false,
            } => {
                check_slot(*dst, "dst")?;
                check_slot(*condition, "condition")?;
                check_slot(*if_true, "if_true")?;
                check_slot(*if_false, "if_false")
            }
            BatchInstruction::ReduceScalar { dst, src, .. } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")
            }
            BatchInstruction::BroadcastScalar { dst, scalar } => {
                check_slot(*dst, "dst")?;
                check_slot(*scalar, "scalar")
            }
            BatchInstruction::Normalize { dst, src, .. } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")
            }
            BatchInstruction::UpdateInPlace { source, target, .. } => {
                check_slot(*source, "source")?;
                check_slot(*target, "target")
            }
            BatchInstruction::NeighborModeUpdate { target, .. } => check_slot(*target, "target"),
            BatchInstruction::CollectNeighborValues { dst, src, .. } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")
            }
            BatchInstruction::ModeList { dst, src, .. } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")
            }
            BatchInstruction::NeighborAggregate { dst, src, .. }
            | BatchInstruction::NeighborMode { dst, src, .. } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")
            }
            BatchInstruction::FusedNeighborMulAgg {
                dst,
                src,
                multiplier,
                ..
            } => {
                check_slot(*dst, "dst")?;
                check_slot(*src, "src")?;
                check_slot(*multiplier, "multiplier")
            }
            BatchInstruction::FusedMADD { dst, a, b, c } => {
                check_slot(*dst, "dst")?;
                check_slot(*a, "a")?;
                check_slot(*b, "b")?;
                check_slot(*c, "c")
            }
            BatchInstruction::FusedAXPY { dst, alpha, x, y } => {
                check_slot(*dst, "dst")?;
                check_slot(*alpha, "alpha")?;
                check_slot(*x, "x")?;
                check_slot(*y, "y")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_plan_validation() {
        // Valid plan
        let plan = BatchPlan::new(
            vec![
                BatchInstruction::LoadNodeProp {
                    dst: 0,
                    var_name: "ranks".to_string(),
                },
                BatchInstruction::LoadScalar {
                    dst: 1,
                    value: 0.85,
                },
                BatchInstruction::Mul {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                BatchInstruction::StoreNodeProp {
                    src: 2,
                    var_name: "ranks".to_string(),
                },
            ],
            3,            // 3 slots needed
            vec![(2, 0)], // carry slot 2 to slot 0
        );

        assert!(plan.validate().is_ok());
    }

    #[test]
    fn test_batch_plan_invalid_slot() {
        // Invalid: references slot 3 but only 3 slots (0-2) allocated
        let plan = BatchPlan::new(
            vec![BatchInstruction::LoadNodeProp {
                dst: 3,
                var_name: "ranks".to_string(),
            }],
            3,
            vec![],
        );

        assert!(plan.validate().is_err());
    }

    #[test]
    fn test_serialization() {
        let plan = BatchPlan::new(
            vec![
                BatchInstruction::LoadNodeProp {
                    dst: 0,
                    var_name: "ranks".to_string(),
                },
                BatchInstruction::Add {
                    dst: 1,
                    lhs: 0,
                    rhs: 0,
                },
            ],
            2,
            vec![],
        )
        .with_name("test_plan".to_string());

        let json = serde_json::to_string(&plan).unwrap();
        let deserialized: BatchPlan = serde_json::from_str(&json).unwrap();

        assert_eq!(plan.instructions.len(), deserialized.instructions.len());
        assert_eq!(plan.slot_count, deserialized.slot_count);
        assert_eq!(plan.name, deserialized.name);
    }
}
