"""
Attribute loading, saving, and table-like operations.

This module provides AttrOps for working with node and edge attributes.
"""

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from groggy.builder.algorithm_builder import AlgorithmBuilder

from groggy.builder.varhandle import VarHandle


class AttrOps:
    """Attribute loading, saving, and table-like operations."""

    def __init__(self, builder: "AlgorithmBuilder"):
        """
        Initialize attribute operations.

        Args:
            builder: Parent algorithm builder
        """
        self.builder = builder

    def load(self, name: str, default: Any = 0.0) -> VarHandle:
        """
        Load node attribute.

        Args:
            name: Attribute name
            default: Default value for missing attributes

        Returns:
            VarHandle with attribute values

        Example:
            >>> # Load existing node weights
            >>> weights = builder.attr.load("weight", default=1.0)
            >>> scaled = weights * 2.0
        """
        var = self.builder._new_var(f"attr_{name}")
        self.builder.steps.append(
            {
                "type": "load_attr",
                "attr_name": name,
                "default": default,
                "output": var.name,
            }
        )
        return var

    def load_edge(self, name: str, default: Any = 0.0) -> VarHandle:
        """
        Load edge attribute.

        Args:
            name: Edge attribute name
            default: Default value for missing attributes

        Returns:
            VarHandle with edge attribute values

        Example:
            >>> # Load edge weights for weighted aggregation
            >>> edge_weights = builder.attr.load_edge("weight", default=1.0)
            >>> weighted_sum = builder.graph.neighbor_agg(values, weights=edge_weights)
        """
        var = self.builder._new_var(f"edge_attr_{name}")
        self.builder.steps.append(
            {
                "type": "load_edge_attr",
                "attr_name": name,
                "default": default,
                "output": var.name,
            }
        )
        return var

    @staticmethod
    def _attachment(
        name: str, values: VarHandle, effective_at: Optional[int], kind: str
    ):
        if effective_at is not None and (
            isinstance(effective_at, bool)
            or not isinstance(effective_at, int)
            or not -(2**63) <= effective_at <= 2**63 - 1
        ):
            raise ValueError("effective_at must be a signed 64-bit integer timestamp")
        row = {"type": kind, "input": values.name, "attr_name": name}
        if effective_at is not None:
            row["effective_at"] = effective_at
        return row

    def save(self, name: str, values: VarHandle, *, effective_at: Optional[int] = None):
        """
        Save values as node attribute.

        Args:
            name: Attribute name to save to
            values: VarHandle to save
            effective_at: Explicit microsecond timestamp; None uses the engine clock

        Example:
            >>> # Compute and save PageRank
            >>> ranks = compute_pagerank(...)
            >>> builder.attr.save("pagerank", ranks)
        """
        if not isinstance(values, VarHandle) or values.builder is not self.builder:
            raise ValueError("values must be a handle owned by this builder")
        self.builder.steps.append(
            self._attachment(name, values, effective_at, "attach_attr")
        )

    def save_edge(
        self, name: str, values: VarHandle, *, effective_at: Optional[int] = None
    ):
        """
        Save edge values through the native property attachment boundary.

        Args:
            name: Edge attribute name
            values: VarHandle to save
            effective_at: Explicit microsecond timestamp; None uses the engine clock

        Example:
            >>> # Save edge weights
            >>> builder.attr.save_edge("new_weight", weights)
        """
        if not isinstance(values, VarHandle) or values.builder is not self.builder:
            raise ValueError("values must be a handle owned by this builder")
        self.builder.steps.append(
            self._attachment(name, values, effective_at, "attach_edge_attr")
        )

    def groupby(self, labels: VarHandle) -> "GroupByHandle":
        """Pin scalar node labels for per-node group aggregates.

        Aggregates broadcast back to the value handle's node IDs. For a compact
        one-row-per-group table, use the table grouping API instead.
        """
        self.builder._require_standalone_operation("groupby()")
        if not isinstance(labels, VarHandle) or labels.builder is not self.builder:
            raise ValueError("labels must be a handle owned by this builder")
        pin = self.builder._new_var("group_labels")
        self.builder.steps.append(
            {"type": "alias", "source": labels.name, "target": pin.name}
        )
        return GroupByHandle(self.builder, pin.name)


class GroupByHandle:
    """Immutable label binding; reductions return node-aligned VarHandles.

    Labels and values must have exactly matching unique node IDs in the working
    selection. Keys are typed scalar/null values. Numeric reductions skip null
    and nonnumeric cells, matching table aggregates; count includes all rows.
    """

    def __init__(self, builder: "AlgorithmBuilder", labels: str):
        self._builder = builder
        self._labels = labels

    def _aggregate(self, operation: str, values: VarHandle) -> VarHandle:
        self._builder._require_standalone_operation("group aggregation")
        if not isinstance(values, VarHandle) or values.builder is not self._builder:
            raise ValueError("values must be a handle owned by this builder")
        result = self._builder._new_var("group_" + operation)
        self._builder.steps.append(
            {
                "type": "attr.group_transform",
                "labels": self._labels,
                "values": values.name,
                "output": result.name,
                "operation": operation,
            }
        )
        return result

    def sum(self, values: VarHandle) -> VarHandle:
        """Broadcast each group's checked numeric sum (null if no numbers)."""
        return self._aggregate("sum", values)

    def mean(self, values: VarHandle) -> VarHandle:
        """Broadcast each group's f64 numeric mean (null if no numbers)."""
        return self._aggregate("mean", values)

    def min(self, values: VarHandle) -> VarHandle:
        """Broadcast each group's numeric minimum, preserving integer precision."""
        return self._aggregate("min", values)

    def max(self, values: VarHandle) -> VarHandle:
        """Broadcast each group's numeric maximum, preserving integer precision."""
        return self._aggregate("max", values)

    def count(self, values: VarHandle) -> VarHandle:
        """Broadcast each group's row count, including null/nonnumeric cells."""
        return self._aggregate("count", values)
