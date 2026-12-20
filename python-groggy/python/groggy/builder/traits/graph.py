"""
Graph topology and structural operations.

This module provides GraphOps, containing operations that work with
graph structure: degrees, neighbor aggregation, subgraphs, etc.
"""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from groggy.builder.algorithm_builder import AlgorithmBuilder
    from groggy.builder.graph_value import GraphValueHandle

from groggy.builder.varhandle import VarHandle


class GraphOps:
    """Graph topology and structural operations."""

    def __init__(self, builder: "AlgorithmBuilder"):
        """
        Initialize graph operations.

        Args:
            builder: Parent algorithm builder
        """
        self.builder = builder

    def degree(self, nodes: Optional[VarHandle] = None) -> VarHandle:
        """
        Compute node degrees.

        Args:
            nodes: Optional node variable for context (if None, computes for all nodes)

        Returns:
            VarHandle with degree for each node

        Example:
            >>> # Get degrees for all nodes
            >>> degrees = builder.graph.degree()
            >>>
            >>> # Or via VarHandle fluent method
            >>> nodes = builder.init_nodes(1.0)
            >>> degrees = nodes.degrees()
        """
        var = self.builder._new_var("degrees")

        # For IR mode, we don't need a dummy source
        source_name = nodes.name if nodes else None

        if not source_name:
            # If no source provided, create a dummy one
            dummy = self.builder.init_nodes(0.0)
            source_name = dummy.name

        if self.builder.use_ir and self.builder.ir_graph is not None:
            from groggy.builder.ir.nodes import GraphIRNode, IRDomain

            node = GraphIRNode(
                node_id=self.builder.ir_graph.new_node_id(),
                op_type="degree",
                inputs=[source_name] if source_name else [],
                output=var.name,
            )
            self.builder._add_ir_node(node)
        else:
            step = {"type": "node_degree", "output": var.name, "source": source_name}
            self.builder.steps.append(step)

        return var

    def node_degree(self, nodes: Optional[VarHandle] = None) -> VarHandle:
        """
        Backward-compatible alias for degree().
        """
        return self.degree(nodes)

    def neighbor_agg(
        self, values: VarHandle, agg: str = "sum", weights: Optional[VarHandle] = None,
        *, direction: str = "in",
    ) -> VarHandle:
        """
        Aggregate neighbor values for each node.

        For each node, aggregates values from its neighbors. Optionally
        applies weights to neighbor contributions.

        Args:
            values: Node values to aggregate
            agg: Aggregation type: 'sum', 'mean', 'min', 'max', 'mode'
            weights: Optional per-node multipliers for sum aggregation
            direction: Standalone traversal direction: in, out, or undirected

        Returns:
            VarHandle for aggregated neighbor values

        Note: Also accessible via G @ values for sum aggregation

        Example:
            >>> # PageRank: sum neighbor contributions
            >>> neighbor_sum = builder.graph.neighbor_agg(contrib, "sum")
            >>>
            >>> # Or using matrix operator
            >>> neighbor_sum = G @ contrib
            >>>
            >>> # With weights
            >>> weighted = builder.graph.neighbor_agg(ranks, "sum", weights=node_weights)
        """
        var = self.builder._new_var("neighbor_agg")

        if self.builder.use_ir and self.builder.ir_graph is not None:
            from groggy.builder.ir.nodes import GraphIRNode, IRDomain

            inputs = [values.name]
            if weights is not None:
                inputs.append(weights.name)

            node = GraphIRNode(
                node_id=self.builder.ir_graph.new_node_id(),
                op_type="neighbor_agg",
                inputs=inputs,
                output=var.name,
                agg=agg,
                direction=direction,
                **({"weights": weights.name} if weights is not None else {}),
            )
            self.builder._add_ir_node(node)
        else:
            step = {
                "type": "core.neighbor_agg",
                "source": values.name,
                "agg": agg,
                "direction": direction,
                "output": var.name,
            }
            if weights is not None:
                step["weights"] = weights.name
            self.builder.steps.append(step)

        return var

    def collect_neighbor_values(
        self, values: VarHandle, include_self: bool = True
    ) -> VarHandle:
        """
        Collect neighbor values into lists for each node.

        For each node, gathers all neighbor values into a list. Used for
        algorithms like LPA that need to find the most common neighbor value.

        Args:
            values: Node values to collect
            include_self: Whether to include the node's own value in the list

        Returns:
            VarHandle for lists of neighbor values

        Example:
            >>> # LPA: collect neighbor labels (including self)
            >>> labels = builder.init_nodes(unique=True)
            >>> neighbor_labels = builder.graph.collect_neighbor_values(labels, include_self=True)
            >>> most_common = builder.core.mode(neighbor_labels)
        """
        var = self.builder._new_var("neighbor_values")

        if self.builder.use_ir and self.builder.ir_graph is not None:
            from groggy.builder.ir.nodes import CoreIRNode

            node = CoreIRNode(
                node_id=self.builder.ir_graph.new_node_id(),
                op_type="collect_neighbor_values",
                inputs=[values.name],
                output=var.name,
                include_self=include_self,
            )
            self.builder._add_ir_node(node)
        else:
            self.builder.steps.append(
                {
                    "type": "core.collect_neighbor_values",  # Keep same step type
                    "source": values.name,
                    "include_self": include_self,
                    "output": var.name,
                }
            )
        return var

    def neighbor_mode_update(
        self,
        target: VarHandle,
        include_self: bool = True,
        tie_break: str = "lowest",
        ordered: bool = True,
    ) -> VarHandle:
        """
        Update labels in-place by taking the mode of neighbor labels.

        This mirrors asynchronous LPA semantics where nodes update sequentially
        using the most common neighbor label (with optional self inclusion) and
        deterministic ordering.

        Args:
            target: Label map to update in place
            include_self: Whether to include the node's current label in the vote
            tie_break: 'lowest', 'highest', or 'keep' for first occurrence
            ordered: Process nodes in sorted order if True (recommended for determinism)

        Returns:
            VarHandle for updated labels (same as target)

        Example:
            >>> # Asynchronous LPA
            >>> labels = builder.init_nodes(unique=True)
            >>> with builder.iterate(10):
            ...     labels = builder.graph.neighbor_mode_update(
            ...         labels,
            ...         include_self=True,
            ...         ordered=True
            ...     )
        """
        self.builder.steps.append(
            {
                "type": "core.neighbor_mode_update",  # Keep same step type
                "target": target.name,
                "include_self": include_self,
                "tie_break": tie_break,
                "ordered": ordered,
                "output": target.name,
            }
        )
        return target

    def neighbors(
        self, nodes: VarHandle, *, direction: str = "out", unique: bool = False
    ) -> VarHandle:
        """Sorted neighbor-ID lists keyed by the input node map/column's IDs.

        Input values are ignored; this is not a mask. Only selected edges are
        traversed. Directed graphs default to outgoing neighbors; undirected
        graphs traverse both endpoints. Parallel edge occurrences are retained,
        with self loops once per edge, unless ``unique=True`` is requested.
        """
        if not isinstance(nodes, VarHandle) or nodes.builder is not self.builder:
            raise ValueError("Neighbor source must be a handle owned by this builder")
        if direction not in ("in", "incoming", "out", "outgoing", "undirected", "both"):
            raise ValueError("direction must be in, out or undirected")
        if not isinstance(unique, bool):
            raise TypeError("unique must be boolean")
        self.builder._require_standalone_operation("neighbors()")
        var = self.builder._new_var("neighbors")
        self.builder.steps.append(
            {
                "type": "graph.neighbor_ids",
                "source": nodes.name,
                "output": var.name,
                "direction": direction,
                "unique": unique,
            }
        )
        return var

    def capture(self, *, staged: bool = False) -> "GraphValueHandle":
        """Pin the invocation selection as an immutable native graph value.

        Default captures exclude unpublished changes. ``staged=True`` explicitly
        includes pending changes and requires persistent atomic execution.
        """
        from groggy.builder.graph_value import GraphValueHandle

        if not isinstance(staged, bool):
            raise TypeError("staged must be boolean")
        self.builder._require_standalone_operation("capture()")
        var = self.builder._new_var("graph_capture")
        self.builder.steps.append({"type": "graph.capture_staged" if staged else "graph.capture", "output": var.name})
        return GraphValueHandle(var.name, self.builder)

    def subgraph(self, node_mask: VarHandle, *, source: Optional["GraphValueHandle"] = None) -> "GraphValueHandle":
        """Induce an immutable graph from a numeric 0/1 node mask.

        Only selected source edges with both endpoints included survive. Missing
        mask keys exclude nodes; all supplied keys must belong to the source,
        even when their value is zero. The default source is an ordinary capture;
        pass ``capture(staged=True)`` explicitly for pending values/topology.
        """
        from groggy.builder.graph_value import GraphValueHandle

        if not isinstance(node_mask, VarHandle) or node_mask.builder is not self.builder:
            raise ValueError("node_mask must be a handle owned by this builder")
        if source is not None and (not isinstance(source, GraphValueHandle) or source.builder is not self.builder):
            raise ValueError("source must be a graph value owned by this builder")
        self.builder._require_standalone_operation("subgraph()")
        if source is None:
            source = self.capture()
        var = self.builder._new_var("subgraph")
        self.builder.steps.append({"type": "graph.select_mask", "source": source.name, "mask": node_mask.name, "output": var.name})
        return GraphValueHandle(var.name, self.builder)

    def connected_components(self, *, mode: str = "undirected") -> VarHandle:
        """Canonical component labels for every node in the selected graph.

        Default/weak modes ignore orientation; strong mode respects directed
        reachability. Integer labels start at zero in smallest-member-ID order.
        The operation computes values only; save them explicitly if desired.
        """
        if mode not in ("undirected", "weak", "strong"):
            raise ValueError("mode must be undirected, weak or strong")
        self.builder._require_standalone_operation("connected_components()")
        var = self.builder._new_var("components")
        self.builder.steps.append(
            {"type": "graph.component_labels", "output": var.name, "mode": mode}
        )
        return var

    def shortest_paths(
        self, sources: VarHandle, weights: Optional[VarHandle] = None
    ) -> VarHandle:
        """Nearest-source distances from a numeric 0/1 node mask.

        Returns reachable nodes only, including sources at zero. Without weights
        distances are integer hops; an edge-weight map selects nonnegative f64
        Dijkstra distances (missing weights default to one). Traversal follows
        graph direction and selected edge instances. Save results explicitly.
        """
        for value in (sources, weights):
            if value is not None and (
                not isinstance(value, VarHandle) or value.builder is not self.builder
            ):
                raise ValueError("Path inputs must be handles owned by this builder")
        if sources is None:
            raise ValueError("Source mask must be a handle owned by this builder")
        self.builder._require_standalone_operation("shortest_paths()")
        var = self.builder._new_var("distances")
        step = {
            "type": "graph.mask_shortest_paths",
            "source": sources.name,
            "output": var.name,
        }
        if weights is not None:
            step["weights"] = weights.name
        self.builder.steps.append(step)
        return var
