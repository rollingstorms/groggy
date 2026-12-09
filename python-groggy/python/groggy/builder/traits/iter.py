"""
Control flow and iteration constructs.

This module provides IterOps for loops, convergence, and update strategies.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from groggy.builder.algorithm_builder import AlgorithmBuilder
    from groggy.builder.varhandle import VarHandle


class IterOps:
    """Control flow and iteration constructs."""

    def __init__(self, builder: "AlgorithmBuilder"):
        """
        Initialize iteration operations.

        Args:
            builder: Parent algorithm builder
        """
        self.builder = builder

    def loop(self, count: int):
        """
        Fixed iteration loop.

        Args:
            count: Number of iterations

        Returns:
            Context manager for loop body

        Example:
            >>> with builder.iterate(100):
            ...     neighbor_sum = G @ ranks
            ...     ranks = builder.var("ranks", 0.85 * neighbor_sum + 0.15 / G.N)
        """
        # Delegate to builder.iterate for now (backward compatibility)
        return self.builder.iterate(count)

    def until_converged(
        self, watched: "VarHandle", tol: float = 1e-6, max_iter: int = 1000
    ):
        """Bounded native loop with absolute maximum-change convergence.

        Watch a finite numeric scalar, node map/column or edge map. Rebind the
        watched value with ``builder.var`` inside the body. Compare before/after
        each iteration; return the final values at convergence or max_iter.
        """
        import math

        from groggy.builder.varhandle import VarHandle

        if not isinstance(watched, VarHandle) or watched.builder is not self.builder:
            raise ValueError("watched must be a handle owned by this builder")
        try:
            finite_tolerance = math.isfinite(tol)
        except (TypeError, OverflowError):
            finite_tolerance = False
        if (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float))
            or not finite_tolerance
            or tol < 0
        ):
            raise ValueError("tol must be finite and nonnegative")
        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, int)
            or not 1 <= max_iter <= 2**63 - 1
        ):
            raise ValueError("max_iter must be a positive signed 64-bit integer")
        self.builder._require_standalone_operation("until_converged()")
        return _ConvergenceContext(self.builder, watched.name, float(tol), max_iter)

    def strategy(self, mode: str = "sync") -> None:
        """Set the default visibility mode for later message-pass blocks.

        ``sync`` reads the block input (Jacobi); ``async`` reads earlier updates
        in the ordered sweep (Gauss-Seidel). Both modes run serially. An explicit
        block ``ordered`` option overrides this default. Existing blocks and
        ordinary column operations are unchanged. Defaults belong to this builder.
        """
        if not isinstance(mode, str) or mode not in ("sync", "async"):
            raise ValueError(f"Invalid strategy mode: {mode!r}")
        self.builder._require_standalone_operation("strategy()")
        self.builder._message_pass_ordered = mode == "async"


class _ConvergenceContext:
    """Record native loop controls without evaluating graph values in Python."""

    def __init__(self, builder, watched, tolerance, iterations):
        from groggy.builder.legacy_compat import LoopContext

        self.loop = LoopContext(builder, iterations)
        self.watched = watched
        self.tolerance = tolerance

    def __enter__(self):
        self.loop.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            builder = self.loop.builder
            builder.steps = builder.steps[: self.loop.start_step]
            builder.variables = self.loop.loop_vars
            if builder.use_ir:
                builder._rebuild_ir_from_steps()
            return False
        self.loop.__exit__(exc_type, exc_value, traceback)
        row = self.loop.builder.steps[-1]
        watched = self.watched
        for initial, logical in row.get("loop_vars", []):
            if initial == watched:
                watched = logical
                break
        row["watched"] = watched
        row["tolerance"] = self.tolerance
        # Preserve this context's ordinary-body lowering. Explicit supplied
        # register plans support criteria through their separate native boundary.
        row.pop("batch_plan", None)
        row.pop("_batch_optimized", None)
        if self.loop.builder.use_ir:
            self.loop.builder._rebuild_ir_from_steps()
        return False
