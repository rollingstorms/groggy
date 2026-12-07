"""Builder handles for native immutable graph values, distinct from numeric maps."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from groggy.builder.algorithm_builder import AlgorithmBuilder


class GraphValueHandle:
    """A plan-local immutable graph value, usable as a selection source/output."""

    def __init__(self, name: str, builder: "AlgorithmBuilder"):
        self.name = name
        self.builder = builder

    def emit(self, name: str = "graph") -> "GraphValueHandle":
        """Return a native GraphView under ``profile["outputs"][name]`` at run time."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Graph output name must be a nonempty string")
        self.builder._require_standalone_operation("graph emit()")
        self.builder.steps.append(
            {"type": "graph.emit", "source": self.name, "name": name}
        )
        return self
