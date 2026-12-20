# Executable examples

Start with the [quickstart](../quickstart.md) if you want a single graph
that you can build, query, and reopen. Use the
[embedded core workflow](../api/core-release-workflow.md) for a longer
example that includes rejected writes, history, and recovery.

The [Groggy language atlas](groggy-language-atlas.ipynb) demonstrates the library through 30 short recipes and a primitive dictionary. Its 40 code cells were executed against the in-tree environment on 2 December 2026.

Start with graph generation and bulk properties, then follow captured views through filters, queries, traversal, paths, set operations and custom samplers. Later recipes connect the same primitives to tables, matrices, gradients, atomic execution, temporal reads, branches, retained groups and storage.

| To find | Open |
| --- | --- |
| Small executable examples and combinations | [Language atlas notebook](groggy-language-atlas.ipynb) |
| A class or a detailed behavior contract | [API reference by topic](../api/index.md) |
| What is verified, restricted or still open | [Capability matrix](../api/capability-matrix.md) |
| Captures, owners and explicit writes | [Views and ownership](../concepts/views-and-ownership.md) |

Download the notebook to inspect the recorded outputs. To rerun it, use the
repository's in-tree extension and its matching Python environment. From the
repository root:

```sh
PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/execute_current_review.py docs/reviews/groggy-language-atlas.ipynb
```

The earlier implementation review is a [historical snapshot](history.md). The [flat API reference](../appendices/current-public-api-inventory.md) is maintained against the current runtime and sources.
