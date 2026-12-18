# Executable examples

The [Groggy language atlas](groggy-language-atlas.ipynb) demonstrates the library through 30 short recipes and a primitive dictionary. Its 40 code cells were executed against the in-tree environment on 2 December 2026.

Start with graph generation and bulk properties, then follow captured views through filters, queries, traversal, paths, set operations and custom samplers. Later recipes connect the same primitives to tables, matrices, gradients, atomic execution, temporal reads, branches, retained groups and storage.

| To find | Open |
| --- | --- |
| Small executable examples and combinations | [Language atlas notebook](groggy-language-atlas.ipynb) |
| A class or a detailed behavior contract | [API reference by topic](../api/index.md) |
| What is verified, restricted or still open | [Capability matrix](../api/capability-matrix.md) |
| Captures, owners and explicit writes | [Views and ownership](../concepts/views-and-ownership.md) |

The notebook is available as a downloadable Jupyter file. Open it with the repository's existing Python environment to inspect outputs or rerun it. From the repository root:

```sh
PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/execute_current_review.py docs/reviews/groggy-language-atlas.ipynb
```

The earlier implementation review is a [historical snapshot](history.md). The [flat API reference](../appendices/current-public-api-inventory.md) is maintained against the current runtime and sources.
