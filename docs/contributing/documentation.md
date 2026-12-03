# Maintaining the documentation

Groggy's documentation has four entry points: [learning guides](../NAVIGATION.md), [executable examples](../reviews/index.md), [API contracts](../api/index.md), and the [capability matrix](../api/capability-matrix.md).

## Where content belongs

| Content | Location | Purpose |
| --- | --- | --- |
| A tutorial or complete workflow | `docs/guide/`, `docs/builder/tutorials/` | Teach a task with executable examples. |
| A concept and its relationships | `docs/concepts/` | Explain the model, especially ownership and effects. |
| Class reference or behavior contract | `docs/api/` | Specify signatures, return values, domains, mutation, history and restrictions. |
| Topic overview | `docs/api/topics/` | Generated navigation to the contracts. |
| Capability status and evidence | `docs/api/capabilities.json` | Maintained evidence rendered into the capability matrix. |
| An executable feature demonstration | `docs/reviews/` | Show verified examples and record the execution context. |
| Planning, implementation progress or a completion report | `notes/planning/`, `notes/development/`, `notes/documentation/` | Record development work and open tasks. |

Existing contract URLs stay stable. The topic catalogue supplies their hierarchy without changing their addresses or making copies of their contents.

## Add or update a contract

Write the contract in `docs/api/` and add its path to the appropriate topic in `notes/documentation/reference-topics.json`. Each page belongs to one primary topic; link to related contracts within its text. The `start` list selects the first pages a reader should visit.

Run these commands from the repository root with the existing environment:

```sh
python-groggy/.venv/bin/python notes/scripts/build_documentation_reference.py
python-groggy/.venv/bin/python notes/scripts/build_documentation_reference.py --check
```

The generator updates the reference landing page, topic pages and marked API navigation block in `mkdocs.yml`. Its check rejects omitted contracts, duplicate assignments, missing pages and stale generated navigation. Edit the catalogue rather than the generated blocks.

Execute examples changed by a documentation edit using the existing repository validation tools. For the capability matrix, use its separate generator and evidence checks:

```sh
PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/build_capability_matrix.py --check
```

If MkDocs and the dependencies from `docs/requirements.txt` are already available, build the site with `mkdocs build`. Notebook downloads are linked from a Markdown landing page because the site has no notebook rendering plugin configured.

## Name execution states clearly

Use **staged** in navigation and explanatory prose for changes inside an operation before acceptance. Existing `pending-*.md` filenames refer to that state and remain valid contracts. Reserve **planned**, **deferred**, **experimental** and **restricted** for actual implementation status, with evidence and boundaries.

## Keep snapshots identifiable

Date historical inventories and reviews. A symbol's presence at runtime, a `pub` declaration, a copied docstring or an old completion percentage does not establish current correctness. Keep implementation status in the capability matrix and the detailed contracts, and place development reports under `notes/`.
