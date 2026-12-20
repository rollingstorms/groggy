# Maintaining the documentation

Groggy's documentation has four entry points: [learning guides](../NAVIGATION.md), [executable examples](../reviews/index.md), [API contracts](../api/index.md), and the [capability matrix](../api/capability-matrix.md).

## Where content belongs

| Content | Location | Purpose |
| --- | --- | --- |
| A tutorial or complete workflow | `docs/guide/`, `docs/builder/tutorials/` | Teach a task with executable examples. |
| A concept and its relationships | `docs/concepts/` | Explain the model, especially ownership and effects. |
| Class reference or behavior contract | `docs/api/` | Specify signatures, return values, domains, mutation, history and restrictions. |
| Flat API reference | `docs/appendices/current-public-api-inventory.md` | Generated single-page lookup for exports, methods, parameters, descriptions and source links. |
| Topic overview | `docs/api/topics/` | Generated navigation to the contracts. |
| Capability status and evidence | `docs/api/capabilities.json` | Maintained evidence rendered into the capability matrix. |
| An executable feature demonstration | `docs/reviews/` | Show verified examples and record the execution context. |
| Planning, implementation progress or a completion report | `notes/planning/`, `notes/development/`, `notes/documentation/` | Record development work and open tasks. |

Existing contract URLs stay stable. The topic catalogue supplies their hierarchy without changing their addresses or making copies of their contents.

## Update a guide or example

Start from a task the reader can finish. State what it takes to run the example,
which release or checkout it describes, and what result to expect. Show one
complete path before introducing alternatives. Link to the API contract for
parameters and edge cases instead of repeating it in the guide.

When the distinction matters, say whether an example reads the working graph or
a captured selection, whether it changes the graph, and whether the result
survives reopening. Use measured results for performance claims and state the
workload and platform. Keep older reports as dated evidence, not current
instructions.

Run changed examples against the intended Groggy build in a fresh directory.
Check the result, not just whether the snippet exits successfully. Label
continuation snippets and expected failures so readers know what they are
running. A strict site build checks rendering and links; it does not execute
Python snippets.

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

The flat API reference has its own generator so a refresh cannot overwrite a review notebook:

```sh
PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/build_public_api_inventory.py
PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/build_public_api_inventory.py --check
```

Python signatures are inspected from the loaded in-tree extension; module definitions and Rust declarations are read from source. The page records its review date, extension version and binary fingerprint. Source presence and runtime availability remain separate from correctness evidence. The check retains the recorded date and detects changes to the generated reference.

Short descriptions missing from thin bindings can be supplied in `notes/documentation/public-api-notes.json`, together with links to the relevant contracts. The generator checks that named exports, members and contracts exist. Keep these notes consistent with implementation and executable examples.

Date historical inventories and reviews. A symbol's presence at runtime, a `pub` declaration, a copied docstring or an old completion percentage does not establish current correctness. Keep implementation status in the capability matrix and the detailed contracts, and place development reports under `notes/`.

## Keep the website synchronized

MkDocs reads **all Markdown documentation under `docs/` directly**: API reference,
guides, concepts, tutorials, appendices and historical reports. These are the same
source files, not website copies. Every Markdown page must appear in navigation;
the build rejects omitted pages, missing destinations and duplicate entries.
The API catalogue additionally assigns every API contract to one topic. Notebook
files remain linked downloads, copied with the site's other assets.

Release status, 0.6.0 release notes, release scope, the implementation checklist and
the benchmark index have canonical sources outside `docs/`. The build hook in
`notes/scripts/mkdocs_mirrors.py` reads those sources for their site pages on every
build. The files under `docs/releases/`, `docs/roadmap/` and `docs/benchmarks/` are
source pointers, not separately maintained reports. Edit the canonical document;
its next site build reflects the change without copying counts or results.
The canonical files are also watched during `mkdocs serve`.

The hook keeps links to other site pages internal, and points repository source,
planning records and result files at the build's Git revision. An optional
`extra.documentation_ref` selects an explicit source revision. Fenced examples
and inline code remain unchanged.

Validate the catalogue, mirrors and link rewriting before building:

```sh
python-groggy/.venv/bin/python notes/scripts/build_documentation_reference.py --check
python-groggy/.venv/bin/python notes/scripts/mkdocs_mirrors.py --check
python-groggy/.venv/bin/python notes/scripts/test_mkdocs_mirrors.py -v
PYTHONPATH=python-groggy/python mkdocs build --strict
```

Use the interpreter matching the in-tree extension when building with API
inspection. Install site tools from `docs/requirements.txt` into a documentation
environment if they are not available; this does not require reinstalling Groggy.

Pull requests to `main` run the Documentation workflow. It builds the in-tree
extension, checks the generated reference and publication inputs, runs mirror
and tooling tests, and builds the site with `mkdocs build --strict`. The workflow
publishes the validated site from `main` only; a PR build is not a deployment.
