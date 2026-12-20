# Documentation maintenance

All Markdown under `docs/` is built directly into the site and must be included
in navigation, including non-API guides, tutorials and historical reports.

The MkDocs site renders canonical release, roadmap and benchmark documents at
build time through `notes/scripts/mkdocs_mirrors.py`; it does not keep separate
copies of their status or results. See the contributor guide's synchronization
section. Check source coverage and routing with:

```sh
python-groggy/.venv/bin/python notes/scripts/mkdocs_mirrors.py --check
python-groggy/.venv/bin/python notes/scripts/test_mkdocs_mirrors.py -v
```

The reader entry point is [the documentation map](../../docs/NAVIGATION.md). Contributor instructions live in [documentation maintenance](../../docs/contributing/documentation.md).

`reference-topics.json` assigns each class/reference contract in `docs/api/` to one topic, with a description and suggested starting pages. It drives the topic indexes and the marked API section of `mkdocs.yml`:

```sh
python-groggy/.venv/bin/python notes/scripts/build_documentation_reference.py
python-groggy/.venv/bin/python notes/scripts/build_documentation_reference.py --check
```

The check validates full top-level API contract coverage, unique assignments, starting-page membership, generated link destinations and reproducible output. Capability support and evidence remain owned by `docs/api/capabilities.json` and its separate generator.

Keep documentation maintenance instructions here and settled behavior in `docs/`. Superseded completion/build reports are retained in Git history, rather than another checked-in archive.

Current class-reference tables are maintained by
`notes/scripts/build_class_api_reference.py` and its `--check` mode. Regeneration
preserves manual explanations and distinguishes properties, exposed callables and
explicit unsupported entry points. It replaces the old test-probe check/cross
snapshots; behavior claims remain in the capability matrix and method contracts.

The current [flat API reference](../../docs/appendices/current-public-api-inventory.md) is maintained alongside the topic reference:

```sh
PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/build_public_api_inventory.py
PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/build_public_api_inventory.py --check
```

Its generator refreshes the reference independently of historical notebooks. It records runtime signatures and source definitions without treating discovery as correctness certification.

The full inventory Markdown remains the canonical generated source. During site
builds, `mkdocs_mirrors.py` renders its URL as a lightweight index and creates
bounded reference pages and a byte-identical download in memory. These files are
not duplicated in the checkout. Site search includes every generated reference
page, and old `#export-...` bookmarks route to their new page. Add rendering
coverage to `test_mkdocs_mirrors.py` when changing that split or link routing.
