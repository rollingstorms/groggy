# Documentation maintenance

The reader entry point is [the documentation map](../../docs/NAVIGATION.md). Contributor instructions live in [documentation maintenance](../../docs/contributing/documentation.md).

`reference-topics.json` assigns each class/reference contract in `docs/api/` to one topic, with a description and suggested starting pages. It drives the topic indexes and the marked API section of `mkdocs.yml`:

```sh
python-groggy/.venv/bin/python notes/scripts/build_documentation_reference.py
python-groggy/.venv/bin/python notes/scripts/build_documentation_reference.py --check
```

The check validates full top-level API contract coverage, unique assignments, starting-page membership, generated link destinations and reproducible output. Capability support and evidence remain owned by `docs/api/capabilities.json` and its separate generator.

Historical documentation completion/build reports belong in `archive/`, with dates. They are development records, not current user reference or correctness evidence.
