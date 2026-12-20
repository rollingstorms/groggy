"""Class references must reflect current members without inventing support."""

import ast
import importlib.util
from pathlib import Path
import re

import groggy as gr
import groggy.algorithms as algos
import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "class_api_reference", ROOT / "notes/scripts/build_class_api_reference.py"
)
REFERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REFERENCE)


def test_member_tables_and_remaining_legacy_markers_are_current():
    assert len(REFERENCE.PAGES) == 13
    for path, generated in REFERENCE.outputs().items():
        assert path.read_text() == generated, path
    assert not [
        path
        for path in (ROOT / "docs").rglob("*.md")
        if "Method failed in testing or not yet validated" in path.read_text()
    ]


def test_property_signatures_are_not_presented_as_calls():
    records = {
        name: (kind, signature)
        for name, kind, signature in REFERENCE.members("GraphMatrix")
    }
    assert records["is_square"] == ("Property", "is_square")
    assert records["shape"] == ("Property", "shape")
    assert records["from_data"][0] == "Class method"


def test_actual_unsupported_constructor_stays_explicit():
    rendered = REFERENCE.render("GraphMatrix", REFERENCE.PAGES["graphmatrix"][1])
    row = next(
        line
        for line in rendered.splitlines()
        if line.startswith("| `from_graph_attributes(")
    )
    assert "**Unsupported**" in row
    with pytest.raises(NotImplementedError):
        gr.GraphMatrix.from_graph_attributes(gr.Graph(), ["score"], [])


def test_removed_method_is_not_listed_as_available():
    assert not hasattr(gr.Graph(), "neighborhood_statistics")
    assert not any(
        name == "neighborhood_statistics" for name, _, _ in REFERENCE.members("Graph")
    )


def test_member_regeneration_preserves_manual_explanations():
    text = "# Class\n\n## Complete Method Reference\n\nOld table\n\n---\n\n## Details\n\nUseful explanation.\n"
    generated = REFERENCE.replace_section(text, "Fresh table\n\n")
    assert generated.startswith("# Class\n\nFresh table")
    assert generated.endswith("## Details\n\nUseful explanation.\n")


def test_algorithm_examples_reference_the_public_namespace():
    checked = 0
    for path in (ROOT / "docs").rglob("*.md"):
        for source in re.findall(r"```python\n(.*?)```", path.read_text(), re.S):
            if "import groggy.algorithms as algos" not in source:
                continue
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Attribute):
                    continue
                parts, value = [], node
                while isinstance(value, ast.Attribute):
                    parts.append(value.attr)
                    value = value.value
                if not isinstance(value, ast.Name) or value.id != "algos":
                    continue
                resolved = algos
                for part in reversed(parts):
                    assert hasattr(resolved, part), (path, parts)
                    resolved = getattr(resolved, part)
                checked += 1
    assert checked > 20


def test_algorithm_guide_examples_execute_in_document_order():
    path = ROOT / "docs/guide/algorithms.md"
    scope = {"__name__": "__main__"}
    examples = re.findall(r"```python\n(.*?)```", path.read_text(), re.S)
    assert len(examples) >= 13
    for source in examples:
        exec(compile(source, str(path), "exec"), scope)
