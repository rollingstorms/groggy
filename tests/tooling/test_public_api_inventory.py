"""An API inventory check compares API content across equivalent rebuilds."""

import importlib.util
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "public_api_inventory", ROOT / "notes/scripts/build_public_api_inventory.py"
)
INVENTORY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = INVENTORY
SPEC.loader.exec_module(INVENTORY)


@pytest.fixture
def inventory_copy(tmp_path, monkeypatch):
    path = tmp_path / "inventory.md"
    # Use the current runtime's import layout (in-tree or unpacked wheel).
    # The check must distinguish API changes from a later binary rebuild.
    path.write_text(INVENTORY.generate("2026-12-18"))
    monkeypatch.setattr(INVENTORY, "OUTPUT", path)
    monkeypatch.setattr(
        INVENTORY.hashlib, "sha256",
        lambda data: SimpleNamespace(hexdigest=lambda: "0" * 64),
    )
    return path


def test_equivalent_rebuild_keeps_recorded_binary_provenance(inventory_copy, monkeypatch):
    recorded = inventory_copy.read_text()
    monkeypatch.setattr(sys, "argv", ["inventory", "--check"])
    INVENTORY.main()
    assert inventory_copy.read_text() == recorded


def test_rebuild_metadata_does_not_hide_missing_api_content(inventory_copy, monkeypatch):
    text = inventory_copy.read_text()
    text, removed = re.subn(r"^### `groggy\.Graph`$", "", text, count=1, flags=re.M)
    assert removed == 1
    inventory_copy.write_text(text)
    monkeypatch.setattr(sys, "argv", ["inventory", "--check"])
    with pytest.raises(SystemExit, match="inventory is stale"):
        INVENTORY.main()


def test_regeneration_records_the_current_binary(inventory_copy):
    generated = INVENTORY.generate("2026-12-18")
    assert f"Extension fingerprint (SHA-256): `{'0' * 64}`" in generated


def test_generated_method_does_not_inherit_version_specific_object_prose(monkeypatch):
    def generated_eq(self, other):
        return self is other

    monkeypatch.setattr(INVENTORY.inspect, "getdoc", lambda value: "Return self==value.")
    assert INVENTORY.summary(generated_eq) == "No short description supplied; see source."


@pytest.mark.parametrize("doc", ["Return key in self.", "Return bool(key in self)."])
def test_equivalent_cpython_contains_descriptions_have_one_rendering(doc):
    assert INVENTORY.summary(SimpleNamespace(__doc__=doc)) == "Return key in self."


def test_library_specific_descriptions_are_preserved():
    def documented():
        """Check keys in the captured graph state."""

    assert INVENTORY.summary(documented) == "Check keys in the captured graph state."
