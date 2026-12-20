"""Protect canonical-document rendering and repository/site link boundaries."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mkdocs_mirrors as mirror


class MirrorLinks(unittest.TestCase):
    def render(self, text, source="RELEASE_STATUS.md", output="releases/status.md"):
        return mirror.rewrite_markdown(
            text,
            mirror.ROOT / source,
            mirror.ROOT / "docs" / output,
            "https://github.com/rollingstorms/groggy",
            "review-sha",
            strict=True,
        )

    def test_site_destinations_and_other_mirrors_remain_internal(self):
        result = self.render(
            "[API](docs/api/graph-archives.md#portable) "
            "[Notes](RELEASE_NOTES_0.6.0.md) [Self](#current)"
        )
        self.assertEqual(
            result,
            "[API](../api/graph-archives.md#portable) [Notes](0.6.0.md) [Self](#current)",
        )

    def test_multiline_labels_and_inline_code_in_labels_rebase(self):
        result = self.render(
            "[Current `source` and\nlimits](notes/planning/release-read-inventory-2026-12-16.md#exit-gate)"
        )
        self.assertIn(
            "[Current `source` and\nlimits](https://github.com/rollingstorms/groggy/blob/review-sha/notes/planning/release-read-inventory-2026-12-16.md#exit-gate)",
            result,
        )

    def test_reference_definitions_preserve_titles_and_fragments(self):
        self.assertEqual(
            self.render(
                '[guide]: docs/api/graph-archives.md#portable "Archive guide"\n'
            ),
            '[guide]: ../api/graph-archives.md#portable "Archive guide"\n',
        )

    def test_examples_and_external_links_are_unchanged(self):
        text = (
            '```python\n"[literal](not-a-file.md)"\n```\n'
            "~~~markdown\n[example](not-a-file.md)\n~~~\n"
            "`[literal](not-a-file.md)` [web](https://example.com/path?q=1#part)\n"
        )
        self.assertEqual(self.render(text), text)

    def test_ordinary_pages_route_repository_links_to_reviewed_source(self):
        result = self.render(
            "[source](../../src/storage/retained_group.rs#L1)",
            "docs/api/graph-archives.md",
            "api/graph-archives.md",
        )
        self.assertIn(
            "https://github.com/rollingstorms/groggy/blob/review-sha/src/storage/retained_group.rs#L1",
            result,
        )

    def test_build_hook_reads_the_canonical_source_instead_of_wrapper_text(self):
        page = SimpleNamespace(
            file=SimpleNamespace(
                src_path="releases/status.md",
                abs_src_path=str(mirror.ROOT / "docs/releases/status.md"),
            )
        )
        result = mirror.on_page_markdown(
            "outdated wrapper",
            page,
            {
                "repo_url": "https://github.com/rollingstorms/groggy",
                "extra": {"documentation_ref": "review-sha"},
            },
            None,
        )
        self.assertNotIn("outdated wrapper", result)
        self.assertTrue(
            result.startswith(
                (mirror.ROOT / "RELEASE_STATUS.md").read_text().splitlines()[0]
            )
        )
        self.assertIn("Canonical source: [RELEASE_STATUS.md]", result)

    def test_missing_canonical_targets_fail_instead_of_silently_publishing(self):
        with self.assertRaisesRegex(ValueError, "Missing canonical document link"):
            self.render("[missing](does-not-exist.md)")

    def test_new_non_api_page_must_be_in_navigation(self):
        with tempfile.TemporaryDirectory() as folder:
            docs = Path(folder)
            (docs / "guide.md").write_text("# New guide\n")
            with self.assertRaisesRegex(ValueError, "omitted=.*guide.md"):
                mirror.check_markdown_navigation(docs, [])
            self.assertEqual(mirror.check_markdown_navigation(docs, ["guide.md"]), 1)

    def test_navigation_rejects_missing_pages_and_duplicate_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            docs = Path(folder)
            (docs / "guide.md").write_text("# Guide\n")
            with self.assertRaisesRegex(ValueError, "missing=.*missing.md"):
                mirror.check_markdown_navigation(docs, ["guide.md", "missing.md"])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                mirror.check_markdown_navigation(docs, ["guide.md", "guide.md"])


class InventoryPagination(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (mirror.ROOT / "docs" / mirror.INVENTORY).read_text()
        cls.pages, cls.anchors, cls.groups = mirror.inventory_pages(cls.source)

    def setUp(self):
        mirror._inventory_pages.update(self.pages)
        mirror._inventory_anchors.update(self.anchors)

    def tearDown(self):
        mirror._inventory_pages.clear()
        mirror._inventory_anchors.clear()

    def test_download_is_the_complete_unchanged_inventory(self):
        self.assertEqual(self.pages[mirror.INVENTORY_DOWNLOAD], self.source)

    def test_every_api_table_row_is_preserved_exactly_once(self):
        from collections import Counter

        original = Counter(
            line for line in self.source.splitlines() if line.startswith("|")
        )
        rendered = Counter(
            line
            for uri, text in self.pages.items()
            if uri.endswith(".md") and uri != mirror.INVENTORY
            for line in text.splitlines()
            if line.startswith("|")
        )
        self.assertEqual(rendered, original)

    def test_rendered_pages_and_landing_have_bounded_content(self):
        self.assertLess(len(self.pages[mirror.INVENTORY].encode()), 32 * 1024)
        for uri, text in self.pages.items():
            if uri.endswith(".md") and uri != mirror.INVENTORY:
                self.assertLessEqual(
                    len(text.encode()), mirror.INVENTORY_LIMIT + 2048, uri
                )

    def test_all_exports_have_bookmark_destinations(self):
        import re

        exports = re.findall(r'<a id="(export-[^"]+)"', self.source)
        self.assertGreater(len(exports), 0)
        self.assertEqual(
            len(exports), sum(key.startswith("export-") for key in self.anchors)
        )
        for anchor in exports:
            uri = self.anchors[anchor]
            self.assertIn(f'<a id="{anchor}"', self.pages[uri])
            self.assertIn(
                f"#{anchor}){{ #{anchor} .api-reference-link }}",
                self.pages[mirror.INVENTORY],
            )

    def test_alias_fragments_route_to_the_page_holding_the_export(self):
        destination = mirror.ROOT / "docs" / "appendices/api-inventory/other.md"
        expected = Path(self.anchors["export-Graph"]).name + "#export-Graph"
        actual = mirror.rewrite_target(
            "#export-Graph",
            mirror.ROOT / "docs" / mirror.INVENTORY,
            destination,
            "https://github.com/rollingstorms/groggy",
            "test",
        )
        self.assertEqual(actual, expected)
        self.assertEqual(
            mirror.rewrite_target(
                "https://example.com#export-Graph",
                mirror.ROOT / "docs" / mirror.INVENTORY,
                destination,
                "https://github.com/rollingstorms/groggy",
                "test",
            ),
            "https://example.com#export-Graph",
        )

    def test_virtual_reference_pages_resolve_in_strict_links(self):
        uri = self.anchors["export-Graph"]
        result = mirror.rewrite_markdown(
            f"[Graph](api-inventory/{Path(uri).name}#export-Graph)",
            mirror.ROOT / "docs" / mirror.INVENTORY,
            mirror.ROOT / "docs" / mirror.INVENTORY,
            "https://github.com/rollingstorms/groggy",
            "test",
            strict=True,
        )
        self.assertEqual(
            result, f"[Graph](api-inventory/{Path(uri).name}#export-Graph)"
        )

    def test_generated_page_keeps_metadata_stripped_by_mkdocs(self):
        page = SimpleNamespace(
            file=SimpleNamespace(
                src_path=self.anchors["export-Graph"],
                abs_src_path=None,
            )
        )
        result = mirror.on_page_markdown(
            "# Parsed page\n\nAlready stripped of YAML metadata.\n",
            page,
            {"repo_url": "https://github.com/rollingstorms/groggy"},
            None,
        )
        self.assertTrue(result.startswith("# Parsed page\n"))
        self.assertNotIn("hide: [toc]", result)

    def test_build_rejects_a_regression_to_oversized_rendered_html(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "index.html"
            output.write_text("<h1>Reference</h1>")
            files = {mirror.INVENTORY: SimpleNamespace(abs_dest_path=str(output))}
            with patch.dict(mirror._inventory_outputs, files, clear=True):
                mirror.on_post_build({})
                output.write_bytes(b"x" * (mirror.INVENTORY_LANDING_HTML_LIMIT + 1))
                with self.assertRaisesRegex(ValueError, "mobile HTML budget"):
                    mirror.on_post_build({})


if __name__ == "__main__":
    unittest.main()
