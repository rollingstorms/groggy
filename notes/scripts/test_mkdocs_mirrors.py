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
            "[Current `source` and\nlimits](notes/planning/history/2026-12/shared-source-walk-2026-12-18.md#remaining-scope)"
        )
        self.assertIn(
            "[Current `source` and\nlimits](https://github.com/rollingstorms/groggy/blob/review-sha/notes/planning/history/2026-12/shared-source-walk-2026-12-18.md#remaining-scope)",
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


if __name__ == "__main__":
    unittest.main()
