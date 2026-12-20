"""Render canonical repository documents in MkDocs without maintaining copies."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = "appendices/current-public-api-inventory.md"
INVENTORY_LIMIT = 48 * 1024
INVENTORY_DOWNLOAD = "appendices/api-inventory/full-reference.txt"
INVENTORY_LANDING_HTML_LIMIT = 200 * 1024
INVENTORY_PAGE_HTML_LIMIT = 300 * 1024
_inventory_pages = {}
_inventory_anchors = {}
_inventory_outputs = {}
MIRRORS = {
    "releases/status.md": "RELEASE_STATUS.md",
    "releases/0.6.0.md": "RELEASE_NOTES_0.6.0.md",
    "releases/scope.md": "notes/planning/release-split-2026-12-15.md",
    "roadmap/checklist.md": "notes/planning/graph-engine-flat-checklist.md",
    "benchmarks/index.md": "benches/README.md",
}
INLINE = re.compile(r"(?P<prefix>!?\[[^\]]*\]\()(?P<target><[^>\n]*>|[^\s)]+)")
REFERENCE = re.compile(
    r"^(?P<prefix>\s{0,3}\[[^\]\n]+\]:\s*)(?P<target><[^>\n]*>|\S+)", re.M
)
HTML = re.compile(r"""(?P<prefix>\b(?:href|src)=["'])(?P<target>[^"']+)(?=["'])""")


@lru_cache(maxsize=1)
def revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "main"


def rewrite_target(
    target, source, destination, repo_url, ref, *, image=False, strict=False
):
    angled = target.startswith("<") and target.endswith(">")
    raw = target[1:-1] if angled else target
    url = urlsplit(raw)
    if (
        not url.scheme
        and not url.netloc
        and not url.path
        and url.fragment in _inventory_anchors
        and source == ROOT / "docs" / INVENTORY
    ):
        output = ROOT / "docs" / _inventory_anchors[url.fragment]
        if output != destination:
            path = quote(
                Path(os.path.relpath(output, destination.parent)).as_posix(), safe="/"
            )
            return urlunsplit(("", "", path, url.query, url.fragment))
    if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
        return target
    resolved = (source.parent / unquote(url.path)).resolve()
    try:
        relative = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return target
    virtual = relative.startswith("docs/") and relative[5:] in _inventory_pages
    if not resolved.exists() and not virtual:
        if strict:
            raise ValueError(f"Missing canonical document link in {source}: {target}")
        return target
    mirrored = next(
        (name for name, origin in MIRRORS.items() if origin == relative), None
    )
    if mirrored or relative.startswith("docs/"):
        output = ROOT / "docs" / mirrored if mirrored else resolved
        path = quote(
            Path(os.path.relpath(output, destination.parent)).as_posix(), safe="/"
        )
    else:
        kind = "raw" if image else "tree" if resolved.is_dir() else "blob"
        path = f"{repo_url.rstrip('/')}/{kind}/{quote(ref, safe='')}/{quote(relative, safe='/')}"
    rewritten = urlunsplit(("", "", path, url.query, url.fragment))
    return f"<{rewritten}>" if angled else rewritten


def rewrite_markdown(text, source, destination, repo_url, ref, *, strict=False):
    """Rebase prose links while leaving fenced examples and inline code alone."""

    def prose(block):
        protected = []

        def protect(match):
            protected.append(match.group(0))
            return f"\x00GROGGY_CODE_{len(protected) - 1}\x00"

        block = re.sub(r"(`+)(.*?)\1(?!`)", protect, block, flags=re.S)

        def replace(match):
            prefix = match.group("prefix")
            return prefix + rewrite_target(
                match.group("target"),
                source,
                destination,
                repo_url,
                ref,
                image=prefix.startswith("!") or prefix.startswith("src="),
                strict=strict,
            )

        block = HTML.sub(replace, REFERENCE.sub(replace, INLINE.sub(replace, block)))
        return re.sub(
            r"\x00GROGGY_CODE_(\d+)\x00",
            lambda match: protected[int(match.group(1))],
            block,
        )

    result = []
    pending = []
    fence = None
    for line in text.splitlines(keepends=True):
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\n"))
        if match:
            marker, tail = match.groups()
            if fence is None:
                result.append(prose("".join(pending)))
                pending = []
                fence = marker
            elif (
                marker[0] == fence[0] and len(marker) >= len(fence) and not tail.strip()
            ):
                fence = None
            result.append(line)
        elif fence:
            result.append(line)
        else:
            pending.append(line)
    result.append(prose("".join(pending)))
    return "".join(result)


def check_markdown_navigation(docs_dir, targets):
    """Every Markdown document must be discoverable, including non-API guides."""
    actual = {path.relative_to(docs_dir).as_posix() for path in docs_dir.rglob("*.md")}
    if len(targets) != len(set(targets)):
        raise ValueError("Duplicate Markdown navigation targets")
    omitted = actual - set(targets)
    missing = set(targets) - actual
    if omitted or missing:
        raise ValueError(
            f"Incomplete documentation navigation: omitted={sorted(omitted)}; "
            f"missing={sorted(missing)}"
        )
    return len(actual)


def check_sources():
    nav = (ROOT / "mkdocs.yml").read_text()
    targets = re.findall(r":\s*([\w/.-]+\.md)\s*$", nav, re.M)
    check_markdown_navigation(ROOT / "docs", targets)
    for uri, origin in MIRRORS.items():
        if uri not in targets or not (ROOT / "docs" / uri).is_file():
            raise ValueError(f"Missing site mirror/navigation: {uri}")
        text = (ROOT / origin).read_text()
        rewrite_markdown(
            text,
            ROOT / origin,
            ROOT / "docs" / uri,
            "https://github.com/rollingstorms/groggy",
            revision(),
            strict=True,
        )
    catalogue = json.loads(
        (ROOT / "notes/documentation/reference-topics.json").read_text()
    )
    listed = [page for topic in catalogue for page in topic["pages"]]
    actual = {
        "api/" + p.name
        for p in (ROOT / "docs/api").glob("*.md")
        if p.name not in {"index.md", "capability-matrix.md"}
    }
    if len(set(listed)) != len(listed) or set(listed) != actual:
        raise ValueError("API catalogue does not cover every contract exactly once")
    if not actual <= set(targets):
        raise ValueError(
            f"API contracts missing from site navigation: {sorted(actual - set(targets))}"
        )
    return len(actual)


def on_pre_build(config):
    # A live preview can rebuild after HEAD changes without reloading this module.
    revision.cache_clear()
    _inventory_pages.clear()
    _inventory_anchors.clear()
    _inventory_outputs.clear()
    check_sources()


def inventory_pages(text):
    """Keep the complete source inventory while bounding each rendered page."""
    sections = [
        ("Python exports", "Python module definitions", "python-api"),
        ("Python module definitions", "Rust source declarations", "python-source"),
        ("Rust source declarations", "Regeneration", "rust-source"),
    ]
    pages = {INVENTORY_DOWNLOAD: text}
    anchors = {
        name: INVENTORY
        for name in [
            "python-exports",
            "python-module-definitions",
            "rust-source-declarations",
            "regeneration",
        ]
    }
    groups = []
    exports = []
    for heading, end, slug in sections:
        section = text.split(f"## {heading}\n", 1)[1].split(f"## {end}\n", 1)[0]
        pattern = r'(?=^<a id="export-)' if slug == "python-api" else r"(?=^### `)"
        # The section preamble is represented on the lightweight index instead.
        blocks = re.split(pattern, section, flags=re.M)[1:]
        if not blocks:
            raise ValueError(f"Inventory section has no entries: {heading}")
        batches, current, size = [], [], 0
        for block in blocks:
            amount = len(block.encode("utf-8"))
            if amount > INVENTORY_LIMIT:
                raise ValueError(
                    f"Split oversized inventory entry before publishing: {block[:100]}"
                )
            if current and size + amount > INVENTORY_LIMIT:
                batches.append(current)
                current, size = [], 0
            current.append(block)
            size += amount
        if current:
            batches.append(current)
        entries = []
        for index, batch in enumerate(batches, 1):
            uri = f"appendices/api-inventory/{slug}-{index:02}.md"
            names = [
                re.search(r"^### `([^`]+)`", block, re.M).group(1) for block in batch
            ]
            label = names[0] if len(names) == 1 else f"{names[0]} – {names[-1]}"
            entries.append((uri, label))
            navigation = ["[Reference index](current-public-api-inventory.md)"]
            if index > 1:
                navigation.append(f"[Previous](api-inventory/{slug}-{index - 1:02}.md)")
            if index < len(batches):
                navigation.append(f"[Next](api-inventory/{slug}-{index + 1:02}.md)")
            links = " · ".join(navigation)
            pages[uri] = (
                f"---\nhide: [toc]\n---\n\n# {heading} — {index} of {len(batches)}\n\n"
                f'{links}\n\n<div class="api-reference" markdown="1">\n\n'
                + "".join(batch).rstrip()
                + f"\n\n</div>\n\n{links}\n"
            )
            for block in batch:
                match = re.search(r'<a id="(export-[^"]+)"', block)
                if match:
                    anchor = match.group(1)
                    anchors[anchor] = uri
                    exports.append(
                        (
                            anchor,
                            re.search(r"^### `([^`]+)`", block, re.M).group(1),
                            uri,
                        )
                    )
        groups.append((heading, entries))
    coverage = next(
        line for line in text.splitlines() if line.startswith("**Coverage:**")
    )
    reviewed = next(line for line in text.splitlines() if line.startswith("Updated "))
    landing = [
        "# Flat API reference",
        "",
        reviewed,
        "",
        "Browse every entry in smaller pages, or use the site search to find a name. "
        "Each page includes signatures, descriptions and source links.",
        "",
        coverage,
        "",
        "[Download the complete flat reference (Markdown)](api-inventory/full-reference.txt)"
        '{ download="groggy-api-reference.md" } '
        "· [Browse by topic](../api/index.md) · [Support and restrictions](../api/capability-matrix.md)",
        "",
        "The complete inventory remains available in one download; the browser view is "
        "divided into smaller pages so it also works on phones. Presence in the inventory "
        "is not a correctness or support guarantee.",
        "",
        '<div class="api-reference" markdown="1">',
        "",
    ]
    for heading, entries in groups:
        landing.extend([f"## {heading}", ""])
        for uri, label in entries:
            landing.append(f"- [{label}](api-inventory/{Path(uri).name})")
        landing.append("")
        if heading == "Python exports":
            landing.extend(["### Find a Python export", ""])
            for anchor, name, uri in exports:
                landing.append(
                    f"- [{name}](api-inventory/{Path(uri).name}#{anchor})"
                    f"{{ #{anchor} .api-reference-link }}"
                )
            landing.append("")
    landing.extend(
        [
            "## Regeneration",
            "",
            "The browser pages and download are built from the same "
            "[maintained inventory](../contributing/documentation.md).",
            "",
            "</div>",
            "",
        ]
    )
    pages[INVENTORY] = "\n".join(landing)
    return pages, anchors, groups


def on_files(files, config):
    from mkdocs.structure.files import File

    pages, anchors, groups = inventory_pages((ROOT / "docs" / INVENTORY).read_text())
    _inventory_pages.update(pages)
    _inventory_anchors.update(anchors)
    _inventory_outputs[INVENTORY] = files.get_file_from_path(INVENTORY)
    for uri, content in pages.items():
        if uri != INVENTORY:
            generated = File.generated(config, uri, content=content)
            files.append(generated)
            _inventory_outputs[uri] = generated

    def navigation(items):
        for item in items:
            if not isinstance(item, dict):
                continue
            for key, value in item.items():
                if value == INVENTORY or key == "Flat API reference":
                    item[key] = [{"Overview": INVENTORY}] + [
                        {heading: [{label: uri} for uri, label in entries]}
                        for heading, entries in groups
                    ]
                elif isinstance(value, list):
                    navigation(value)

    navigation(config.nav)
    return files


def on_post_build(config):
    """Fail visibly if the rendered inventory grows back into a huge page."""
    for uri, file in _inventory_outputs.items():
        if not uri.endswith(".md"):
            continue
        limit = (
            INVENTORY_LANDING_HTML_LIMIT
            if uri == INVENTORY
            else INVENTORY_PAGE_HTML_LIMIT
        )
        actual = Path(file.abs_dest_path).stat().st_size
        if actual > limit:
            raise ValueError(
                f"Inventory page exceeds mobile HTML budget: {uri} ({actual} > {limit} bytes)"
            )


def on_page_markdown(markdown, page, config, files, **kwargs):
    uri = Path(page.file.src_path).as_posix()
    origin = MIRRORS.get(uri)
    if uri in _inventory_pages:
        if uri == INVENTORY:
            markdown = _inventory_pages[uri]
        source = ROOT / "docs" / INVENTORY
    else:
        source = ROOT / origin if origin else Path(page.file.abs_src_path)
    destination = ROOT / "docs" / uri
    ref = config.get("extra", {}).get("documentation_ref") or revision()
    repo_url = config["repo_url"]
    if origin:
        markdown = source.read_text()
        canonical = f"{repo_url.rstrip('/')}/blob/{quote(ref, safe='')}/{origin}"
        markdown += f"\n\n---\n\nCanonical source: [{origin}]({canonical}).\n"
    return rewrite_markdown(
        markdown, source, destination, repo_url, ref, strict=bool(origin)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    contracts = check_sources()
    pages = len(list((ROOT / "docs").rglob("*.md")))
    print(
        f"Verified all {pages} Markdown pages, {contracts} API contracts "
        f"and {len(MIRRORS)} live repository mirrors"
    )
