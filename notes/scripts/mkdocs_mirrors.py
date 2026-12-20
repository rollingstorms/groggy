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
    if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
        return target
    resolved = (source.parent / unquote(url.path)).resolve()
    try:
        relative = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return target
    if not resolved.exists():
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
    check_sources()


def on_page_markdown(markdown, page, config, files, **kwargs):
    uri = Path(page.file.src_path).as_posix()
    origin = MIRRORS.get(uri)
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
