"""Refresh class-member tables from the current API, keeping manual explanations.

Availability describes an exported member, not correctness for arbitrary inputs.
The linked contracts and explicit limitations own supported behavior.
"""

from __future__ import annotations

import argparse
import builtins
import inspect
from pathlib import Path
import re

import groggy as gr

ROOT = Path(__file__).resolve().parents[2]
BEGIN = "<!-- BEGIN GENERATED CURRENT MEMBERS -->"
END = "<!-- END GENERATED CURRENT MEMBERS -->"
PAGES = {
    "graph": (
        "Graph",
        [
            "default-immutable-views",
            "publishing-writes",
            "graph-archives",
            "kinds-schema",
        ],
    ),
    "subgraph": (
        "Subgraph",
        ["default-immutable-views", "subgraph-writes", "specialized-selections"],
    ),
    "graphtable": (
        "GraphTable",
        ["graph-table-components", "graph-table-bundles", "graph-table-merge"],
    ),
    "basetable": ("BaseTable", ["table-interchange", "table-writeback", "table-joins"]),
    "nodestable": (
        "NodesTable",
        ["table-source-pins", "table-writeback", "table-row-operations"],
    ),
    "edgestable": (
        "EdgesTable",
        ["table-source-pins", "table-writeback", "table-row-operations"],
    ),
    "graphmatrix": (
        "GraphMatrix",
        [
            "matrix-arithmetic",
            "matrix-decomposition-contracts",
            "matrix-sparse-operations",
            "matrix-feature-conversion",
        ],
    ),
    "numarray": (
        "NumArray",
        ["numarray-arithmetic", "numarray-reductions", "array-reductions"],
    ),
    "nodesarray": (
        "NodesArray",
        ["array-numeric-foundation", "property-numeric-predicates"],
    ),
    "edgesarray": (
        "EdgesArray",
        ["array-numeric-foundation", "property-numeric-predicates"],
    ),
    "subgrapharray": (
        "SubgraphArray",
        ["specialized-selections", "retained-subgraphs"],
    ),
    "nodesaccessor": ("NodesAccessor", ["accessor-column-writes", "publishing-writes"]),
    "edgesaccessor": (
        "EdgesAccessor",
        ["accessor-column-writes", "endpoint-revisions"],
    ),
}
UNSUPPORTED = {
    (
        "GraphMatrix",
        "from_graph_attributes",
    ): "Always raises NotImplementedError; use the linked graph feature-export contract.",
}


def resolve(owner):
    return getattr(gr, owner, None) or getattr(gr._groggy, owner)


def members(owner):
    cls = resolve(owner)
    result = []
    for name in sorted(dir(cls)):
        if name.startswith("_"):
            continue
        declaring = next((base for base in cls.__mro__ if name in vars(base)), None)
        if (
            declaring is None
            or getattr(builtins, declaring.__name__, None) is declaring
        ):
            continue
        raw = inspect.getattr_static(cls, name)
        bound = getattr(cls, name)
        if inspect.isdatadescriptor(raw):
            kind, signature = "Property", name
        elif callable(bound):
            try:
                parameters = str(inspect.signature(bound))
            except (TypeError, ValueError):
                parameters = getattr(bound, "__text_signature__", None)
                parameters = (
                    parameters.replace("$self", "self").replace("$module, ", "")
                    if parameters
                    else " [signature not supplied by binding]"
                )
            signature = name + parameters
            if isinstance(raw, staticmethod) or (
                inspect.isbuiltin(bound) and bound.__self__ is None
            ):
                kind = "Static method"
            elif isinstance(raw, classmethod) or inspect.isclass(
                getattr(bound, "__self__", None)
            ):
                kind = "Class method"
            else:
                kind = "Method"
        else:
            kind, signature = "Attribute", name
        result.append((name, kind, signature))
    return result


def code(text):
    fence = "``" if "`" in text else "`"
    return fence + re.sub(r"\s+", " ", text).replace("|", r"\|") + fence


def render(owner, contracts):
    links = []
    for slug in contracts:
        path = ROOT / f"docs/api/{slug}.md"
        title = next(
            line[2:] for line in path.read_text().splitlines() if line.startswith("# ")
        )
        links.append(f"[{title}]({slug}.md)")
    lines = [
        BEGIN,
        "## Complete Method Reference",
        "",
        "This table lists current public members and their inspected or binding-supplied signatures. "
        "**Exposed** means the member exists; it does not certify every input, "
        "execution route or differentiation domain. Properties are read without "
        "parentheses unless a documented callable compatibility value is intended.",
        "",
        "**Behavior and limits:** " + " · ".join(links) + ".",
        "",
        "Use the [capability matrix](capability-matrix.md) for verified support and "
        "test evidence, and the linked contracts for returns, effects and restrictions.",
        "",
        "| Member and parameters | Kind | Availability |",
        "| --- | --- | --- |",
    ]
    for name, kind, signature in members(owner):
        availability = "**Unsupported**" if (owner, name) in UNSUPPORTED else "Exposed"
        lines.append(f"| {code(signature)} | {kind} | {availability} |")
    limits = [
        (name, reason) for (cls, name), reason in UNSUPPORTED.items() if cls == owner
    ]
    if limits:
        lines.extend(["", "**Explicit unsupported entry points:**", ""])
        for name, reason in limits:
            lines.append(f"- `{name}()`: {reason}")
    if owner == "Graph":
        lines.extend(
            [
                "",
                "**Legacy name:** `neighborhood_statistics()` from the old table "
                "is not exported by the current Graph API.",
                "",
            ]
        )
    if owner in ["NodesAccessor", "EdgesAccessor"]:
        accessor = "nodes" if owner == "NodesAccessor" else "edges"
        lines.extend(
            [
                "",
                f"Obtain this accessor through `graph.{accessor}`. "
                f"`{owner}` is not a root `groggy` export.",
                "",
            ]
        )
    lines.extend(["", END, "", "---", "", ""])
    return "\n".join(lines)


def replace_section(text, rendered):
    if BEGIN in text:
        start = text.index(BEGIN)
        end = text.index(END, start) + len(END)
        # The separating rule belongs to this generated section.
        tail = text[end:]
        match = re.match(r"\s*---\s*", tail)
        if match:
            end += match.end()
    else:
        start = text.index("## Complete Method Reference")
        end = text.index("\n## ", start + 3) + 1
    return text[:start] + rendered + text[end:]


def outputs():
    result = {}
    for slug, (owner, contracts) in PAGES.items():
        path = ROOT / f"docs/api/{slug}.md"
        text = replace_section(path.read_text(), render(owner, contracts))
        if owner in ["NodesAccessor", "EdgesAccessor"]:
            accessor = "nodes" if owner == "NodesAccessor" else "edges"
            text = text.replace(
                f"**Type**: `groggy.{owner}`",
                f"**Type**: `{owner}`, returned by `graph.{accessor}`",
            )
        result[path] = text
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = []
    for path, text in outputs().items():
        if path.read_text() != text:
            stale.append(str(path.relative_to(ROOT)))
            if not args.check:
                path.write_text(text)
    legacy = [
        str(p.relative_to(ROOT))
        for p in (ROOT / "docs").rglob("*.md")
        if "Method failed in testing or not yet validated" in p.read_text()
    ]
    if args.check and (stale or legacy):
        raise SystemExit(
            "Stale class inventories: " + ", ".join(sorted(set(stale + legacy)))
        )
    print(
        f"Class inventories current: {len(PAGES)} pages, "
        f"{sum(len(members(owner)) for owner, _ in PAGES.values())} members"
    )


if __name__ == "__main__":
    main()
